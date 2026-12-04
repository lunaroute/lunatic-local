// Inkling 2 DSpark MTP drafter kernels (`inkling2_mtp.cu`).
#include "inkling2_common.cuh"

LF_KERNEL(ink2_mtp_mix_rmsnorm, Ink2MtpMixArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
    __shared__ float s_red[32];

    int src_row = (a._pad != 0) ? ((const int32_t*)a.taps[7])[tok] : tok;
    const bf16_t* alpha_row = a.fuse_alpha + (int64_t)a.alpha_row * a.num_taps;
    bf16_t* dst = (a._pad == 2) ? ((bf16_t* const*)a.taps[6])[tok] : (a.out + (int64_t)tok * a.hidden);

    float sq = 0.f;
    for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
        float mixed = 0.f;
        for (int ti = 0; ti < a.num_taps; ++ti) {
            mixed += lf_bf(a.taps[ti][(int64_t)src_row * a.hidden + c]) * lf_bf(alpha_row[ti]);
        }
        sq += mixed * mixed;
    }
    sq = ink2_block_sum(sq, s_red);
    float rstd = rsqrtf(sq / (float)a.hidden + a.eps);
    for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
        float mixed = 0.f;
        for (int ti = 0; ti < a.num_taps; ++ti) {
            mixed += lf_bf(a.taps[ti][(int64_t)src_row * a.hidden + c]) * lf_bf(alpha_row[ti]);
        }
        dst[c] = lf_tobf(mixed * rstd * lf_bf(a.norm_w[c]));
    }
}

LF_DEV void ink2_rms_rope_head_inplace(
    bf16_t* vec,
    const bf16_t* norm_w,
    int head_dim,
    int pos,
    float theta,
    float eps,
    float* s_red
) {
    float sq = 0.f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = lf_bf(vec[d]);
        sq += v * v;
    }
    sq = ink2_block_sum(sq, s_red);
    float rstd = rsqrtf(sq / (float)head_dim + eps);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        vec[d] = lf_tobf(lf_bf(vec[d]) * rstd * lf_bf(norm_w[d]));
    }
    __syncthreads();
    int half = head_dim / 2;
    for (int pair = threadIdx.x; pair < half; pair += blockDim.x) {
        float freq = powf(theta, -(float)(2 * pair) / (float)head_dim);
        float s, c;
        sincosf((float)pos * freq, &s, &c);
        float x0 = lf_bf(vec[pair]);
        float x1 = lf_bf(vec[pair + half]);
        vec[pair]        = lf_tobf(x0 * c - x1 * s);
        vec[pair + half] = lf_tobf(x0 * s + x1 * c);
    }
    __syncthreads();
}

// Mode 0: grid = (bs, n_kv, 1) -> RMSNorm + 1D RoPE on `k` (`k_proj_ctx` output) and store `(k, v)` into `ctx_k`/`ctx_v`.
// Mode 1: grid = (bs, n_q + n_kv, 1) -> RMSNorm + 1D RoPE on draft block `q` and `k` in place!
LF_KERNEL(ink2_mtp_rope1d_qknorm, Ink2MtpAttnArgs) {
    __shared__ float s_red[32];
    int s = blockIdx.x;
    int hd = a.head_dim;
    int kv_dim = a.n_kv * hd;
    int q_dim = a.n_q * hd;
    if (a.mode == 4) {
        // Batched `qkv_proj` (`grid = [B * bs, n_q + n_kv, 1]`, `a.ctx_len = B * bs`, `a.bs = bs`):
        if (s >= a.ctx_len) return;
        int b = s / a.bs;
        int local_s = s % a.bs;
        int pos = a.pos_ptr[b] + local_s;
        int h = blockIdx.y;
        int stride = q_dim + 2 * kv_dim;
        const bf16_t* prow = a.out + (int64_t)s * stride;
        if (h < a.n_q) {
            bf16_t* q_vec = a.q + (int64_t)s * q_dim + h * hd;
            for (int d = threadIdx.x; d < hd; d += blockDim.x) q_vec[d] = prow[h * hd + d];
            __syncthreads();
            ink2_rms_rope_head_inplace(q_vec, a.q_norm, hd, pos, a.rope_theta, a.eps, s_red);
        } else if (h < a.n_q + a.n_kv) {
            int kh = h - a.n_q;
            bf16_t* k_vec = a.k + (int64_t)s * kv_dim + kh * hd;
            bf16_t* v_vec = (bf16_t*)a.v + (int64_t)s * kv_dim + kh * hd;
            for (int d = threadIdx.x; d < hd; d += blockDim.x) {
                k_vec[d] = prow[q_dim + kh * hd + d];
                v_vec[d] = prow[q_dim + kv_dim + kh * hd + d];
            }
            __syncthreads();
            ink2_rms_rope_head_inplace(k_vec, a.k_norm, hd, pos, a.rope_theta, a.eps, s_red);
        }
        return;
    } else if (a.mode == 5) {
        // Batched `commit_taps` `kv_proj_ctx` (`grid = [total_committed, n_kv, 1]`, `a.ctx_len = total_committed`):
        if (s >= a.ctx_len) return;
        int kh = blockIdx.y;
        if (kh >= a.n_kv) return;
        int pos = a.pos_ptr[s];
        int b = a.pos_ptr[a.ctx_len + s];
        bf16_t* row = a.k + (int64_t)s * (2 * kv_dim);
        bf16_t* k_vec = row + kh * hd;
        const bf16_t* v_vec = row + kv_dim + kh * hd;
        ink2_rms_rope_head_inplace(k_vec, a.k_norm, hd, pos, a.rope_theta, a.eps, s_red);
        int slot = a.cache_is_ring ? (pos % a.cache_cap) : pos;
        bf16_t* ctx_k_b = ((bf16_t* const*)a.ctx_k)[b];
        bf16_t* ctx_v_b = ((bf16_t* const*)a.ctx_v)[b];
        bf16_t* kc = ctx_k_b + (int64_t)slot * kv_dim + kh * hd;
        bf16_t* vc = ctx_v_b + (int64_t)slot * kv_dim + kh * hd;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            kc[d] = k_vec[d];
            vc[d] = v_vec[d];
        }
        return;
    }
    if (s >= a.bs) return;

    int ctx_len = a.pos_ptr ? a.pos_ptr[0] : a.ctx_len;
    int pos = ctx_len + s;
    if (a.mode == 0) {
        int kh = blockIdx.y;
        if (kh >= a.n_kv) return;
        bf16_t* k_vec = a.k + (int64_t)s * kv_dim + kh * hd;
        const bf16_t* v_vec = a.v + (int64_t)s * kv_dim + kh * hd;
        ink2_rms_rope_head_inplace(k_vec, a.k_norm, hd, pos, a.rope_theta, a.eps, s_red);
        int slot = a.cache_is_ring ? (pos % a.cache_cap) : pos;
        bf16_t* kc = a.ctx_k + (int64_t)slot * kv_dim + kh * hd;
        bf16_t* vc = a.ctx_v + (int64_t)slot * kv_dim + kh * hd;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            kc[d] = k_vec[d];
            vc[d] = v_vec[d];
        }
    } else if (a.mode == 2) {
        // Packed `kv_proj_ctx` (`a.k` holds `[bs, 2 * kv_dim]`): norm+RoPE K and write `ctx_k`/`ctx_v`.
        int kh = blockIdx.y;
        if (kh >= a.n_kv) return;
        bf16_t* row = a.k + (int64_t)s * (2 * kv_dim);
        bf16_t* k_vec = row + kh * hd;
        const bf16_t* v_vec = row + kv_dim + kh * hd;
        ink2_rms_rope_head_inplace(k_vec, a.k_norm, hd, pos, a.rope_theta, a.eps, s_red);
        int slot = a.cache_is_ring ? (pos % a.cache_cap) : pos;
        bf16_t* kc = a.ctx_k + (int64_t)slot * kv_dim + kh * hd;
        bf16_t* vc = a.ctx_v + (int64_t)slot * kv_dim + kh * hd;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            kc[d] = k_vec[d];
            vc[d] = v_vec[d];
        }
    } else if (a.mode == 3) {
        // Packed `qkv_proj` (`a.out` holds `[bs, q_dim + 2 * kv_dim]`): unpack Q, K, V and norm+RoPE Q & K!
        int h = blockIdx.y;
        int stride = q_dim + 2 * kv_dim;
        const bf16_t* prow = a.out + (int64_t)s * stride;
        if (h < a.n_q) {
            bf16_t* q_vec = a.q + (int64_t)s * q_dim + h * hd;
            for (int d = threadIdx.x; d < hd; d += blockDim.x) {
                q_vec[d] = prow[h * hd + d];
            }
            __syncthreads();
            ink2_rms_rope_head_inplace(q_vec, a.q_norm, hd, pos, a.rope_theta, a.eps, s_red);
        } else if (h < a.n_q + a.n_kv) {
            int kh = h - a.n_q;
            bf16_t* k_vec = a.k + (int64_t)s * kv_dim + kh * hd;
            bf16_t* v_vec = (bf16_t*)a.v + (int64_t)s * kv_dim + kh * hd;
            for (int d = threadIdx.x; d < hd; d += blockDim.x) {
                k_vec[d] = prow[q_dim + kh * hd + d];
                v_vec[d] = prow[q_dim + kv_dim + kh * hd + d];
            }
            __syncthreads();
            ink2_rms_rope_head_inplace(k_vec, a.k_norm, hd, pos, a.rope_theta, a.eps, s_red);
        }
    } else {
        int h = blockIdx.y;
        if (h < a.n_q) {
            bf16_t* q_vec = a.q + (int64_t)s * q_dim + h * hd;
            ink2_rms_rope_head_inplace(q_vec, a.q_norm, hd, pos, a.rope_theta, a.eps, s_red);
        } else if (h < a.n_q + a.n_kv) {
            int kh = h - a.n_q;
            bf16_t* k_vec = a.k + (int64_t)s * kv_dim + kh * hd;
            ink2_rms_rope_head_inplace(k_vec, a.k_norm, hd, pos, a.rope_theta, a.eps, s_red);
        }
    }
}

// Draft block bidirectional-within-block + context-KV GQA (`grid = (bs, n_q, num_splits)`, `block = 128..256`).
// When `gridDim.z > 1` (`num_splits = gridDim.z`), writes `(m, l, o[128])` (`130` floats) into `(float*)a.q_norm`
// for `ink2_mtp_gqa_splitk_reduce`.
LF_KERNEL(ink2_mtp_gqa_fwd, Ink2MtpAttnArgs) {
    int s = blockIdx.x;
    int qh = blockIdx.y;
    int split = blockIdx.z;
    int num_splits = max(1, (int)gridDim.z);
    if (s >= a.bs || qh >= a.n_q || split >= num_splits) return;

    int hd = a.head_dim;
    int q_dim = a.n_q * hd;
    int kv_dim = a.n_kv * hd;
    int group = a.n_q / a.n_kv;
    int kh = qh / group;
    bool batched = (a.ctx_len < 0);
    int cur_bs = batched ? (-a.ctx_len) : a.bs;
    int b = batched ? (s / cur_bs) : 0;
    const bf16_t* ctx_k_ptr = batched ? ((const bf16_t* const*)a.ctx_k)[b] : a.ctx_k;
    const bf16_t* ctx_v_ptr = batched ? ((const bf16_t* const*)a.ctx_v)[b] : a.ctx_v;
    const bf16_t* blk_k_ptr = a.k + (int64_t)b * cur_bs * kv_dim;
    const bf16_t* blk_v_ptr = a.v + (int64_t)b * cur_bs * kv_dim;

    if (hd == 128 && (blockDim.x & 31) == 0 && blockDim.x >= 32 && blockDim.x <= 256) {
        __shared__ float s_wm[8];
        __shared__ float s_wl[8];
        __shared__ float s_wa[8][128];

        int lane = threadIdx.x & 31;
        int wid = threadIdx.x >> 5;
        int nwarps = blockDim.x >> 5;
        int d4 = lane * 4;
        const bf16_t* q_vec = a.q + (int64_t)s * q_dim + qh * 128;
        uint2 q_u2 = *(const uint2*)(q_vec + d4);
        const bf16_t* qb = (const bf16_t*)&q_u2;
        float q0 = lf_bf(qb[0]), q1 = lf_bf(qb[1]), q2 = lf_bf(qb[2]), q3 = lf_bf(qb[3]);

        int ctx_len = a.pos_ptr ? a.pos_ptr[b] : a.ctx_len;
        int ctx_start = a.is_local ? max(0, ctx_len - a.sliding_window) : 0;
        int ctx_cnt = ctx_len - ctx_start;
        int total_keys = ctx_cnt + cur_bs;
        int chunk = (total_keys + num_splits - 1) / num_splits;
        int ki_lo = split * chunk;
        int ki_hi = min(total_keys, ki_lo + chunk);
        if (ki_lo >= ki_hi) {
            if (num_splits > 1 && threadIdx.x == 0) {
                float* dst = ((float*)a.q_norm) + (((int64_t)s * a.n_q + qh) * num_splits + split) * 130;
                dst[0] = -FLT_MAX;
                dst[1] = 0.f;
            }
            return;
        }

        float sm_scale = rsqrtf(128.f);
        float m_w = -FLT_MAX, l_w = 0.f;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

        for (int ki = ki_lo + wid; ki < ki_hi; ki += nwarps) {
            uint2 k_u2, v_u2;
            if (ki < ctx_cnt) {
                int cp = ctx_start + ki;
                int slot = a.cache_is_ring ? (cp % a.cache_cap) : cp;
                int64_t off = (int64_t)slot * kv_dim + kh * 128 + d4;
                k_u2 = __ldg((const uint2*)(ctx_k_ptr + off));
                v_u2 = __ldg((const uint2*)(ctx_v_ptr + off));
            } else {
                int bs_k = ki - ctx_cnt;
                int64_t off = (int64_t)bs_k * kv_dim + kh * 128 + d4;
                k_u2 = *(const uint2*)(blk_k_ptr + off);
                v_u2 = *(const uint2*)(blk_v_ptr + off);
            }
            const bf16_t* kb = (const bf16_t*)&k_u2;
            const bf16_t* vb = (const bf16_t*)&v_u2;
            float dot = lf_warp_sum(
                q0 * lf_bf(kb[0]) + q1 * lf_bf(kb[1]) + q2 * lf_bf(kb[2]) + q3 * lf_bf(kb[3])
            ) * sm_scale;
            float m_new = fmaxf(m_w, dot);
            float alpha = (m_w == -FLT_MAX) ? 0.f : expf(m_w - m_new);
            float beta = expf(dot - m_new);
            l_w = l_w * alpha + beta;
            m_w = m_new;
            a0 = a0 * alpha + beta * lf_bf(vb[0]);
            a1 = a1 * alpha + beta * lf_bf(vb[1]);
            a2 = a2 * alpha + beta * lf_bf(vb[2]);
            a3 = a3 * alpha + beta * lf_bf(vb[3]);
        }

        if (lane == 0) {
            s_wm[wid] = m_w;
            s_wl[wid] = l_w;
        }
        s_wa[wid][d4 + 0] = a0;
        s_wa[wid][d4 + 1] = a1;
        s_wa[wid][d4 + 2] = a2;
        s_wa[wid][d4 + 3] = a3;
        __syncthreads();

        if (wid == 0) {
            float m_tot = -FLT_MAX;
            for (int w = 0; w < nwarps; ++w) {
                if (s_wl[w] > 0.f) m_tot = fmaxf(m_tot, s_wm[w]);
            }
            float l_tot = 0.f;
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
            for (int w = 0; w < nwarps; ++w) {
                if (s_wl[w] > 0.f) {
                    float scale = expf(s_wm[w] - m_tot);
                    l_tot += s_wl[w] * scale;
                    o0 += s_wa[w][d4 + 0] * scale;
                    o1 += s_wa[w][d4 + 1] * scale;
                    o2 += s_wa[w][d4 + 2] * scale;
                    o3 += s_wa[w][d4 + 3] * scale;
                }
            }
            if (num_splits == 1) {
                float inv_l = 1.f / l_tot;
                bf16_t* dst = a.out + (int64_t)s * q_dim + qh * 128 + d4;
                dst[0] = lf_tobf(o0 * inv_l);
                dst[1] = lf_tobf(o1 * inv_l);
                dst[2] = lf_tobf(o2 * inv_l);
                dst[3] = lf_tobf(o3 * inv_l);
            } else {
                float* dst = ((float*)a.q_norm) + (((int64_t)s * a.n_q + qh) * num_splits + split) * 130;
                if (lane == 0) {
                    dst[0] = m_tot;
                    dst[1] = l_tot;
                }
                dst[2 + d4 + 0] = o0;
                dst[2 + d4 + 1] = o1;
                dst[2 + d4 + 2] = o2;
                dst[2 + d4 + 3] = o3;
            }
        }
        return;
    }

    __shared__ float s_red[32];
    __shared__ float s_q[128];
    __shared__ float s_acc[128];

    const bf16_t* q_vec = a.q + (int64_t)s * q_dim + qh * hd;
    if (threadIdx.x < hd) {
        s_q[threadIdx.x] = lf_bf(q_vec[threadIdx.x]);
        s_acc[threadIdx.x] = 0.f;
    }
    __syncthreads();

    int ctx_len = a.pos_ptr ? a.pos_ptr[b] : a.ctx_len;
    int ctx_start = a.is_local ? max(0, ctx_len - a.sliding_window) : 0;
    float sm_scale = rsqrtf((float)hd);
    float m_run = -FLT_MAX;
    float l_run = 0.f;

    for (int cp = ctx_start; cp < ctx_len; ++cp) {
        int slot = a.cache_is_ring ? (cp % a.cache_cap) : cp;
        const bf16_t* kc = ctx_k_ptr + (int64_t)slot * kv_dim + kh * hd;
        const bf16_t* vc = ctx_v_ptr + (int64_t)slot * kv_dim + kh * hd;
        float prod = (threadIdx.x < hd) ? (s_q[threadIdx.x] * lf_bf(kc[threadIdx.x])) : 0.f;
        float dot = ink2_block_sum(prod, s_red) * sm_scale;
        float m_new = fmaxf(m_run, dot);
        float alpha = (m_run == -FLT_MAX) ? 0.f : expf(m_run - m_new);
        float beta = expf(dot - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        if (threadIdx.x < hd) {
            s_acc[threadIdx.x] = s_acc[threadIdx.x] * alpha + beta * lf_bf(vc[threadIdx.x]);
        }
        __syncthreads();
    }

    for (int bs_k = 0; bs_k < cur_bs; ++bs_k) {
        const bf16_t* kb = blk_k_ptr + (int64_t)bs_k * kv_dim + kh * hd;
        const bf16_t* vb = blk_v_ptr + (int64_t)bs_k * kv_dim + kh * hd;
        float prod = (threadIdx.x < hd) ? (s_q[threadIdx.x] * lf_bf(kb[threadIdx.x])) : 0.f;
        float dot = ink2_block_sum(prod, s_red) * sm_scale;
        float m_new = fmaxf(m_run, dot);
        float alpha = (m_run == -FLT_MAX) ? 0.f : expf(m_run - m_new);
        float beta = expf(dot - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        if (threadIdx.x < hd) {
            s_acc[threadIdx.x] = s_acc[threadIdx.x] * alpha + beta * lf_bf(vb[threadIdx.x]);
        }
        __syncthreads();
    }

    if (threadIdx.x < hd) {
        a.out[(int64_t)s * q_dim + qh * hd + threadIdx.x] = lf_tobf(s_acc[threadIdx.x] / l_run);
    }
}

// Slot-shared bidirectional DFlash block + context-KV Split-KV (`grid = [b_cnt, n_kv, num_splits], block = [256, 1, 1]`):
// Stages 32-key KV tiles into shared memory ONCE per slot (`24x` less HBM traffic than per-row/per-head `ink2_mtp_gqa_fwd`
// across `cur_bs <= 8` bidirectional block tokens * `3` GQA heads), while warp `wid` (`wid < cur_bs`) accumulates its
// 3 GQA heads in FP32 registers and feeds `ink2_mtp_gqa_splitk_reduce` (or writes directly when `num_splits == 1`).
LF_KERNEL(ink2_mtp_gqa_block_splitk, Ink2MtpAttnArgs) {
    bool batched = (a.ctx_len < 0);
    int cur_bs = batched ? (-a.ctx_len) : a.bs;
    int b_cnt = batched ? (a.bs / max(1, cur_bs)) : 1;
    int num_splits = max(1, (int)gridDim.z);
    int b = blockIdx.x;
    int kh = blockIdx.y;
    int split = blockIdx.z;
    if (b >= b_cnt || kh >= a.n_kv || split >= num_splits || cur_bs <= 0 || cur_bs > 8 || a.head_dim != 128 || a.n_q != a.n_kv * 3) {
        return;
    }

    int q_dim = a.n_q * 128;
    int kv_dim = a.n_kv * 128;
    int qh0 = kh * 3;
    int row_base = b * cur_bs;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d4 = lane * 4;

    const bf16_t* ctx_k_ptr = batched ? ((const bf16_t* const*)a.ctx_k)[b] : a.ctx_k;
    const bf16_t* ctx_v_ptr = batched ? ((const bf16_t* const*)a.ctx_v)[b] : a.ctx_v;
    const bf16_t* blk_k_ptr = a.k + (int64_t)row_base * kv_dim;
    const bf16_t* blk_v_ptr = a.v + (int64_t)row_base * kv_dim;

    int ctx_len = a.pos_ptr ? a.pos_ptr[b] : a.ctx_len;
    int ctx_start = a.is_local ? max(0, ctx_len - a.sliding_window) : 0;
    int ctx_cnt = max(0, ctx_len - ctx_start);
    int total_keys = ctx_cnt + cur_bs;
    int num_tiles = (total_keys + 31) >> 5;
    int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    int t_lo = split * tiles_per_split;
    int t_hi = min(num_tiles, t_lo + tiles_per_split);

    if (t_lo >= t_hi) {
        if (num_splits > 1 && wid < cur_bs && lane < 3) {
            int s = row_base + wid;
            int qh = qh0 + lane;
            float* dst = ((float*)a.q_norm) + (((int64_t)s * a.n_q + qh) * num_splits + split) * 130;
            dst[0] = -FLT_MAX;
            dst[1] = 0.f;
        }
        return;
    }

    __shared__ uint2 s_k[32][32];
    __shared__ uint2 s_v[32][32];

    float qv[3][4] = {{0.f}};
    if (wid < cur_bs) {
        int s = row_base + wid;
#pragma unroll
        for (int gi = 0; gi < 3; ++gi) {
            uint2 qu = *(const uint2*)(a.q + ((int64_t)s * a.n_q + qh0 + gi) * 128 + d4);
            const bf16_t* qp = (const bf16_t*)&qu;
            qv[gi][0] = lf_bf(qp[0]);
            qv[gi][1] = lf_bf(qp[1]);
            qv[gi][2] = lf_bf(qp[2]);
            qv[gi][3] = lf_bf(qp[3]);
        }
    }

    float sm_scale = rsqrtf(128.f);
    float mw[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    float lw[3] = {0.f, 0.f, 0.f};
    float aw[3][4] = {{0.f}};

    for (int ti = t_lo; ti < t_hi; ++ti) {
        int k0 = ti << 5;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int kr = wid + (r << 3);
            int ki = k0 + kr;
            if (ki < total_keys) {
                if (ki < ctx_cnt) {
                    int cp = ctx_start + ki;
                    int cslot = a.cache_is_ring ? (cp % a.cache_cap) : cp;
                    int64_t off = (int64_t)cslot * kv_dim + kh * 128 + d4;
                    s_k[kr][lane] = __ldg((const uint2*)(ctx_k_ptr + off));
                    s_v[kr][lane] = __ldg((const uint2*)(ctx_v_ptr + off));
                } else {
                    int bs_k = ki - ctx_cnt;
                    int64_t off = (int64_t)bs_k * kv_dim + kh * 128 + d4;
                    s_k[kr][lane] = *(const uint2*)(blk_k_ptr + off);
                    s_v[kr][lane] = *(const uint2*)(blk_v_ptr + off);
                }
            }
        }
        __syncthreads();

        if (wid < cur_bs) {
            int kr_hi = min(32, total_keys - k0);
            for (int kr = 0; kr < kr_hi; ++kr) {
                uint2 ku = s_k[kr][lane];
                uint2 vu = s_v[kr][lane];
                const bf16_t* kb = (const bf16_t*)&ku;
                const bf16_t* vb = (const bf16_t*)&vu;
                float k0f = lf_bf(kb[0]), k1f = lf_bf(kb[1]), k2f = lf_bf(kb[2]), k3f = lf_bf(kb[3]);
                float v0f = lf_bf(vb[0]), v1f = lf_bf(vb[1]), v2f = lf_bf(vb[2]), v3f = lf_bf(vb[3]);
#pragma unroll
                for (int gi = 0; gi < 3; ++gi) {
                    float sc = lf_warp_sum(qv[gi][0] * k0f + qv[gi][1] * k1f + qv[gi][2] * k2f + qv[gi][3] * k3f) * sm_scale;
                    float mn = fmaxf(mw[gi], sc);
                    float alpha = (mw[gi] == -FLT_MAX) ? 0.f : expf(mw[gi] - mn);
                    float beta = expf(sc - mn);
                    lw[gi] = lw[gi] * alpha + beta;
                    mw[gi] = mn;
                    aw[gi][0] = aw[gi][0] * alpha + beta * v0f;
                    aw[gi][1] = aw[gi][1] * alpha + beta * v1f;
                    aw[gi][2] = aw[gi][2] * alpha + beta * v2f;
                    aw[gi][3] = aw[gi][3] * alpha + beta * v3f;
                }
            }
        }
        __syncthreads();
    }

    if (wid < cur_bs) {
        int s = row_base + wid;
#pragma unroll
        for (int gi = 0; gi < 3; ++gi) {
            int qh = qh0 + gi;
            if (num_splits == 1) {
                float inv_l = (lw[gi] > 0.f) ? (1.f / lw[gi]) : 0.f;
                bf16_t* dst = a.out + ((int64_t)s * q_dim) + qh * 128 + d4;
                dst[0] = lf_tobf(aw[gi][0] * inv_l);
                dst[1] = lf_tobf(aw[gi][1] * inv_l);
                dst[2] = lf_tobf(aw[gi][2] * inv_l);
                dst[3] = lf_tobf(aw[gi][3] * inv_l);
            } else {
                float* dst = ((float*)a.q_norm) + (((int64_t)s * a.n_q + qh) * num_splits + split) * 130;
                if (lane == 0) {
                    dst[0] = mw[gi];
                    dst[1] = lw[gi];
                }
                dst[2 + d4 + 0] = aw[gi][0];
                dst[2 + d4 + 1] = aw[gi][1];
                dst[2 + d4 + 2] = aw[gi][2];
                dst[2 + d4 + 3] = aw[gi][3];
            }
        }
    }
}

LF_KERNEL(ink2_mtp_gqa_splitk_reduce, Ink2MtpAttnArgs) {
    int s = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x;
    int num_splits = a.mode;
    if (s >= a.bs || qh >= a.n_q || d >= 128 || num_splits <= 1) return;

    const float* base = ((const float*)a.q_norm) + ((int64_t)s * a.n_q + qh) * num_splits * 130;
    float m_tot = -FLT_MAX;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l_s = base[sp * 130 + 1];
        if (l_s > 0.f) m_tot = fmaxf(m_tot, base[sp * 130 + 0]);
    }
    float l_tot = 0.f;
    float o_acc = 0.f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l_s = base[sp * 130 + 1];
        if (l_s > 0.f) {
            float sc = expf(base[sp * 130 + 0] - m_tot);
            l_tot += l_s * sc;
            o_acc += base[sp * 130 + 2 + d] * sc;
        }
    }
    a.out[((int64_t)s * a.n_q + qh) * 128 + d] = lf_tobf(o_acc / l_tot);
}

LF_KERNEL(ink2_mtp_swiglu, Ink2VisElemArgs) {
    // If `a.y != nullptr`: `x = gate [rows * width], y = up [rows * width]`.
    // If `a.y == nullptr`: `x = packed [rows, 2 * width]` (`[gate, up]` per row).
    int64_t total = (int64_t)a.rows * a.width;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        float g, u;
        if (a.y) {
            g = lf_bf(a.x[i]);
            u = lf_bf(a.y[i]);
        } else {
            int64_t r = i / a.width;
            int64_t c = i % a.width;
            g = lf_bf(a.x[r * (2 * a.width) + c]);
            u = lf_bf(a.x[r * (2 * a.width) + a.width + c]);
        }
        float sig = 1.f / (1.f + expf(-g));
        a.out[i] = lf_tobf((g * sig) * u);
    }
}

LF_KERNEL(ink2_mtp_rnn_step, Ink2MtpRnnArgs) {
    int r = a.rank;
    int h = a.hidden;
    int b = blockIdx.y;
    if (a.mode == 0) {
        // Pack [state (r), markov_w1[prev_tok] (r), h_norm (h), f_rnn (h)] into rnn_in_out
        int total = 2 * r + 2 * h;
        int tok;
        const bf16_t* state_b;
        const bf16_t* h_norm_b;
        const bf16_t* f_rnn_b;
        bf16_t* out_b;
        if (a._pad == 0) {
            tok = a.prev_tok[0];
            state_b = a.state;
            h_norm_b = a.h_norm;
            f_rnn_b = a.f_rnn;
            out_b = a.rnn_in_out;
        } else {
            int bs = a._pad & 0xff;
            int step_idx = a._pad >> 8;
            int gamma = bs - 1;
            tok = a.prev_tok[b * bs + step_idx];
            state_b = a.state + (int64_t)b * r;
            h_norm_b = a.h_norm + ((int64_t)b * gamma + step_idx) * h;
            f_rnn_b = ((const bf16_t* const*)a.f_rnn)[b];
            out_b = a.rnn_in_out + (int64_t)b * total;
        }
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
            if (i < r) {
                out_b[i] = state_b[i];
            } else if (i < 2 * r) {
                out_b[i] = a.markov_w1[(int64_t)tok * r + (i - r)];
            } else if (i < 2 * r + h) {
                out_b[i] = h_norm_b[i - 2 * r];
            } else {
                out_b[i] = f_rnn_b[i - 2 * r - h];
            }
        }
    } else {
        // Apply bias + `_rnn_gates` (`inkling2_mtp.py`)
        bf16_t* state_b = a.state + (int64_t)b * r;
        const bf16_t* proj_b = a.rnn_in_out + (int64_t)b * (3 * r);
        bf16_t* lat_b = a.latent_out + (int64_t)b * r;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < r; i += gridDim.x * blockDim.x) {
            float g_raw = lf_rbf(lf_bf(proj_b[i]) + lf_bf(a.rnn_bias[i]));
            float c_raw = lf_rbf(lf_bf(proj_b[r + i]) + lf_bf(a.rnn_bias[r + i]));
            float o_raw = lf_rbf(lf_bf(proj_b[2 * r + i]) + lf_bf(a.rnn_bias[2 * r + i]));
            float st = lf_bf(state_b[i]);
            float gate = lf_rbf(1.f / (1.f + expf(-g_raw)));
            float kept = lf_rbf(gate * st);
            float blend = lf_rbf(lf_rbf(1.f - gate) * lf_rbf(tanhf(c_raw)));
            state_b[i] = lf_tobf(kept + blend);
            lat_b[i] = lf_tobf(tanhf(o_raw));
        }
    }
}

// Fused Markov RNN step (`grid = [ceil(rank / 8), B, 1], block = [256, 1, 1], smem = (2*rank + 2*hidden)*2`):
// Cooperatively stages `[state_in (r), markov_w1[tok] (r), h_norm (h), f_rnn (h)]` into shared memory,
// computes all 3 gate projections `(g, c, o)` of `rnn_proj_w` in one pass per warp (`8` outputs/CTA),
// and writes `state_out` (ping-pong, race-free across CTAs) + `latent_out` (kata 9znd).
LF_KERNEL(ink2_mtp_rnn_fused_step, Ink2MtpRnnFusedArgs) {
    extern __shared__ bf16_t s_in[];

    int r = a.rank;
    int h = a.hidden;
    int in_dim = 2 * r + 2 * h;
    int b = blockIdx.y;

    int tok;
    const bf16_t* state_b;
    const bf16_t* h_norm_b;
    const bf16_t* f_rnn_b;
    if (a.batch_pack == 0) {
        tok = a.prev_tok[0];
        state_b = a.state_in;
        h_norm_b = a.h_norm;
        f_rnn_b = a.f_rnn;
    } else {
        int bs = a.batch_pack & 0xff;
        int step_idx = a.batch_pack >> 8;
        int gamma = bs - 1;
        tok = a.prev_tok[b * bs + step_idx];
        state_b = a.state_in + (int64_t)b * r;
        h_norm_b = a.h_norm + ((int64_t)b * gamma + step_idx) * h;
        f_rnn_b = ((const bf16_t* const*)a.f_rnn)[b];
    }

    const bf16_t* w1_row = a.markov_w1 + (int64_t)tok * r;
    for (int idx = threadIdx.x; idx < in_dim; idx += blockDim.x) {
        if (idx < r) {
            s_in[idx] = state_b[idx];
        } else if (idx < 2 * r) {
            s_in[idx] = w1_row[idx - r];
        } else if (idx < 2 * r + h) {
            s_in[idx] = h_norm_b[idx - 2 * r];
        } else {
            s_in[idx] = f_rnn_b[idx - 2 * r - h];
        }
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_i = (int)blockIdx.x * 8 + wid;
    if (out_i >= r) return;

    const bf16_t* wg = a.rnn_proj_w + (int64_t)out_i * in_dim;
    const bf16_t* wc = a.rnn_proj_w + (int64_t)(r + out_i) * in_dim;
    const bf16_t* wo = a.rnn_proj_w + (int64_t)(2 * r + out_i) * in_dim;

    float acc_g = 0.f;
    float acc_c = 0.f;
    float acc_o = 0.f;

    int vec_lim = (in_dim / 256) * 256;
    for (int k0 = 0; k0 < vec_lim; k0 += 256) {
        int k = k0 + lane * 8;
        uint4 xu = *(const uint4*)(s_in + k);
        uint4 gu = __ldg((const uint4*)(wg + k));
        uint4 cu = __ldg((const uint4*)(wc + k));
        uint4 ou = __ldg((const uint4*)(wo + k));
        const bf16_t* xb = (const bf16_t*)&xu;
        const bf16_t* gb = (const bf16_t*)&gu;
        const bf16_t* cb = (const bf16_t*)&cu;
        const bf16_t* ob = (const bf16_t*)&ou;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xv = lf_bf(xb[j]);
            acc_g = fmaf(xv, lf_bf(gb[j]), acc_g);
            acc_c = fmaf(xv, lf_bf(cb[j]), acc_c);
            acc_o = fmaf(xv, lf_bf(ob[j]), acc_o);
        }
    }
    for (int k = vec_lim + lane; k < in_dim; k += 32) {
        float xv = lf_bf(s_in[k]);
        acc_g = fmaf(xv, lf_bf(__ldg(wg + k)), acc_g);
        acc_c = fmaf(xv, lf_bf(__ldg(wc + k)), acc_c);
        acc_o = fmaf(xv, lf_bf(__ldg(wo + k)), acc_o);
    }

    acc_g = lf_warp_sum(acc_g);
    acc_c = lf_warp_sum(acc_c);
    acc_o = lf_warp_sum(acc_o);

    if (lane == 0) {
        float g_raw = lf_rbf(lf_rbf(acc_g) + lf_bf(a.rnn_bias[out_i]));
        float c_raw = lf_rbf(lf_rbf(acc_c) + lf_bf(a.rnn_bias[r + out_i]));
        float o_raw = lf_rbf(lf_rbf(acc_o) + lf_bf(a.rnn_bias[2 * r + out_i]));
        float st = lf_bf(s_in[out_i]);
        float gate = lf_rbf(1.f / (1.f + expf(-g_raw)));
        float kept = lf_rbf(gate * st);
        float blend = lf_rbf(lf_rbf(1.f - gate) * lf_rbf(tanhf(c_raw)));
        a.state_out[(int64_t)b * r + out_i] = lf_tobf(kept + blend);
        a.latent_out[(int64_t)b * r + out_i] = lf_tobf(tanhf(o_raw));
    }
}

// Initialize draft block hidden `[B * bs, hidden]` (`slot 0 = rms_norm(embed[anchor_tok[b]])`, `slots 1..bs = mask_embed`)
// and zero `rnn_state [B, rank]` (`grid = [bs, B, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_mtp_init_block, Ink2MtpHeadArgs) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    if (s >= a.bs) return;
    bf16_t* dst = a.hidden_out + ((int64_t)b * a.bs + s) * a.hidden;
    if (s == 0) {
        __shared__ float s_red[32];
        int tok = a.anchor_tok[b];
        const bf16_t* src = a.embed_w + (int64_t)tok * a.hidden;
        float sq = 0.f;
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            float v = lf_bf(src[c]);
            sq += v * v;
        }
        sq = ink2_block_sum(sq, s_red);
        float rstd = rsqrtf(sq / (float)a.hidden + a.eps);
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            dst[c] = lf_tobf(lf_bf(src[c]) * rstd * lf_bf(a.embed_norm_w[c]));
        }
        bf16_t* st_b = a.rnn_state + (int64_t)b * a.rank;
        for (int r = threadIdx.x; r < a.rank; r += blockDim.x) {
            st_b[r] = (bf16_t)0;
        }
    } else {
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            dst[c] = a.mask_embed[c];
        }
    }
}

// RMS-norm rows `[b * bs + 1 .. b * bs + bs)` of `hidden_out` into packed `[B * (bs - 1), hidden]` in `rnn_state`
// (`grid = [B * (bs - 1), 1, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_mtp_norm_skip0, Ink2MtpHeadArgs) {
    __shared__ float s_red[32];
    int idx = blockIdx.x;
    int gamma = (a.rank > 0) ? a.rank : (a.bs - 1);
    int b = idx / gamma;
    int gi = idx % gamma;
    const bf16_t* src = a.hidden_out + ((int64_t)b * a.bs + 1 + gi) * a.hidden;
    bf16_t* dst = a.rnn_state + (int64_t)idx * a.hidden;
    float sq = 0.f;
    for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
        float v = lf_bf(src[c]);
        sq += v * v;
    }
    sq = ink2_block_sum(sq, s_red);
    float rstd = rsqrtf(sq / (float)a.hidden + a.eps);
    for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
        dst[c] = lf_tobf(lf_bf(src[c]) * rstd * lf_bf(a.embed_norm_w[c]));
    }
}

// Combine `base_logits[v] + bias_logits[v] + fold_bias[v]` with final logit softcapping (`grid = [vocab/256, 1, 1]`).
LF_KERNEL(ink2_mtp_fold_logits, Ink2MtpHeadArgs) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= a.vocab_size) return;
    if (v >= a.unpadded_vocab) {
        a.out_logits[v] = -INFINITY;
        return;
    }
    float raw = a.base_logits[v] + a.bias_logits[v] + lf_bf(a.fold_bias[v]);
    a.out_logits[v] = a.softcap > 0.f ? a.softcap * tanhf(raw / a.softcap) : raw;
}

// Single-CTA greedy argmax (`T <= 1e-5`) or Gumbel-Max categorical sample (`T > 1e-5`) over `out_logits[0..unpadded_vocab]`
// (`grid = [1, 1, 1], block = [512, 1, 1]`).
LF_KERNEL(ink2_mtp_sample, Ink2MtpHeadArgs) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    float temp = a.temp_ptr ? a.temp_ptr[0] : 0.f;
    uint64_t seed = a.rng_ptr ? a.rng_ptr[0] : 1ULL;
    float best_v = -INFINITY;
    int32_t best_i = 0;

    if (temp <= 1e-5f) {
        for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
            float val = a.out_logits[v];
            if (val > best_v || (val == best_v && v < best_i)) {
                best_v = val;
                best_i = v;
            }
        }
    } else {
        float inv_t = 1.f / temp;
        uint64_t step_salt = seed ^ ((uint64_t)(a.step_idx + 1) * 0x9E3779B97F4A7C15ULL);
        for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
            uint64_t z = step_salt + (uint64_t)v * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            float u = fminf(fmaxf((float)(z >> 40) * (1.f / 16777216.f), 1e-7f), 1.f - 1e-7f);
            float gumbel = -logf(-logf(u));
            float val = a.out_logits[v] * inv_t + gumbel;
            if (val > best_v || (val == best_v && v < best_i)) {
                best_v = val;
                best_i = v;
            }
        }
    }

    // Warp reduction breaking ties toward smaller token ID
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < nwarps) ? s_val[lane] : -INFINITY;
        int32_t wi = (lane < nwarps) ? s_idx[lane] : INT32_MAX;
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, mask);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            a.out_tok[0] = wi;
        }
    }
}

LF_DEV float ink2_u01(uint64_t seed, uint64_t idx) {
    uint64_t z = seed + idx * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return fminf(fmaxf((float)(z >> 40) * (1.f / 16777216.f), 1e-7f), 1.f - 1e-7f);
}

LF_DEV int32_t ink2_cta_argmax(float best_v, int32_t best_i, float* s_val, int32_t* s_idx) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    int32_t winner = -1;
    if (wid == 0) {
        float wv = (lane < nwarps) ? s_val[lane] : -INFINITY;
        int32_t wi = (lane < nwarps) ? s_idx[lane] : INT32_MAX;
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, mask);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        winner = (wv > -INFINITY) ? wi : -1;
    }
    __syncthreads();
    return winner;
}

// On-device DSpark stochastic rejection verification (`grid = [1, 1, 1], block = [256..1024, 1, 1]`).
// Writes `[accepted_drafts, num_tokens, tok_0 .. tok_{num_tokens-1}]` into `a.out_tok`.
LF_KERNEL(ink2_mtp_verify_stochastic, Ink2MtpHeadArgs) {
    __shared__ float s_red[32];
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    __shared__ int32_t s_accept;

    int gamma = a.bs - 1;
    float temp = fmaxf(a.temp_ptr ? a.temp_ptr[0] : 1.f, 1e-5f);
    float inv_t = 1.f / temp;
    uint64_t seed = a.rng_ptr ? a.rng_ptr[0] : 1ULL;

    int accepted_drafts = 0;
    int num_out = 0;

    for (int step = 0; step < gamma; ++step) {
        const float* trow = a.base_logits + (int64_t)step * a.vocab_size;
        const float* drow = a.bias_logits + (int64_t)step * a.vocab_size;

        float lt_max = -FLT_MAX, ld_max = -FLT_MAX;
        for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
            lt_max = fmaxf(lt_max, trow[v] * inv_t);
            ld_max = fmaxf(ld_max, drow[v] * inv_t);
        }
        float t_max = ink2_block_max(lt_max, s_red);
        float d_max = ink2_block_max(ld_max, s_red);

        float lt_sum = 0.f, ld_sum = 0.f;
        for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
            lt_sum += expf(trow[v] * inv_t - t_max);
            ld_sum += expf(drow[v] * inv_t - d_max);
        }
        float t_sum = ink2_block_sum(lt_sum, s_red);
        float d_sum = ink2_block_sum(ld_sum, s_red);

        int32_t cand = a.anchor_tok[step + 1];
        if (threadIdx.x == 0) {
            float p_c = expf(trow[cand] * inv_t - t_max) / t_sum;
            float q_c = expf(drow[cand] * inv_t - d_max) / d_sum;
            float u = ink2_u01(seed, (uint64_t)(step + 1));
            s_accept = (u <= fminf(1.f, p_c / fmaxf(q_c, 1e-30f))) ? 1 : 0;
        }
        __syncthreads();

        if (s_accept) {
            if (threadIdx.x == 0) {
                a.out_tok[2 + num_out] = cand;
            }
            accepted_drafts += 1;
            num_out += 1;
            __syncthreads();
            continue;
        }

        // Rejected: sample from residual `max(0, p_v - q_v)` via Gumbel-Max
        float inv_ts = 1.f / t_sum;
        float inv_ds = 1.f / d_sum;
        uint64_t salt = seed ^ ((uint64_t)(step + 101) * 0x9E3779B97F4A7C15ULL);
        float best_v = -INFINITY, fb_v = -INFINITY;
        int32_t best_i = INT32_MAX, fb_i = 0;
        for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
            float pv = expf(trow[v] * inv_t - t_max) * inv_ts;
            float qv = expf(drow[v] * inv_t - d_max) * inv_ds;
            float gumbel = -logf(-logf(ink2_u01(salt, (uint64_t)v)));
            float diff = pv - qv;
            if (diff > 0.f) {
                float sc = logf(diff) + gumbel;
                if (sc > best_v || (sc == best_v && v < best_i)) {
                    best_v = sc;
                    best_i = v;
                }
            }
            float fsc = trow[v] * inv_t + gumbel;
            if (fsc > fb_v || (fsc == fb_v && v < fb_i)) {
                fb_v = fsc;
                fb_i = v;
            }
        }
        int32_t res_tok = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
        int32_t fb_tok = ink2_cta_argmax(fb_v, fb_i, s_val, s_idx);
        if (threadIdx.x == 0) {
            int32_t chosen = (res_tok >= 0) ? res_tok : (fb_tok >= 0 ? fb_tok : 0);
            a.out_tok[2 + num_out] = chosen;
            a.out_tok[0] = accepted_drafts;
            a.out_tok[1] = num_out + 1;
        }
        return;
    }

    // All `gamma` drafts accepted: sample bonus token from `target_logits[gamma]`
    const float* brow = a.base_logits + (int64_t)gamma * a.vocab_size;
    uint64_t bsalt = seed ^ ((uint64_t)(gamma + 211) * 0x9E3779B97F4A7C15ULL);
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
        float gumbel = -logf(-logf(ink2_u01(bsalt, (uint64_t)v)));
        float sc = brow[v] * inv_t + gumbel;
        if (sc > best_v || (sc == best_v && v < best_i)) {
            best_v = sc;
            best_i = v;
        }
    }
    int32_t bonus = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        a.out_tok[2 + num_out] = bonus >= 0 ? bonus : 0;
        a.out_tok[0] = accepted_drafts;
        a.out_tok[1] = num_out + 1;
    }
}

// Fused stage 1 (`grid = [ceil(vocab_size / 128), 1, 1], block = [256, 1, 1]`):
// 8 warps/CTA × 16 vocab rows/warp = 128 vocab rows/CTA. Coalesced `uint4` dot over `fold_weight[v, 256]`,
// softcap, conditional `out_logits` write, and per-CTA greedy/Gumbel winner into `part_vals` / `part_idxs`.
LF_KERNEL(ink2_mtp_fold_stage1, Ink2MtpFoldSampleArgs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float temp = a.temp_ptr ? a.temp_ptr[0] : 0.f;
    bool greedy = (temp <= 1e-5f);
    bool do_write = (a.write_logits != 0) || !greedy;
    float inv_t = greedy ? 0.f : (1.f / temp);
    uint64_t seed = a.rng_ptr ? a.rng_ptr[0] : 1ULL;
    uint64_t step_salt = seed ^ ((uint64_t)(a.step_idx + 1) * 0x9E3779B97F4A7C15ULL);

    float lat[8] = {0.f};
    if (a.rank == 256) {
        uint4 lu = *(const uint4*)(a.latent + lane * 8);
        const bf16_t* lb = (const bf16_t*)&lu;
#pragma unroll
        for (int j = 0; j < 8; ++j) lat[j] = lf_bf(lb[j]);
    }

    float w_best_v = -INFINITY;
    int32_t w_best_i = INT32_MAX;
    int v_base = (int)blockIdx.x * 128 + wid * 16;

    if (a.rank == 256 && v_base + 16 <= a.unpadded_vocab) {
        // Coalesced 16-lane preload of `base_logits + fold_bias`, 4-row HBM3e pipelined dot loop,
        // and 16-lane parallel `tanhf` + Gumbel + coalesced `out_logits` store!
        float my_base_fb = (lane < 16)
            ? (__ldg(a.base_logits + v_base + lane) + lf_bf(__ldg(a.fold_bias + v_base + lane)))
            : 0.f;
        float my_dot = 0.f;
#pragma unroll
        for (int r4 = 0; r4 < 16; r4 += 4) {
            uint4 wu[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                wu[u] = __ldg((const uint4*)(a.fold_weight + (int64_t)(v_base + r4 + u) * 256 + lane * 8));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const bf16_t* wb = (const bf16_t*)&wu[u];
                float dot = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(lat[j], lf_bf(wb[j]), dot);
                dot = lf_warp_sum(dot);
                if (lane == r4 + u) my_dot = dot;
            }
        }
        if (lane < 16) {
            int v = v_base + lane;
            float raw = my_base_fb + my_dot;
            float logit = a.softcap > 0.f ? a.softcap * tanhf(raw / a.softcap) : raw;
            if (do_write) {
                a.out_logits[v] = logit;
            }
            w_best_v = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)v))));
            w_best_i = v;
        }
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, w_best_v, mask);
            int32_t oi = __shfl_xor_sync(0xffffffffu, w_best_i, mask);
            if (ov > w_best_v || (ov == w_best_v && oi < w_best_i)) {
                w_best_v = ov;
                w_best_i = oi;
            }
        }
    } else {
        for (int r = 0; r < 16; ++r) {
            int v = v_base + r;
            if (v >= a.vocab_size) break;
            if (v >= a.unpadded_vocab) {
                if (lane == 0 && do_write) {
                    a.out_logits[v] = -INFINITY;
                }
                continue;
            }
            float dot = 0.f;
            if (a.rank == 256) {
                uint4 wu = __ldg((const uint4*)(a.fold_weight + (int64_t)v * 256 + lane * 8));
                const bf16_t* wb = (const bf16_t*)&wu;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(lat[j], lf_bf(wb[j]), dot);
            } else {
                const bf16_t* wr = a.fold_weight + (int64_t)v * a.rank;
                for (int c = lane; c < a.rank; c += 32) {
                    dot = fmaf(lf_bf(a.latent[c]), lf_bf(wr[c]), dot);
                }
            }
            dot = lf_warp_sum(dot);
            if (lane == 0) {
                float raw = a.base_logits[v] + dot + lf_bf(a.fold_bias[v]);
                float logit = a.softcap > 0.f ? a.softcap * tanhf(raw / a.softcap) : raw;
                if (do_write) {
                    a.out_logits[v] = logit;
                }
                float sc = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)v))));
                if (sc > w_best_v || (sc == w_best_v && v < w_best_i)) {
                    w_best_v = sc;
                    w_best_i = v;
                }
            }
        }
    }

    if (lane == 0) {
        s_val[wid] = w_best_v;
        s_idx[wid] = w_best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_idx[lane] : INT32_MAX;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            a.part_vals[blockIdx.x] = bv;
            a.part_idxs[blockIdx.x] = bi;
        }
    }
}

// Batched post-cuBLAS `fold_weight` bias + softcap + greedy/Gumbel sample stage 1
// (`grid = [num_parts, B, 1], block = [256, 1, 1]`; `a.fold_weight` carries `const float* bias_logits`,
// `a.out_logits` carries `float* const* draft_logits_ptrs`, `a.rank` carries `gamma`).
LF_KERNEL(ink2_mtp_bias_sample_stage1, Ink2MtpFoldSampleArgs) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    int part = blockIdx.x;
    int b = blockIdx.y;
    if (part >= a.num_parts) return;
    int gamma = a.rank;
    float temp = a.temp_ptr ? a.temp_ptr[b] : 0.f;
    bool greedy = (temp <= 1e-5f);
    bool do_write = (a.write_logits != 0) || !greedy;
    float inv_t = greedy ? 0.f : (1.f / temp);
    uint64_t seed = a.rng_ptr ? a.rng_ptr[b] : 1ULL;
    uint64_t step_salt = seed ^ ((uint64_t)(a.step_idx + 1) * 0x9E3779B97F4A7C15ULL);

    const float* base_b = a.base_logits + ((int64_t)b * gamma + a.step_idx) * a.vocab_size;
    const float* bias_b = ((const float*)a.fold_weight) + (int64_t)b * a.vocab_size;
    float* out_b = do_write ? (((float* const*)a.out_logits)[b] + (int64_t)a.step_idx * a.vocab_size) : nullptr;

    int chunk = (a.vocab_size + a.num_parts - 1) / a.num_parts;
    int v_lo = part * chunk;
    int v_hi = min(a.vocab_size, v_lo + chunk);

    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int v = v_lo + (int)threadIdx.x; v < v_hi; v += (int)blockDim.x) {
        if (v >= a.unpadded_vocab) {
            if (do_write) out_b[v] = -INFINITY;
            continue;
        }
        float raw = base_b[v] + bias_b[v] + lf_bf(a.fold_bias[v]);
        float logit = a.softcap > 0.f ? a.softcap * tanhf(raw / a.softcap) : raw;
        if (do_write) out_b[v] = logit;
        float sc = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)v))));
        if (sc > best_v || (sc == best_v && v < best_i)) {
            best_v = sc;
            best_i = v;
        }
    }
    int32_t winner = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    // Recompute exact winning score on thread 0 so stage 2 compares scores across parts!
    if (threadIdx.x == 0) {
        int out_off = b * a.num_parts + part;
        if (winner >= 0) {
            float raw = base_b[winner] + bias_b[winner] + lf_bf(a.fold_bias[winner]);
            float logit = a.softcap > 0.f ? a.softcap * tanhf(raw / a.softcap) : raw;
            float sc = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)winner))));
            a.part_vals[out_off] = sc;
            a.part_idxs[out_off] = winner;
        } else {
            a.part_vals[out_off] = -INFINITY;
            a.part_idxs[out_off] = INT32_MAX;
        }
    }
}

// Stage 2 final reduction over `part_vals` / `part_idxs` (`grid = [1, B, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_mtp_fold_stage2, Ink2MtpFoldSampleArgs) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    int b = blockIdx.y;
    const float* pv = a.part_vals + (int64_t)b * a.num_parts;
    const int32_t* pi = a.part_idxs + (int64_t)b * a.num_parts;

    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int i = threadIdx.x; i < a.num_parts; i += blockDim.x) {
        float v = pv[i];
        int32_t idx = pi[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    int32_t winner = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        int out_off = (a._pad > 0) ? (b * a._pad + (a.step_idx + 1)) : 0;
        a.out_tok[out_off] = winner >= 0 ? winner : 0;
    }
}

// Parallel 2-stage greedy or Gumbel-Max sampler across `[rows, num_parts]` (`block = [256, 1, 1]`).
// When `a.temp_ptr != nullptr && a.temp_ptr[row] > 1e-5f`, applies Gumbel-Max using `a.rng_ptr[row]`.
LF_KERNEL(ink2_argmax_stage1, Ink2VocabRedArgs) {
    int row = blockIdx.x;
    int part = blockIdx.y;
    if (row >= a.rows || part >= a.num_parts) return;
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    float temp = a.temp_ptr ? a.temp_ptr[row] : 0.f;
    bool greedy = (temp <= 1e-5f);
    float inv_t = greedy ? 0.f : (1.f / temp);
    uint64_t salt = (!greedy && a.rng_ptr) ? (a.rng_ptr[row] ^ 0x9E3779B97F4A7C15ULL) : 1ULL;

    const float* lrow = a.logits + (int64_t)row * a.vocab_size;
    int chunk = (a.unpadded_vocab + a.num_parts - 1) / a.num_parts;
    int v_lo = part * chunk;
    int v_hi = min(a.unpadded_vocab, v_lo + chunk);

    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int v = v_lo + (int)threadIdx.x; v < v_hi; v += (int)blockDim.x) {
        float val = lrow[v];
        float sc = greedy ? val : (val * inv_t - logf(-logf(ink2_u01(salt, (uint64_t)v))));
        if (sc > best_v || (sc == best_v && v < best_i)) {
            best_v = sc;
            best_i = v;
        }
    }
    int32_t winner = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        int out_off = row * a.num_parts + part;
        if (winner >= 0) {
            float wv = lrow[winner];
            a.part_vals[out_off] = greedy ? wv : (wv * inv_t - logf(-logf(ink2_u01(salt, (uint64_t)winner))));
            a.part_idxs[out_off] = winner;
        } else {
            a.part_vals[out_off] = -INFINITY;
            a.part_idxs[out_off] = INT32_MAX;
        }
    }
}

LF_KERNEL(ink2_argmax_stage2, Ink2VocabRedArgs) {
    int row = blockIdx.x;
    if (row >= a.rows) return;
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    const float* pv = a.part_vals + (int64_t)row * a.num_parts;
    const int32_t* pi = a.part_idxs + (int64_t)row * a.num_parts;
    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (int p = threadIdx.x; p < a.num_parts; p += blockDim.x) {
        float v = pv[p];
        int32_t idx = pi[p];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    int32_t winner = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        a.out_tok[row] = winner >= 0 ? winner : 0;
    }
}

// Parallel stage 1 for stochastic DSpark verification (`grid = [gamma, num_parts, B], block = [256, 1, 1]`):
// Single-pass online softmax stats `(t_max, t_sum, d_max, d_sum)` per `(b, step, part)`.
LF_KERNEL(ink2_mtp_verify_stats_stage1, Ink2VocabRedArgs) {
    int step = blockIdx.x;
    int part = blockIdx.y;
    int b = blockIdx.z;
    bool batched = (gridDim.z > 1);
    int gamma = a.rows - 1;
    if (step >= gamma || part >= a.num_parts) return;
    __shared__ float s_tm[8], s_tl[8], s_dm[8], s_dl[8];

    float temp = fmaxf(a.temp_ptr ? a.temp_ptr[b] : 1.f, 1e-5f);
    float inv_t = 1.f / temp;
    const float* trow = a.logits + ((int64_t)b * a.rows + step) * a.vocab_size;
    const float* dbase = batched ? ((const float* const*)a.draft_logits)[b] : a.draft_logits;
    const float* drow = dbase + (int64_t)step * a.vocab_size;

    int chunk = (a.unpadded_vocab + a.num_parts - 1) / a.num_parts;
    int v_lo = part * chunk;
    int v_hi = min(a.unpadded_vocab, v_lo + chunk);

    float tm = -FLT_MAX, tl = 0.f, dm = -FLT_MAX, dl = 0.f;
    for (int v = v_lo + (int)threadIdx.x; v < v_hi; v += (int)blockDim.x) {
        float tv = trow[v] * inv_t;
        float tm_new = fmaxf(tm, tv);
        tl = tl * ((tm == -FLT_MAX) ? 0.f : expf(tm - tm_new)) + expf(tv - tm_new);
        tm = tm_new;

        float dv = drow[v] * inv_t;
        float dm_new = fmaxf(dm, dv);
        dl = dl * ((dm == -FLT_MAX) ? 0.f : expf(dm - dm_new)) + expf(dv - dm_new);
        dm = dm_new;
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    float w_tm = lf_warp_max(tm);
    float w_tl = lf_warp_sum((tm == -FLT_MAX) ? 0.f : tl * expf(tm - w_tm));
    float w_dm = lf_warp_max(dm);
    float w_dl = lf_warp_sum((dm == -FLT_MAX) ? 0.f : dl * expf(dm - w_dm));
    if (lane == 0) {
        s_tm[wid] = w_tm;
        s_tl[wid] = w_tl;
        s_dm[wid] = w_dm;
        s_dl[wid] = w_dl;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float g_tm = -FLT_MAX, g_dm = -FLT_MAX;
        for (int w = 0; w < nwarps; ++w) {
            g_tm = fmaxf(g_tm, s_tm[w]);
            g_dm = fmaxf(g_dm, s_dm[w]);
        }
        float g_tl = 0.f, g_dl = 0.f;
        for (int w = 0; w < nwarps; ++w) {
            if (s_tl[w] > 0.f) g_tl += s_tl[w] * expf(s_tm[w] - g_tm);
            if (s_dl[w] > 0.f) g_dl += s_dl[w] * expf(s_dm[w] - g_dm);
        }
        float* dst = a.part_vals + ((((int64_t)b * gamma + step) * a.num_parts) + part) * 4;
        dst[0] = g_tm;
        dst[1] = g_tl;
        dst[2] = g_dm;
        dst[3] = g_dl;
    }
}

// Fast stage 2 stochastic DSpark verify (`grid = [1, 1, B], block = [1024, 1, 1]`):
// Uses precomputed `(t_max, t_sum, d_max, d_sum)` from `part_vals` so accepted steps touch 0 vocab floats!
LF_KERNEL(ink2_mtp_verify_stochastic_fast, Ink2VocabRedArgs) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    __shared__ float s_stats[4];
    __shared__ int32_t s_accept;

    int b = blockIdx.z;
    bool batched = (gridDim.z > 1);
    int gamma = a.rows - 1;
    float temp = fmaxf(a.temp_ptr ? a.temp_ptr[b] : 1.f, 1e-5f);
    float inv_t = 1.f / temp;
    uint64_t seed = a.rng_ptr ? a.rng_ptr[b] : 1ULL;
    const float* tbase = a.logits + (int64_t)b * a.rows * a.vocab_size;
    const float* dbase = batched ? ((const float* const*)a.draft_logits)[b] : a.draft_logits;
    const int32_t* anchor_b = a.anchor_tok + (int64_t)b * a.rows;
    int32_t* out_b = a.out_tok + (int64_t)b * 16;

    int accepted_drafts = 0;
    int num_out = 0;

    for (int step = 0; step < gamma; ++step) {
        const float* trow = tbase + (int64_t)step * a.vocab_size;
        const float* drow = dbase + (int64_t)step * a.vocab_size;
        const float* sp = a.part_vals + (((int64_t)b * gamma + step) * a.num_parts) * 4;

        if (threadIdx.x == 0) {
            float t_max = -FLT_MAX, d_max = -FLT_MAX;
            for (int p = 0; p < a.num_parts; ++p) {
                t_max = fmaxf(t_max, sp[p * 4 + 0]);
                d_max = fmaxf(d_max, sp[p * 4 + 2]);
            }
            float t_sum = 0.f, d_sum = 0.f;
            for (int p = 0; p < a.num_parts; ++p) {
                if (sp[p * 4 + 1] > 0.f) t_sum += sp[p * 4 + 1] * expf(sp[p * 4 + 0] - t_max);
                if (sp[p * 4 + 3] > 0.f) d_sum += sp[p * 4 + 3] * expf(sp[p * 4 + 2] - d_max);
            }
            s_stats[0] = t_max;
            s_stats[1] = t_sum;
            s_stats[2] = d_max;
            s_stats[3] = d_sum;
            int32_t cand = anchor_b[step + 1];
            float p_c = expf(trow[cand] * inv_t - t_max) / t_sum;
            float q_c = expf(drow[cand] * inv_t - d_max) / d_sum;
            float u = ink2_u01(seed, (uint64_t)(step + 1));
            s_accept = (u <= fminf(1.f, p_c / fmaxf(q_c, 1e-30f))) ? 1 : 0;
        }
        __syncthreads();

        if (s_accept) {
            if (threadIdx.x == 0) {
                out_b[2 + num_out] = anchor_b[step + 1];
            }
            accepted_drafts += 1;
            num_out += 1;
            __syncthreads();
            continue;
        }

        float t_max = s_stats[0], inv_ts = 1.f / s_stats[1];
        float d_max = s_stats[2], inv_ds = 1.f / s_stats[3];
        uint64_t salt = seed ^ ((uint64_t)(step + 101) * 0x9E3779B97F4A7C15ULL);
        float best_v = -INFINITY, fb_v = -INFINITY;
        int32_t best_i = INT32_MAX, fb_i = 0;
        for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
            float pv = expf(trow[v] * inv_t - t_max) * inv_ts;
            float qv = expf(drow[v] * inv_t - d_max) * inv_ds;
            float gumbel = -logf(-logf(ink2_u01(salt, (uint64_t)v)));
            float diff = pv - qv;
            if (diff > 0.f) {
                float sc = logf(diff) + gumbel;
                if (sc > best_v || (sc == best_v && v < best_i)) {
                    best_v = sc;
                    best_i = v;
                }
            }
            float fsc = trow[v] * inv_t + gumbel;
            if (fsc > fb_v || (fsc == fb_v && v < fb_i)) {
                fb_v = fsc;
                fb_i = v;
            }
        }
        int32_t res_tok = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
        int32_t fb_tok = ink2_cta_argmax(fb_v, fb_i, s_val, s_idx);
        if (threadIdx.x == 0) {
            int32_t chosen = (res_tok >= 0) ? res_tok : (fb_tok >= 0 ? fb_tok : 0);
            out_b[2 + num_out] = chosen;
            out_b[0] = accepted_drafts;
            out_b[1] = num_out + 1;
        }
        return;
    }

    const float* brow = tbase + (int64_t)gamma * a.vocab_size;
    uint64_t bsalt = seed ^ ((uint64_t)(gamma + 211) * 0x9E3779B97F4A7C15ULL);
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
        float gumbel = -logf(-logf(ink2_u01(bsalt, (uint64_t)v)));
        float sc = brow[v] * inv_t + gumbel;
        if (sc > best_v || (sc == best_v && v < best_i)) {
            best_v = sc;
            best_i = v;
        }
    }
    int32_t bonus = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        out_b[2 + num_out] = bonus >= 0 ? bonus : 0;
        out_b[0] = accepted_drafts;
        out_b[1] = num_out + 1;
    }
}

// =========================================================================
// Lever 1 (kata 9znd): Per-row `e4m3` FP8 Quantizer, W8A16 Tensor-Core GEMM,
// and Coalesced `e4m3` `ink2_mtp_fold_stage1_fp8`.
// =========================================================================

LF_DEV uint32_t ink2_e4m3x2_to_f16x2(uint16_t pair) {
#if LF_ARCH >= 890
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(pair));
    return r;
#else
    __half2 h2 = __floats2half2_rn(
        lf_e4m3_to_f32_soft((uint8_t)(pair & 0xffu)),
        lf_e4m3_to_f32_soft((uint8_t)(pair >> 8)));
    return *(const uint32_t*)&h2;
#endif
}

LF_DEV void ink2_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t + col_off;
        int b_src_base = n << 2;
        float sum0 = 0.f, sum1 = 0.f;
        for (int half_k = 0; half_k < 2; ++half_k) {
            for (int kt_i = 0; kt_i < 4; ++kt_i) {
                uint32_t aw0 = __shfl_sync(0xffffffffu, half_k == 0 ? a[0] : a[2], (g << 2) | kt_i);
                uint32_t aw1 = __shfl_sync(0xffffffffu, half_k == 0 ? a[1] : a[3], (g << 2) | kt_i);
                uint32_t bw  = __shfl_sync(0xffffffffu, half_k == 0 ? b0 : b1, b_src_base | kt_i);
                const __half* a0p = (const __half*)&aw0;
                const __half* a1p = (const __half*)&aw1;
                const __half* bp  = (const __half*)&bw;
                sum0 += __half2float(a0p[0]) * __half2float(bp[0]) + __half2float(a0p[1]) * __half2float(bp[1]);
                sum1 += __half2float(a1p[0]) * __half2float(bp[0]) + __half2float(a1p[1]) * __half2float(bp[1]);
            }
        }
        d[col_off] += sum0;
        d[2 + col_off] += sum1;
    }
#endif
}

LF_DEV void ink2_w8a16_write_elem(
    void* out,
    int64_t idx,
    int n_col,
    float scaled,
    int32_t mode,
    float softcap,
    int32_t unpadded_n
) {
    if (mode == 0) {
        ((bf16_t*)out)[idx] = lf_tobf(scaled);
    } else if (unpadded_n > 0 && n_col >= unpadded_n) {
        ((float*)out)[idx] = -INFINITY;
    } else if (mode == 2 && softcap > 0.f) {
        ((float*)out)[idx] = softcap * tanhf(scaled / softcap);
    } else {
        ((float*)out)[idx] = scaled;
    }
}

// On-GPU load-time row-wise BF16 -> `e4m3` + `f32` row-scale quantizer (`grid = [rows, 1, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_quant_bf16_to_e4m3_rowwise, Ink2Fp8QuantArgs) {
    __shared__ float s_red[32];
    int row = blockIdx.x;
    if (row >= a.rows) return;

    const bf16_t* srow = a.src_bf16 + (int64_t)row * a.cols;
    uint8_t* drow = a.dst_codes + (int64_t)row * a.cols;

    float local_max = 0.f;
    for (int c = threadIdx.x; c < a.cols; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(lf_bf(srow[c])));
    }
    float amax = ink2_block_max(local_max, s_red);
    float scale = fmaxf(amax / 448.0f, 1e-12f);
    float inv_s = 1.0f / scale;
    if (threadIdx.x == 0) {
        a.dst_scales[row] = scale;
    }

    for (int c2 = (int)threadIdx.x * 2; c2 < a.cols; c2 += (int)blockDim.x * 2) {
        if (c2 + 1 < a.cols) {
            uint8_t q0, q1;
            lf_e4m3x2_from_f32(lf_bf(srow[c2]) * inv_s, lf_bf(srow[c2 + 1]) * inv_s, q0, q1);
            drow[c2] = q0;
            drow[c2 + 1] = q1;
        } else {
            drow[c2] = lf_e4m3_from_f32(lf_bf(srow[c2]) * inv_s);
        }
    }
}

LF_DEV void ink2_mma_bf16_m16n8k16_mtp(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t + col_off;
        int b_src_base = n << 2;
        float sum0 = 0.f, sum1 = 0.f;
        for (int half_k = 0; half_k < 2; ++half_k) {
            for (int kt_i = 0; kt_i < 4; ++kt_i) {
                uint32_t aw0 = __shfl_sync(0xffffffffu, half_k == 0 ? a[0] : a[2], (g << 2) | kt_i);
                uint32_t aw1 = __shfl_sync(0xffffffffu, half_k == 0 ? a[1] : a[3], (g << 2) | kt_i);
                uint32_t bw  = __shfl_sync(0xffffffffu, half_k == 0 ? b0 : b1, b_src_base | kt_i);
                const bf16_t* a0p = (const bf16_t*)&aw0;
                const bf16_t* a1p = (const bf16_t*)&aw1;
                const bf16_t* bp  = (const bf16_t*)&bw;
                sum0 += lf_bf(a0p[0]) * lf_bf(bp[0]) + lf_bf(a0p[1]) * lf_bf(bp[1]);
                sum1 += lf_bf(a1p[0]) * lf_bf(bp[0]) + lf_bf(a1p[1]) * lf_bf(bp[1]);
            }
        }
        d[col_off] += sum0;
        d[2 + col_off] += sum1;
    }
#endif
}

// Coalesced `M == 1` BF16 GEMV (`grid = [ceil(N / 4), 1, 1], block = [128, 1, 1]`).
// `a.w_codes` points to `const bf16_t* [N, K]`.
LF_KERNEL(ink2_bf16_gemv_m1, Ink2W8A16GemmArgs) {
    __shared__ __align__(16) float s_x[2048];

    int N = a.n;
    int K = a.k;
    if (a.m <= 0 || N <= 0 || K <= 0) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nr = (int)blockIdx.x * 4 + wid;
    const bf16_t* w_all = (const bf16_t*)a.w_codes;
    const bf16_t* w_row = (nr < N) ? (w_all + (int64_t)nr * K) : nullptr;
    float acc = 0.f;

    for (int k_tile = 0; k_tile < K; k_tile += 2048) {
        int k_len = min(2048, K - k_tile);
        for (int i = threadIdx.x; i < k_len; i += 128) {
            s_x[i] = lf_bf(__ldg(a.x_bf16 + k_tile + i));
        }
        __syncthreads();

        if (w_row != nullptr) {
            const bf16_t* w_sub = w_row + k_tile;
            bool aligned16 = (((uintptr_t)w_sub & 15u) == 0);
            int k_vec = aligned16 ? (k_len & ~7) : 0;
            for (int c = lane * 8; c < k_vec; c += 256) {
                uint4 wu = __ldg((const uint4*)(w_sub + c));
                const bf16_t* wp = (const bf16_t*)&wu;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(lf_bf(wp[j]), s_x[c + j], acc);
                }
            }
            for (int c = k_vec + lane; c < k_len; c += 32) {
                acc = fmaf(lf_bf(__ldg(w_sub + c)), s_x[c], acc);
            }
        }
        __syncthreads();
    }

    acc = lf_warp_sum(acc);
    if (lane == 0 && nr < N) {
        ink2_w8a16_write_elem(a.out, nr, nr, acc, a.mode, a.softcap, a._pad);
    }
}

// Small-M (`2 <= M <= 16`) BF16 Tensor-Core GEMM (`grid = [ceil(N / 16), 1, 1], block = [128, 1, 1]`):
// Double-buffered `cp.async.cg` 128-byte coalesced row loads into `s_w[2][16][72]` + `HMMA.16816.BF16`.
LF_KERNEL(ink2_bf16_gemm_m16, Ink2W8A16GemmArgs) {
    __shared__ __align__(16) bf16_t s_w[2][16][72];
    __shared__ __align__(16) bf16_t s_x[2][16][72];
    __shared__ float s_acc[4][16][16];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    int n0 = (int)blockIdx.x * 16;
    if (M <= 0 || n0 >= N || K <= 0) return;

    const bf16_t* w_all = (const bf16_t*)a.w_codes;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wr = tid >> 3;
    int wc = (tid & 7) * 8;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    bool fast_k64 = ((K & 63) == 0) && (((uintptr_t)w_all & 15u) == 0) && (((uintptr_t)a.x_bf16 & 15u) == 0);
    if (fast_k64) {
        int n_steps = K >> 6;
        auto stage_load = [&](int st, int k0) {
            const bf16_t* gw = w_all + (int64_t)(n0 + wr) * K + k0 + wc;
            const bf16_t* gx = a.x_bf16 + (int64_t)wr * K + k0 + wc;
#if LF_ARCH >= 800
            uint32_t sw_a = (uint32_t)__cvta_generic_to_shared(&s_w[st][wr][wc]);
            uint32_t sx_a = (uint32_t)__cvta_generic_to_shared(&s_x[st][wr][wc]);
            if (n0 + wr < N) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_a), "l"(gw));
            } else {
                *(uint4*)&s_w[st][wr][wc] = make_uint4(0, 0, 0, 0);
            }
            if (wr < M) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sx_a), "l"(gx));
            } else {
                *(uint4*)&s_x[st][wr][wc] = make_uint4(0, 0, 0, 0);
            }
            asm volatile("cp.async.commit_group;\n");
#else
            *(uint4*)&s_w[st][wr][wc] = (n0 + wr < N) ? __ldg((const uint4*)gw) : make_uint4(0, 0, 0, 0);
            *(uint4*)&s_x[st][wr][wc] = (wr < M) ? __ldg((const uint4*)gx) : make_uint4(0, 0, 0, 0);
#endif
        };

        stage_load(0, 0);
        for (int step = 0; step < n_steps; ++step) {
            int cur = step & 1;
            if (step + 1 < n_steps) {
                stage_load((step + 1) & 1, (step + 1) * 64);
#if LF_ARCH >= 800
                asm volatile("cp.async.wait_group 1;\n");
#endif
            } else {
#if LF_ARCH >= 800
                asm volatile("cp.async.wait_group 0;\n");
#endif
            }
            __syncthreads();

            int s_col = wid * 16;
            uint32_t af[4] = {
                *(const uint32_t*)&s_w[cur][g][s_col + 2 * t],
                *(const uint32_t*)&s_w[cur][8 + g][s_col + 2 * t],
                *(const uint32_t*)&s_w[cur][g][s_col + 8 + 2 * t],
                *(const uint32_t*)&s_w[cur][8 + g][s_col + 8 + 2 * t],
            };
            uint32_t b0 = *(const uint32_t*)&s_x[cur][g][s_col + 2 * t];
            uint32_t b1 = *(const uint32_t*)&s_x[cur][g][s_col + 8 + 2 * t];
            ink2_mma_bf16_m16n8k16_mtp(acc0, af, b0, b1);
            if (M > 8) {
                uint32_t b2 = *(const uint32_t*)&s_x[cur][8 + g][s_col + 2 * t];
                uint32_t b3 = *(const uint32_t*)&s_x[cur][8 + g][s_col + 8 + 2 * t];
                ink2_mma_bf16_m16n8k16_mtp(acc1, af, b2, b3);
            }
            __syncthreads();
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_w[0][wr][wc + j] = (n0 + wr < N && k0 + wc + j < K) ? __ldg(w_all + (int64_t)(n0 + wr) * K + k0 + wc + j) : (bf16_t)0;
                s_x[0][wr][wc + j] = (wr < M && k0 + wc + j < K) ? __ldg(a.x_bf16 + (int64_t)wr * K + k0 + wc + j) : (bf16_t)0;
            }
            __syncthreads();

            int s_col = wid * 16;
            if (k0 + s_col < K) {
                uint32_t af[4] = {
                    *(const uint32_t*)&s_w[0][g][s_col + 2 * t],
                    *(const uint32_t*)&s_w[0][8 + g][s_col + 2 * t],
                    *(const uint32_t*)&s_w[0][g][s_col + 8 + 2 * t],
                    *(const uint32_t*)&s_w[0][8 + g][s_col + 8 + 2 * t],
                };
                uint32_t b0 = *(const uint32_t*)&s_x[0][g][s_col + 2 * t];
                uint32_t b1 = *(const uint32_t*)&s_x[0][g][s_col + 8 + 2 * t];
                ink2_mma_bf16_m16n8k16_mtp(acc0, af, b0, b1);
                if (M > 8) {
                    uint32_t b2 = *(const uint32_t*)&s_x[0][8 + g][s_col + 2 * t];
                    uint32_t b3 = *(const uint32_t*)&s_x[0][8 + g][s_col + 8 + 2 * t];
                    ink2_mma_bf16_m16n8k16_mtp(acc1, af, b2, b3);
                }
            }
            __syncthreads();
        }
    }

    s_acc[wid][2 * t][g] = acc0[0];
    s_acc[wid][2 * t + 1][g] = acc0[1];
    s_acc[wid][2 * t][8 + g] = acc0[2];
    s_acc[wid][2 * t + 1][8 + g] = acc0[3];
    if (M > 8) {
        s_acc[wid][8 + 2 * t][g] = acc1[0];
        s_acc[wid][8 + 2 * t + 1][g] = acc1[1];
        s_acc[wid][8 + 2 * t][8 + g] = acc1[2];
        s_acc[wid][8 + 2 * t + 1][8 + g] = acc1[3];
    }
    __syncthreads();

    int total_out = M * 16;
    for (int idx = tid; idx < total_out; idx += 128) {
        int m_row = idx >> 4;
        int n_loc = idx & 15;
        int n_col = n0 + n_loc;
        if (n_col < N) {
            float sum = s_acc[0][m_row][n_loc]
                + s_acc[1][m_row][n_loc]
                + s_acc[2][m_row][n_loc]
                + s_acc[3][m_row][n_loc];
            ink2_w8a16_write_elem(a.out, (int64_t)m_row * N + n_col, n_col, sum, a.mode, a.softcap, a._pad);
        }
    }
}

// Coalesced `M == 1` W8A16 GEMV (`grid = [ceil(N / 4), 1, 1], block = [128, 1, 1]`):
// 4 warps/CTA (1 row/warp), 128-bit `uint4` (512B contiguous/warp) `E4M3` weight loads + shared-memory `x`.
LF_KERNEL(ink2_w8a16_gemv_m1, Ink2W8A16GemmArgs) {
    __shared__ __align__(16) float s_x[2048];

    int N = a.n;
    int K = a.k;
    if (a.m <= 0 || N <= 0 || K <= 0) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nr = (int)blockIdx.x * 4 + wid;
    const uint8_t* w_row = (nr < N) ? (a.w_codes + (int64_t)nr * K) : nullptr;
    float acc = 0.f;

    for (int k_tile = 0; k_tile < K; k_tile += 2048) {
        int k_len = min(2048, K - k_tile);
        for (int i = threadIdx.x; i < k_len; i += 128) {
            s_x[i] = lf_bf(__ldg(a.x_bf16 + k_tile + i));
        }
        __syncthreads();

        if (w_row != nullptr) {
            const uint8_t* w_sub = w_row + k_tile;
            bool aligned16 = (((uintptr_t)w_sub & 15u) == 0);
            int k_vec = aligned16 ? (k_len & ~15) : 0;
            for (int c = lane * 16; c < k_vec; c += 512) {
                uint4 wu = __ldg((const uint4*)(w_sub + c));
                const uint16_t* wp = (const uint16_t*)&wu;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    uint32_t f16x2 = ink2_e4m3x2_to_f16x2(wp[p]);
                    const __half* hp = (const __half*)&f16x2;
                    acc = fmaf(__half2float(hp[0]), s_x[c + 2 * p], acc);
                    acc = fmaf(__half2float(hp[1]), s_x[c + 2 * p + 1], acc);
                }
            }
            for (int c = k_vec + lane; c < k_len; c += 32) {
                acc = fmaf(lf_e4m3_to_f32(__ldg(w_sub + c)), s_x[c], acc);
            }
        }
        __syncthreads();
    }

    acc = lf_warp_sum(acc);
    if (lane == 0 && nr < N) {
        float scaled = acc * __ldg(a.w_scales + nr);
        ink2_w8a16_write_elem(a.out, nr, nr, scaled, a.mode, a.softcap, a._pad);
    }
}

// Small-M (`1 <= M <= 16`) W8A16 Tensor-Core GEMM (`grid = [ceil(N / 16), 1, 1], block = [128, 1, 1]`):
// Double-buffered `cp.async.cg` 128-byte coalesced row loads into `s_w[2][16][144]` + `HMMA.16816.F32`.
LF_KERNEL(ink2_w8a16_gemm_m16, Ink2W8A16GemmArgs) {
    __shared__ __align__(16) uint8_t s_w[2][16][144];
    __shared__ __align__(16) __half  s_x[2][16][136];
    __shared__ float s_acc[4][16][16];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    int n0 = (int)blockIdx.x * 16;
    if (M <= 0 || n0 >= N) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wr = tid >> 3;
    int wc = (tid & 7) * 16;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    bool fast_k128 = ((K & 127) == 0) && (((uintptr_t)a.w_codes & 15u) == 0) && (((uintptr_t)a.x_bf16 & 15u) == 0);
    if (fast_k128 && K > 0) {
        int n_steps = K >> 7;
        auto stage_load = [&](int st, int k0) {
            const uint8_t* gw = a.w_codes + (int64_t)(n0 + wr) * K + k0 + wc;
#if LF_ARCH >= 800
            uint32_t sw_a = (uint32_t)__cvta_generic_to_shared(&s_w[st][wr][wc]);
            if (n0 + wr < N) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_a), "l"(gw));
            } else {
                *(uint4*)&s_w[st][wr][wc] = make_uint4(0, 0, 0, 0);
            }
#else
            *(uint4*)&s_w[st][wr][wc] = (n0 + wr < N) ? __ldg((const uint4*)gw) : make_uint4(0, 0, 0, 0);
#endif
            if (wr < M) {
                const uint4* gx = (const uint4*)(a.x_bf16 + (int64_t)wr * K + k0 + wc);
                uint4 u0 = __ldg(gx);
                uint4 u1 = __ldg(gx + 1);
                const bf16_t* b0 = (const bf16_t*)&u0;
                const bf16_t* b1 = (const bf16_t*)&u1;
                __half2* dx = (__half2*)&s_x[st][wr][wc];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dx[j] = __floats2half2_rn(lf_bf(b0[2 * j]), lf_bf(b0[2 * j + 1]));
                    dx[4 + j] = __floats2half2_rn(lf_bf(b1[2 * j]), lf_bf(b1[2 * j + 1]));
                }
            } else {
                uint4* dx4 = (uint4*)&s_x[st][wr][wc];
                dx4[0] = make_uint4(0, 0, 0, 0);
                dx4[1] = make_uint4(0, 0, 0, 0);
            }
#if LF_ARCH >= 800
            asm volatile("cp.async.commit_group;\n");
#endif
        };

        stage_load(0, 0);
        for (int step = 0; step < n_steps; ++step) {
            int cur = step & 1;
            if (step + 1 < n_steps) {
                stage_load((step + 1) & 1, (step + 1) * 128);
#if LF_ARCH >= 800
                asm volatile("cp.async.wait_group 1;\n");
#endif
            } else {
#if LF_ARCH >= 800
                asm volatile("cp.async.wait_group 0;\n");
#endif
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int s_col = wid * 32 + ks * 16;
                uint16_t p0 = *(const uint16_t*)&s_w[cur][g][s_col + 2 * t];
                uint16_t p1 = *(const uint16_t*)&s_w[cur][8 + g][s_col + 2 * t];
                uint16_t p2 = *(const uint16_t*)&s_w[cur][g][s_col + 8 + 2 * t];
                uint16_t p3 = *(const uint16_t*)&s_w[cur][8 + g][s_col + 8 + 2 * t];
                uint32_t af[4] = {
                    ink2_e4m3x2_to_f16x2(p0),
                    ink2_e4m3x2_to_f16x2(p1),
                    ink2_e4m3x2_to_f16x2(p2),
                    ink2_e4m3x2_to_f16x2(p3),
                };
                uint32_t b0 = *(const uint32_t*)&s_x[cur][g][s_col + 2 * t];
                uint32_t b1 = *(const uint32_t*)&s_x[cur][g][s_col + 8 + 2 * t];
                ink2_mma_f16_m16n8k16(acc0, af, b0, b1);
                if (M > 8) {
                    uint32_t b2 = *(const uint32_t*)&s_x[cur][8 + g][s_col + 2 * t];
                    uint32_t b3 = *(const uint32_t*)&s_x[cur][8 + g][s_col + 8 + 2 * t];
                    ink2_mma_f16_m16n8k16(acc1, af, b2, b3);
                }
            }
            __syncthreads();
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 128) {
            if (n0 + wr < N && k0 + wc + 16 <= K && (((uintptr_t)(a.w_codes + (int64_t)(n0 + wr) * K + k0 + wc) & 15u) == 0)) {
                *(uint4*)&s_w[0][wr][wc] = __ldg((const uint4*)(a.w_codes + (int64_t)(n0 + wr) * K + k0 + wc));
            } else {
#pragma unroll
                for (int b = 0; b < 16; ++b) {
                    s_w[0][wr][wc + b] = (n0 + wr < N && k0 + wc + b < K)
                        ? __ldg(a.w_codes + (int64_t)(n0 + wr) * K + k0 + wc + b)
                        : 0u;
                }
            }
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                float xv = (wr < M && k0 + wc + b < K)
                    ? lf_bf(__ldg(a.x_bf16 + (int64_t)wr * K + k0 + wc + b))
                    : 0.f;
                s_x[0][wr][wc + b] = __float2half_rn(xv);
            }
            __syncthreads();

            int k_sub = k0 + wid * 32;
            if (k_sub < K) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int s_col = wid * 32 + ks * 16;
                    uint16_t p0 = *(const uint16_t*)&s_w[0][g][s_col + 2 * t];
                    uint16_t p1 = *(const uint16_t*)&s_w[0][8 + g][s_col + 2 * t];
                    uint16_t p2 = *(const uint16_t*)&s_w[0][g][s_col + 8 + 2 * t];
                    uint16_t p3 = *(const uint16_t*)&s_w[0][8 + g][s_col + 8 + 2 * t];
                    uint32_t af[4] = {
                        ink2_e4m3x2_to_f16x2(p0),
                        ink2_e4m3x2_to_f16x2(p1),
                        ink2_e4m3x2_to_f16x2(p2),
                        ink2_e4m3x2_to_f16x2(p3),
                    };
                    uint32_t b0 = *(const uint32_t*)&s_x[0][g][s_col + 2 * t];
                    uint32_t b1 = *(const uint32_t*)&s_x[0][g][s_col + 8 + 2 * t];
                    ink2_mma_f16_m16n8k16(acc0, af, b0, b1);
                    if (M > 8) {
                        uint32_t b2 = *(const uint32_t*)&s_x[0][8 + g][s_col + 2 * t];
                        uint32_t b3 = *(const uint32_t*)&s_x[0][8 + g][s_col + 8 + 2 * t];
                        ink2_mma_f16_m16n8k16(acc1, af, b2, b3);
                    }
                }
            }
            __syncthreads();
        }
    }

    s_acc[wid][2 * t][g] = acc0[0];
    s_acc[wid][2 * t + 1][g] = acc0[1];
    s_acc[wid][2 * t][8 + g] = acc0[2];
    s_acc[wid][2 * t + 1][8 + g] = acc0[3];
    if (M > 8) {
        s_acc[wid][8 + 2 * t][g] = acc1[0];
        s_acc[wid][8 + 2 * t + 1][g] = acc1[1];
        s_acc[wid][8 + 2 * t][8 + g] = acc1[2];
        s_acc[wid][8 + 2 * t + 1][8 + g] = acc1[3];
    }
    __syncthreads();

    int total_out = M * 16;
    for (int idx = tid; idx < total_out; idx += 128) {
        int m_row = idx >> 4;
        int n_loc = idx & 15;
        int n_col = n0 + n_loc;
        if (n_col < N) {
            float sum = s_acc[0][m_row][n_loc]
                + s_acc[1][m_row][n_loc]
                + s_acc[2][m_row][n_loc]
                + s_acc[3][m_row][n_loc];
            float scaled = sum * __ldg(a.w_scales + n_col);
            ink2_w8a16_write_elem(a.out, (int64_t)m_row * N + n_col, n_col, scaled, a.mode, a.softcap, a._pad);
        }
    }
}

// Prefill (`M >= 64, K % 64 == 0`) SM120 FP8 Tensor-Core GEMM (`grid = [ceil(N / 128), ceil(M / 128), 1], block = [256, 1, 1]`):
// 8 warps (`4 × 2`), double-buffered `cp.async.cg` into bank-conflict-free `[128][80]` `E4M3` tiles + `QMMA.SF.16832`.
LF_KERNEL(ink2_fp8_tc_gemm_128x128, Ink2Fp8TcGemmArgs) {
    __shared__ __align__(16) uint8_t s_w[2][128][80];
    __shared__ __align__(16) uint8_t s_x[2][128][80];
    __shared__ __align__(16) uint8_t s_xs[2][128][4];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    int n_cta = (int)blockIdx.x * 128;
    int m_cta = (int)blockIdx.y * 128;
    if (n_cta >= N || m_cta >= M || K <= 0 || (K & 63) != 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid & 3;
    int wm = wid >> 2;
    int k32_steps = K >> 5;
    int n_steps = K >> 6;

    float acc[2][8][4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.f;
        }
    }

    auto stage_load = [&](int st, int step) {
        int k0 = step * 64;
        int ks0 = step * 2;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = tid + u * 256;
            int r = idx >> 2;
            int c16 = (idx & 3) * 16;
            const uint8_t* gw = a.w_codes + (int64_t)(n_cta + r) * K + k0 + c16;
            const uint8_t* gx = a.x_q + (int64_t)(m_cta + r) * K + k0 + c16;
#if LF_ARCH >= 800
            uint32_t sw_a = (uint32_t)__cvta_generic_to_shared(&s_w[st][r][c16]);
            uint32_t sx_a = (uint32_t)__cvta_generic_to_shared(&s_x[st][r][c16]);
            if (n_cta + r < N) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_a), "l"(gw));
            } else {
                *(uint4*)&s_w[st][r][c16] = make_uint4(0, 0, 0, 0);
            }
            if (m_cta + r < M) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sx_a), "l"(gx));
            } else {
                *(uint4*)&s_x[st][r][c16] = make_uint4(0, 0, 0, 0);
            }
#else
            *(uint4*)&s_w[st][r][c16] = (n_cta + r < N) ? __ldg((const uint4*)gw) : make_uint4(0, 0, 0, 0);
            *(uint4*)&s_x[st][r][c16] = (m_cta + r < M) ? __ldg((const uint4*)gx) : make_uint4(0, 0, 0, 0);
#endif
        }
        if (tid < 128) {
            if (m_cta + tid < M) {
                uint16_t sc2 = __ldg((const uint16_t*)(a.x_scale + (int64_t)(m_cta + tid) * k32_steps + ks0));
                s_xs[st][tid][0] = (uint8_t)(sc2 & 0xFFu);
                s_xs[st][tid][1] = (uint8_t)(sc2 >> 8);
            } else {
                s_xs[st][tid][0] = 0u;
                s_xs[st][tid][1] = 0u;
            }
        }
#if LF_ARCH >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

    const uint32_t sfa = 0x7F7F7F7Fu; // UE8M0 127 = 2^0 = 1.0 exact
    stage_load(0, 0);
    for (int step = 0; step < n_steps; ++step) {
        int cur = step & 1;
        if (step + 1 < n_steps) {
            stage_load((step + 1) & 1, step + 1);
#if LF_ARCH >= 800
            asm volatile("cp.async.wait_group 1;\n");
#endif
        } else {
#if LF_ARCH >= 800
            asm volatile("cp.async.wait_group 0;\n");
#endif
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k_off = ks * 32;
            uint32_t ra[2][4];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr = wn * 32 + ni * 16;
                ra[ni][0] = *(const uint32_t*)&s_w[cur][nr + g][k_off + 4 * t0];
                ra[ni][1] = *(const uint32_t*)&s_w[cur][nr + 8 + g][k_off + 4 * t0];
                ra[ni][2] = *(const uint32_t*)&s_w[cur][nr + g][k_off + 16 + 4 * t0];
                ra[ni][3] = *(const uint32_t*)&s_w[cur][nr + 8 + g][k_off + 16 + 4 * t0];
            }
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr = wm * 64 + mi * 8;
                uint32_t rb[2] = {
                    *(const uint32_t*)&s_x[cur][mr + g][k_off + 4 * t0],
                    *(const uint32_t*)&s_x[cur][mr + g][k_off + 16 + 4 * t0],
                };
                uint32_t sfb = (uint32_t)s_xs[cur][mr + g][ks];
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    ink2_mma_mxfp8_m16n8k32(acc[ni][mi], ra[ni], rb, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n0 = n_cta + wn * 32 + ni * 16 + g;
        int n1 = n0 + 8;
        float ws0 = (n0 < N) ? __ldg(a.w_scales + n0) : 0.f;
        float ws1 = (n1 < N) ? __ldg(a.w_scales + n1) : 0.f;
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0;
            int m1 = m0 + 1;
            if (m0 < M) {
                if (n0 < N) {
                    ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n0, n0, acc[ni][mi][0] * ws0, a.mode, a.softcap, a.unpadded_n);
                }
                if (n1 < N) {
                    ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n1, n1, acc[ni][mi][2] * ws1, a.mode, a.softcap, a.unpadded_n);
                }
            }
            if (m1 < M) {
                if (n0 < N) {
                    ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n0, n0, acc[ni][mi][1] * ws0, a.mode, a.softcap, a.unpadded_n);
                }
                if (n1 < N) {
                    ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n1, n1, acc[ni][mi][3] * ws1, a.mode, a.softcap, a.unpadded_n);
                }
            }
        }
    }
}

// Batched / Prefill (`M > 16`) W8A16 Tensor-Core GEMM (`grid = [ceil(N / 64), ceil(M / 64), 1], block = [128, 1, 1]`):
// 4 warps arranged `2 × 2`, each computing a `32 × 32` output sub-tile from shared-memory unpacked `f16` tiles.
LF_KERNEL(ink2_w8a16_gemm_m64, Ink2W8A16GemmArgs) {
    __shared__ __half s_w[64][40];
    __shared__ __half s_x[64][40];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    int n_cta = (int)blockIdx.x * 64;
    int m_cta = (int)blockIdx.y * 64;
    if (n_cta >= N || m_cta >= M) return;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wn = wid & 1;
    int wm = wid >> 1;
    int n_sub = wn * 32;
    int m_sub = wm * 32;

    float acc[2][4][4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Cooperatively unpack `64 × 32` `W_e4m3` (1024 `uint16_t` pairs = 8 pairs/thread) and `X_bf16`
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            int p_idx = (int)threadIdx.x + u * 128;
            int r = p_idx >> 4;
            int c2 = (p_idx & 15) * 2;
            uint16_t wp = (n_cta + r < N && k0 + c2 + 1 < K)
                ? __ldg((const uint16_t*)(a.w_codes + (int64_t)(n_cta + r) * K + k0 + c2))
                : 0u;
            uint32_t wf16 = ink2_e4m3x2_to_f16x2(wp);
            *(uint32_t*)&s_w[r][c2] = wf16;

            float x0 = (m_cta + r < M && k0 + c2 < K)
                ? lf_bf(__ldg(a.x_bf16 + (int64_t)(m_cta + r) * K + k0 + c2))
                : 0.f;
            float x1 = (m_cta + r < M && k0 + c2 + 1 < K)
                ? lf_bf(__ldg(a.x_bf16 + (int64_t)(m_cta + r) * K + k0 + c2 + 1))
                : 0.f;
            __half2 xh2 = __floats2half2_rn(x0, x1);
            *(uint32_t*)&s_x[r][c2] = *(const uint32_t*)&xh2;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k_off = ks * 16;
            uint32_t af[2][4];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr = n_sub + ni * 16;
                af[ni][0] = *(const uint32_t*)&s_w[nr + g][k_off + 2 * t];
                af[ni][1] = *(const uint32_t*)&s_w[nr + 8 + g][k_off + 2 * t];
                af[ni][2] = *(const uint32_t*)&s_w[nr + g][k_off + 8 + 2 * t];
                af[ni][3] = *(const uint32_t*)&s_w[nr + 8 + g][k_off + 8 + 2 * t];
            }
            uint32_t bf[4][2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr = m_sub + mi * 8;
                bf[mi][0] = *(const uint32_t*)&s_x[mr + g][k_off + 2 * t];
                bf[mi][1] = *(const uint32_t*)&s_x[mr + g][k_off + 8 + 2 * t];
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    ink2_mma_f16_m16n8k16(acc[ni][mi], af[ni], bf[mi][0], bf[mi][1]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n_col0 = n_cta + n_sub + ni * 16 + g;
        int n_col1 = n_col0 + 8;
        float sc0 = (n_col0 < N) ? __ldg(a.w_scales + n_col0) : 0.f;
        float sc1 = (n_col1 < N) ? __ldg(a.w_scales + n_col1) : 0.f;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m_row0 = m_cta + m_sub + mi * 8 + 2 * t;
            int m_row1 = m_row0 + 1;
            if (m_row0 < M && n_col0 < N) {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row0 * N + n_col0, n_col0, acc[ni][mi][0] * sc0, a.mode, a.softcap, a._pad);
            }
            if (m_row1 < M && n_col0 < N) {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row1 * N + n_col0, n_col0, acc[ni][mi][1] * sc0, a.mode, a.softcap, a._pad);
            }
            if (m_row0 < M && n_col1 < N) {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row0 * N + n_col1, n_col1, acc[ni][mi][2] * sc1, a.mode, a.softcap, a._pad);
            }
            if (m_row1 < M && n_col1 < N) {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row1 * N + n_col1, n_col1, acc[ni][mi][3] * sc1, a.mode, a.softcap, a._pad);
            }
        }
    }
}

// Coalesced per-row `e4m3` FP8 fold + softcap + greedy/Gumbel stage 1 (`grid = [ceil(vocab_size / 128), 1, 1], block = [256, 1, 1]`):
// Halves `fold_weight` HBM3e reads across all 7 Markov steps (`uint2` = 8 `e4m3` bytes/lane vs `uint4` = 16 BF16 bytes/lane).
LF_KERNEL(ink2_mtp_fold_stage1_fp8, Ink2MtpFoldFp8Args) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float temp = a.temp_ptr ? a.temp_ptr[0] : 0.f;
    bool greedy = (temp <= 1e-5f);
    bool do_write = (a.write_logits != 0) || !greedy;
    float inv_t = greedy ? 0.f : (1.f / temp);
    uint64_t seed = a.rng_ptr ? a.rng_ptr[0] : 1ULL;
    uint64_t step_salt = seed ^ ((uint64_t)(a.step_idx + 1) * 0x9E3779B97F4A7C15ULL);

    float lat[8] = {0.f};
    if (a.rank == 256) {
        uint4 lu = *(const uint4*)(a.latent + lane * 8);
        const bf16_t* lb = (const bf16_t*)&lu;
#pragma unroll
        for (int j = 0; j < 8; ++j) lat[j] = lf_bf(lb[j]);
    }

    float w_best_v = -INFINITY;
    int32_t w_best_i = INT32_MAX;
    int v_base = (int)blockIdx.x * 128 + wid * 16;

    if (a.rank == 256 && v_base + 16 <= a.unpadded_vocab) {
        float my_base_fb = (lane < 16)
            ? (__ldg(a.base_logits + v_base + lane) + lf_bf(__ldg(a.fold_bias + v_base + lane)))
            : 0.f;
        float my_wscale = (lane < 16) ? __ldg(a.fold_scale + v_base + lane) : 0.f;
        float my_dot = 0.f;
#pragma unroll
        for (int r4 = 0; r4 < 16; r4 += 4) {
            uint2 wu[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                wu[u] = __ldg((const uint2*)(a.fold_weight + (int64_t)(v_base + r4 + u) * 256 + lane * 8));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint16_t* wp16 = (const uint16_t*)&wu[u];
                float dot = 0.f;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t f16x2 = ink2_e4m3x2_to_f16x2(wp16[p]);
                    const __half* hp = (const __half*)&f16x2;
                    dot = fmaf(lat[2 * p], __half2float(hp[0]), dot);
                    dot = fmaf(lat[2 * p + 1], __half2float(hp[1]), dot);
                }
                dot = lf_warp_sum(dot);
                if (lane == r4 + u) my_dot = dot;
            }
        }
        if (lane < 16) {
            int v = v_base + lane;
            float raw = my_base_fb + my_dot * my_wscale;
            float logit = a.softcap > 0.f ? a.softcap * tanhf(raw / a.softcap) : raw;
            if (do_write) {
                a.out_logits[v] = logit;
            }
            w_best_v = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)v))));
            w_best_i = v;
        }
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, w_best_v, mask);
            int32_t oi = __shfl_xor_sync(0xffffffffu, w_best_i, mask);
            if (ov > w_best_v || (ov == w_best_v && oi < w_best_i)) {
                w_best_v = ov;
                w_best_i = oi;
            }
        }
    } else {
        for (int r = 0; r < 16; ++r) {
            int v = v_base + r;
            if (v >= a.vocab_size) break;
            if (v >= a.unpadded_vocab) {
                if (lane == 0 && do_write) {
                    a.out_logits[v] = -INFINITY;
                }
                continue;
            }
            float dot = 0.f;
            if (a.rank == 256) {
                uint2 wu = __ldg((const uint2*)(a.fold_weight + (int64_t)v * 256 + lane * 8));
                const uint16_t* wp16 = (const uint16_t*)&wu;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t f16x2 = ink2_e4m3x2_to_f16x2(wp16[p]);
                    const __half* hp = (const __half*)&f16x2;
                    dot = fmaf(lat[2 * p], __half2float(hp[0]), dot);
                    dot = fmaf(lat[2 * p + 1], __half2float(hp[1]), dot);
                }
            } else {
                const uint8_t* wr = a.fold_weight + (int64_t)v * a.rank;
                for (int c = lane; c < a.rank; c += 32) {
                    dot = fmaf(lf_bf(a.latent[c]), lf_e4m3_to_f32(wr[c]), dot);
                }
            }
            dot = lf_warp_sum(dot);
            if (lane == 0) {
                float raw = a.base_logits[v] + dot * a.fold_scale[v] + lf_bf(a.fold_bias[v]);
                float logit = a.softcap > 0.f ? a.softcap * tanhf(raw / a.softcap) : raw;
                if (do_write) {
                    a.out_logits[v] = logit;
                }
                float sc = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)v))));
                if (sc > w_best_v || (sc == w_best_v && v < w_best_i)) {
                    w_best_v = sc;
                    w_best_i = v;
                }
            }
        }
    }

    if (lane == 0) {
        s_val[wid] = w_best_v;
        s_idx[wid] = w_best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_idx[lane] : INT32_MAX;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            a.part_vals[blockIdx.x] = bv;
            a.part_idxs[blockIdx.x] = bi;
        }
    }
}
