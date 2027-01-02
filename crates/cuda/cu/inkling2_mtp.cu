// Inkling 2 DSpark MTP drafter kernels (`inkling2_mtp.cu`).
#include "inkling2_common.cuh"

LF_DEV uint32_t ink2_e4m3x2_to_f16x2_early(uint16_t packed_e4m3x2) {
    return lf_e4m3x2_to_f16x2_u32(packed_e4m3x2);
}

LF_DEV uint2 ink2_mtp_load_fp8x4_to_bf16(const void* base, int64_t elem_off) {
    uint32_t raw4 = __ldg((const uint32_t*)((const uint8_t*)base + elem_off));
    uint32_t h01 = ink2_e4m3x2_to_f16x2_early((uint16_t)(raw4 & 0xFFFFu));
    uint32_t h23 = ink2_e4m3x2_to_f16x2_early((uint16_t)(raw4 >> 16));
    const __half* p01 = (const __half*)&h01;
    const __half* p23 = (const __half*)&h23;
    uint2 out;
    bf16_t* dst = (bf16_t*)&out;
    dst[0] = lf_tobf(__half2float(p01[0]));
    dst[1] = lf_tobf(__half2float(p01[1]));
    dst[2] = lf_tobf(__half2float(p23[0]));
    dst[3] = lf_tobf(__half2float(p23[1]));
    return out;
}

LF_KERNEL(ink2_df2_pack_taps, Ink2MtpMixArgs) {
    lf_pdl_wait();
    int tok = blockIdx.x;
    int tap = blockIdx.y;
    int width = a.hidden / 8;
    const uint4* src = (const uint4*)a.taps[tap] + tok * width;
    uint4* dst = (uint4*)a.out + (tok * a.num_taps + tap) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dst[i] = src[i];
    lf_pdl_launch();
}

LF_KERNEL(ink2_mtp_mix_rmsnorm, Ink2MtpMixArgs) {
    int tok = blockIdx.x;
    lf_pdl_wait();
    if (tok >= a.tokens) {
        lf_pdl_launch();
        return;
    }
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
    lf_pdl_launch();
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
    lf_pdl_wait();
    if (a.mode == 4) {
        // Batched `qkv_proj` (`grid = [B * bs, n_q + n_kv, 1]`, `a.ctx_len = B * bs`, `a.bs = bs`):
        if (s >= a.ctx_len) {
            lf_pdl_launch();
            return;
        }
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
        lf_pdl_launch();
        return;
    } else if (a.mode == 5) {
        // Batched `commit_taps` `kv_proj_ctx` (`grid = [total_committed, n_kv, 1]`, `a.ctx_len = total_committed`):
        if (s >= a.ctx_len) {
            lf_pdl_launch();
            return;
        }
        int kh = blockIdx.y;
        if (kh >= a.n_kv) {
            lf_pdl_launch();
            return;
        }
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
        lf_pdl_launch();
        return;
    }
    // Optional device-side accepted-count clamp (`a.ctx_len < 0` -> `*(const int32_t*)a.q_norm` holds `emitted`)!
    int eff_bs = (a.ctx_len < 0 && a.q_norm != nullptr) ? min(a.bs, *(const int32_t*)a.q_norm) : a.bs;
    if (s >= eff_bs) {
        lf_pdl_launch();
        return;
    }

    int ctx_len = a.pos_ptr ? a.pos_ptr[0] : a.ctx_len;
    int pos = ctx_len + s;
    if (a.mode == 0) {
        int kh = blockIdx.y;
        if (kh >= a.n_kv) return;
        bf16_t* k_vec = a.k + (int64_t)s * kv_dim + kh * hd;
        const bf16_t* v_vec = a.v + (int64_t)s * kv_dim + kh * hd;
        ink2_rms_rope_head_inplace(k_vec, a.k_norm, hd, pos, a.rope_theta, a.eps, s_red);
        int slot = (a.cache_is_ring == 1) ? (pos % a.cache_cap) : pos;
        int64_t base_off = (int64_t)slot * kv_dim + kh * hd;
        if (a.cache_is_ring == 2) {
            uint8_t* kc8 = (uint8_t*)a.ctx_k + base_off;
            uint8_t* vc8 = (uint8_t*)a.ctx_v + base_off;
            for (int d = threadIdx.x; d < hd; d += blockDim.x) {
                kc8[d] = lf_e4m3_from_f32(lf_bf(k_vec[d]));
                vc8[d] = lf_e4m3_from_f32(lf_bf(v_vec[d]));
            }
        } else {
            bf16_t* kc = a.ctx_k + base_off;
            bf16_t* vc = a.ctx_v + base_off;
            for (int d = threadIdx.x; d < hd; d += blockDim.x) {
                kc[d] = k_vec[d];
                vc[d] = v_vec[d];
            }
        }
    } else if (a.mode == 2) {
        // Packed `kv_proj_ctx` (`a.k` holds `[bs, 2 * kv_dim]`): norm+RoPE K and write `ctx_k`/`ctx_v`.
        int kh = blockIdx.y;
        if (kh >= a.n_kv) return;
        bf16_t* row = a.k + (int64_t)s * (2 * kv_dim);
        bf16_t* k_vec = row + kh * hd;
        const bf16_t* v_vec = row + kv_dim + kh * hd;
        ink2_rms_rope_head_inplace(k_vec, a.k_norm, hd, pos, a.rope_theta, a.eps, s_red);
        int slot = (a.cache_is_ring == 1) ? (pos % a.cache_cap) : pos;
        int64_t base_off = (int64_t)slot * kv_dim + kh * hd;
        if (a.cache_is_ring == 2) {
            uint8_t* kc8 = (uint8_t*)a.ctx_k + base_off;
            uint8_t* vc8 = (uint8_t*)a.ctx_v + base_off;
            for (int d = threadIdx.x; d < hd; d += blockDim.x) {
                kc8[d] = lf_e4m3_from_f32(lf_bf(k_vec[d]));
                vc8[d] = lf_e4m3_from_f32(lf_bf(v_vec[d]));
            }
        } else {
            bf16_t* kc = a.ctx_k + base_off;
            bf16_t* vc = a.ctx_v + base_off;
            for (int d = threadIdx.x; d < hd; d += blockDim.x) {
                kc[d] = k_vec[d];
                vc[d] = v_vec[d];
            }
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
    lf_pdl_launch();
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
                int slot = (a.cache_is_ring == 1) ? (cp % a.cache_cap) : cp;
                int64_t off = (int64_t)slot * kv_dim + kh * 128 + d4;
                if (a.cache_is_ring == 2) {
                    k_u2 = ink2_mtp_load_fp8x4_to_bf16(ctx_k_ptr, off);
                    v_u2 = ink2_mtp_load_fp8x4_to_bf16(ctx_v_ptr, off);
                } else {
                    k_u2 = __ldg((const uint2*)(ctx_k_ptr + off));
                    v_u2 = __ldg((const uint2*)(ctx_v_ptr + off));
                }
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
        int slot = (a.cache_is_ring == 1) ? (cp % a.cache_cap) : cp;
        int64_t base_off = (int64_t)slot * kv_dim + kh * hd;
        float kv_f = 0.f, vv_f = 0.f;
        if (threadIdx.x < hd) {
            if (a.cache_is_ring == 2) {
                kv_f = lf_e4m3_to_f32(((const uint8_t*)ctx_k_ptr)[base_off + threadIdx.x]);
                vv_f = lf_e4m3_to_f32(((const uint8_t*)ctx_v_ptr)[base_off + threadIdx.x]);
            } else {
                kv_f = lf_bf(ctx_k_ptr[base_off + threadIdx.x]);
                vv_f = lf_bf(ctx_v_ptr[base_off + threadIdx.x]);
            }
        }
        float prod = (threadIdx.x < hd) ? (s_q[threadIdx.x] * kv_f) : 0.f;
        float dot = ink2_block_sum(prod, s_red) * sm_scale;
        float m_new = fmaxf(m_run, dot);
        float alpha = (m_run == -FLT_MAX) ? 0.f : expf(m_run - m_new);
        float beta = expf(dot - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        if (threadIdx.x < hd) {
            s_acc[threadIdx.x] = s_acc[threadIdx.x] * alpha + beta * vv_f;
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
    lf_pdl_wait();
    if (b >= b_cnt || kh >= a.n_kv || split >= num_splits || cur_bs <= 0 || cur_bs > 8 || a.head_dim != 128 || a.n_q != a.n_kv * 3 || blockDim.x != 256) {
        lf_pdl_launch();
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
        lf_pdl_launch();
        return;
    }

    __shared__ uint2 s_k[32][32];
    __shared__ uint2 s_v[32][32];
    __shared__ uint16_t s_e4m3_lut[256];
    const bool fast_mtp = ((a.mode & 0x10000) != 0);
    const bool pipe_mtp = fast_mtp && ((a.mode & 0x20000) != 0);
    if (fast_mtp && a.cache_is_ring == 2 && blockDim.x >= 256) {
        if (threadIdx.x < 256) {
            uint32_t h0 = ink2_e4m3x2_to_f16x2_early((uint16_t)threadIdx.x);
            const __half* p0 = (const __half*)&h0;
            bf16_t bf = lf_tobf(__half2float(p0[0]));
            s_e4m3_lut[threadIdx.x] = *(const uint16_t*)&bf;
        }
        __syncthreads();
    }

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

    uint32_t rk_pre[4] = {0u, 0u, 0u, 0u};
    uint32_t rv_pre[4] = {0u, 0u, 0u, 0u};
    bool have_pre = pipe_mtp && a.cache_is_ring == 2 && blockDim.x >= 256 && ((t_lo << 5) + 31 < ctx_cnt);
    if (have_pre) {
        int k0_init = t_lo << 5;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int kr = wid + (r << 3);
            int cp = ctx_start + k0_init + kr;
            int64_t off = (int64_t)cp * kv_dim + kh * 128 + d4;
            rk_pre[r] = __ldg((const uint32_t*)((const uint8_t*)ctx_k_ptr + off));
            rv_pre[r] = __ldg((const uint32_t*)((const uint8_t*)ctx_v_ptr + off));
        }
    }

    for (int ti = t_lo; ti < t_hi; ++ti) {
        int k0 = ti << 5;
        if (have_pre) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int kr = wid + (r << 3);
                uint32_t uk = rk_pre[r], uv = rv_pre[r];
                uint32_t kb01 = (uint32_t)s_e4m3_lut[uk & 0xFFu] | ((uint32_t)s_e4m3_lut[(uk >> 8) & 0xFFu] << 16);
                uint32_t kb23 = (uint32_t)s_e4m3_lut[(uk >> 16) & 0xFFu] | ((uint32_t)s_e4m3_lut[uk >> 24] << 16);
                uint32_t vb01 = (uint32_t)s_e4m3_lut[uv & 0xFFu] | ((uint32_t)s_e4m3_lut[(uv >> 8) & 0xFFu] << 16);
                uint32_t vb23 = (uint32_t)s_e4m3_lut[(uv >> 16) & 0xFFu] | ((uint32_t)s_e4m3_lut[uv >> 24] << 16);
                s_k[kr][lane] = make_uint2(kb01, kb23);
                s_v[kr][lane] = make_uint2(vb01, vb23);
            }
        } else if (fast_mtp && a.cache_is_ring == 2 && blockDim.x >= 256 && k0 + 31 < ctx_cnt) {
            uint32_t rk[4], rv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int kr = wid + (r << 3);
                int cp = ctx_start + k0 + kr;
                int64_t off = (int64_t)cp * kv_dim + kh * 128 + d4;
                rk[r] = __ldg((const uint32_t*)((const uint8_t*)ctx_k_ptr + off));
                rv[r] = __ldg((const uint32_t*)((const uint8_t*)ctx_v_ptr + off));
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int kr = wid + (r << 3);
                uint32_t uk = rk[r], uv = rv[r];
                uint32_t kb01 = (uint32_t)s_e4m3_lut[uk & 0xFFu] | ((uint32_t)s_e4m3_lut[(uk >> 8) & 0xFFu] << 16);
                uint32_t kb23 = (uint32_t)s_e4m3_lut[(uk >> 16) & 0xFFu] | ((uint32_t)s_e4m3_lut[uk >> 24] << 16);
                uint32_t vb01 = (uint32_t)s_e4m3_lut[uv & 0xFFu] | ((uint32_t)s_e4m3_lut[(uv >> 8) & 0xFFu] << 16);
                uint32_t vb23 = (uint32_t)s_e4m3_lut[(uv >> 16) & 0xFFu] | ((uint32_t)s_e4m3_lut[uv >> 24] << 16);
                s_k[kr][lane] = make_uint2(kb01, kb23);
                s_v[kr][lane] = make_uint2(vb01, vb23);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int kr = wid + (r << 3);
                int ki = k0 + kr;
                if (ki < total_keys) {
                    if (ki < ctx_cnt) {
                        int cp = ctx_start + ki;
                        int cslot = (a.cache_is_ring == 1) ? (cp % a.cache_cap) : cp;
                        int64_t off = (int64_t)cslot * kv_dim + kh * 128 + d4;
                        if (a.cache_is_ring == 2) {
                            if (fast_mtp && blockDim.x >= 256) {
                                uint32_t uk = __ldg((const uint32_t*)((const uint8_t*)ctx_k_ptr + off));
                                uint32_t uv = __ldg((const uint32_t*)((const uint8_t*)ctx_v_ptr + off));
                                uint32_t kb01 = (uint32_t)s_e4m3_lut[uk & 0xFFu] | ((uint32_t)s_e4m3_lut[(uk >> 8) & 0xFFu] << 16);
                                uint32_t kb23 = (uint32_t)s_e4m3_lut[(uk >> 16) & 0xFFu] | ((uint32_t)s_e4m3_lut[uk >> 24] << 16);
                                uint32_t vb01 = (uint32_t)s_e4m3_lut[uv & 0xFFu] | ((uint32_t)s_e4m3_lut[(uv >> 8) & 0xFFu] << 16);
                                uint32_t vb23 = (uint32_t)s_e4m3_lut[(uv >> 16) & 0xFFu] | ((uint32_t)s_e4m3_lut[uv >> 24] << 16);
                                s_k[kr][lane] = make_uint2(kb01, kb23);
                                s_v[kr][lane] = make_uint2(vb01, vb23);
                            } else {
                                s_k[kr][lane] = ink2_mtp_load_fp8x4_to_bf16(ctx_k_ptr, off);
                                s_v[kr][lane] = ink2_mtp_load_fp8x4_to_bf16(ctx_v_ptr, off);
                            }
                        } else {
                            s_k[kr][lane] = __ldg((const uint2*)(ctx_k_ptr + off));
                            s_v[kr][lane] = __ldg((const uint2*)(ctx_v_ptr + off));
                        }
                    } else {
                        int bs_k = ki - ctx_cnt;
                        int64_t off = (int64_t)bs_k * kv_dim + kh * 128 + d4;
                        s_k[kr][lane] = *(const uint2*)(blk_k_ptr + off);
                        s_v[kr][lane] = *(const uint2*)(blk_v_ptr + off);
                    }
                }
            }
        }
        __syncthreads();

        // Issue next tile's DRAM `__ldg`s BEFORE the 1,200-cycle `kr = 0..31` SIMT dot+softmax loop!
        have_pre = pipe_mtp && a.cache_is_ring == 2 && blockDim.x >= 256 && (ti + 1 < t_hi) && (((ti + 1) << 5) + 31 < ctx_cnt);
        if (have_pre) {
            int k0_nxt = (ti + 1) << 5;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int kr = wid + (r << 3);
                int cp = ctx_start + k0_nxt + kr;
                int64_t off = (int64_t)cp * kv_dim + kh * 128 + d4;
                rk_pre[r] = __ldg((const uint32_t*)((const uint8_t*)ctx_k_ptr + off));
                rv_pre[r] = __ldg((const uint32_t*)((const uint8_t*)ctx_v_ptr + off));
            }
        }

        if (wid < cur_bs) {
            int kr_hi = min(32, total_keys - k0);
            if (fast_mtp) {
                for (int kr = 0; kr < kr_hi; ++kr) {
                    uint2 ku = s_k[kr][lane];
                    uint2 vu = s_v[kr][lane];
                    const bf16_t* kb = (const bf16_t*)&ku;
                    const bf16_t* vb = (const bf16_t*)&vu;
                    float k0f = lf_bf(kb[0]), k1f = lf_bf(kb[1]), k2f = lf_bf(kb[2]), k3f = lf_bf(kb[3]);
                    float v0f = lf_bf(vb[0]), v1f = lf_bf(vb[1]), v2f = lf_bf(vb[2]), v3f = lf_bf(vb[3]);
                    float d0 = qv[0][0] * k0f + qv[0][1] * k1f + qv[0][2] * k2f + qv[0][3] * k3f;
                    float d1 = qv[1][0] * k0f + qv[1][1] * k1f + qv[1][2] * k2f + qv[1][3] * k3f;
                    float d2 = qv[2][0] * k0f + qv[2][1] * k1f + qv[2][2] * k2f + qv[2][3] * k3f;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                        d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                    }
                    float scs[3] = {d0 * sm_scale, d1 * sm_scale, d2 * sm_scale};
#pragma unroll
                    for (int gi = 0; gi < 3; ++gi) {
                        float sc = scs[gi];
                        float mn = fmaxf(mw[gi], sc);
                        float alpha = (mw[gi] == -FLT_MAX) ? 0.f : ((pipe_mtp && mw[gi] == mn) ? 1.f : expf(mw[gi] - mn));
                        float beta = expf(sc - mn);
                        lw[gi] = lw[gi] * alpha + beta;
                        mw[gi] = mn;
                        aw[gi][0] = aw[gi][0] * alpha + beta * v0f;
                        aw[gi][1] = aw[gi][1] * alpha + beta * v1f;
                        aw[gi][2] = aw[gi][2] * alpha + beta * v2f;
                        aw[gi][3] = aw[gi][3] * alpha + beta * v3f;
                    }
                }
            } else {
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
    lf_pdl_launch();
}

LF_KERNEL(ink2_mtp_gqa_splitk_reduce, Ink2MtpAttnArgs) {
    int s = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x;
    int num_splits = a.mode & 0xFFFF;
    lf_pdl_wait();
    if (s >= a.bs || qh >= a.n_q || d >= 128 || num_splits <= 1) {
        lf_pdl_launch();
        return;
    }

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
    lf_pdl_launch();
}

LF_KERNEL(ink2_mtp_swiglu, Ink2VisElemArgs) {
    // If `a.y != nullptr`: `x = gate [rows * width], y = up [rows * width]`.
    // If `a.y == nullptr`: `x = packed [rows, 2 * width]` (`[gate, up]` per row).
    lf_pdl_wait();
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
    lf_pdl_launch();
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
    const bool pre_ctx = (a._pad == 1) && (a.batch_pack == 0);
    int in_dim = pre_ctx ? (2 * r) : (2 * r + 2 * h);
    int b = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int out_i = (int)blockIdx.x * 8 + wid;

    // Preload `rnn_rec_w [768, 512]` (`6 x uint4` = 24 regs/thread!) BEFORE `lf_pdl_wait()` when `pre_ctx && r == 256`!
    uint4 g_pre0 = make_uint4(0u, 0u, 0u, 0u), g_pre1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 c_pre0 = make_uint4(0u, 0u, 0u, 0u), c_pre1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 o_pre0 = make_uint4(0u, 0u, 0u, 0u), o_pre1 = make_uint4(0u, 0u, 0u, 0u);
    if (pre_ctx && r == 256 && out_i < 256) {
        const bf16_t* wg = a.rnn_proj_w + (int64_t)out_i * 512;
        const bf16_t* wc = a.rnn_proj_w + (int64_t)(256 + out_i) * 512;
        const bf16_t* wo = a.rnn_proj_w + (int64_t)(512 + out_i) * 512;
        g_pre0 = __ldg((const uint4*)(wg + lane * 8));
        g_pre1 = __ldg((const uint4*)(wg + 256 + lane * 8));
        c_pre0 = __ldg((const uint4*)(wc + lane * 8));
        c_pre1 = __ldg((const uint4*)(wc + 256 + lane * 8));
        o_pre0 = __ldg((const uint4*)(wo + lane * 8));
        o_pre1 = __ldg((const uint4*)(wo + 256 + lane * 8));
    }

    if (r > 0) {
        lf_pdl_wait();
    }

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

    if (out_i >= r) {
        lf_pdl_launch();
        return;
    }

    const bf16_t* wg = a.rnn_proj_w + (int64_t)out_i * in_dim;
    const bf16_t* wc = a.rnn_proj_w + (int64_t)(r + out_i) * in_dim;
    const bf16_t* wo = a.rnn_proj_w + (int64_t)(2 * r + out_i) * in_dim;

    float acc_g = 0.f;
    float acc_c = 0.f;
    float acc_o = 0.f;

    if (pre_ctx && r == 256) {
        uint4 x0 = *(const uint4*)(s_in + lane * 8);
        uint4 x1 = *(const uint4*)(s_in + 256 + lane * 8);
        const bf16_t* xb0 = (const bf16_t*)&x0;
        const bf16_t* xb1 = (const bf16_t*)&x1;
        const bf16_t* gb0 = (const bf16_t*)&g_pre0;
        const bf16_t* gb1 = (const bf16_t*)&g_pre1;
        const bf16_t* cb0 = (const bf16_t*)&c_pre0;
        const bf16_t* cb1 = (const bf16_t*)&c_pre1;
        const bf16_t* ob0 = (const bf16_t*)&o_pre0;
        const bf16_t* ob1 = (const bf16_t*)&o_pre1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v0 = lf_bf(xb0[j]);
            acc_g = fmaf(v0, lf_bf(gb0[j]), acc_g);
            acc_c = fmaf(v0, lf_bf(cb0[j]), acc_c);
            acc_o = fmaf(v0, lf_bf(ob0[j]), acc_o);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v1 = lf_bf(xb1[j]);
            acc_g = fmaf(v1, lf_bf(gb1[j]), acc_g);
            acc_c = fmaf(v1, lf_bf(cb1[j]), acc_c);
            acc_o = fmaf(v1, lf_bf(ob1[j]), acc_o);
        }
    } else {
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
    }

    acc_g = lf_warp_sum(acc_g);
    acc_c = lf_warp_sum(acc_c);
    acc_o = lf_warp_sum(acc_o);

    if (lane == 0) {
        if (pre_ctx) {
            const float* hc = (const float*)a.h_norm;
            const float* fc = (const float*)a.f_rnn;
            acc_g += hc[out_i] + fc[out_i];
            acc_c += hc[r + out_i] + fc[r + out_i];
            acc_o += hc[2 * r + out_i] + fc[2 * r + out_i];
        }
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
    lf_pdl_launch();
}

// Initialize draft block hidden `[B * bs, hidden]` (`slot 0 = rms_norm(embed[anchor_tok[b]])`, `slots 1..bs = mask_embed`)
// and zero `rnn_state [B, rank]` (`grid = [bs, B, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_mtp_init_block, Ink2MtpHeadArgs) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    lf_pdl_wait();
    if (s >= a.bs) {
        lf_pdl_launch();
        return;
    }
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
    lf_pdl_launch();
}

// RMS-norm rows `[b * bs + 1 .. b * bs + bs)` of `hidden_out` into packed `[B * (bs - 1), hidden]` in `rnn_state`
// (`grid = [B * (bs - 1), 1, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_mtp_norm_skip0, Ink2MtpHeadArgs) {
    __shared__ float s_red[32];
    lf_pdl_wait();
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
    lf_pdl_launch();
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
        if (lane == 0) {
            s_val[0] = wv;
        }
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
    __shared__ float s_esum[8];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    lf_pdl_wait();
    float temp = a.temp_ptr ? a.temp_ptr[0] : 0.f;
    bool greedy = (temp <= 1e-5f);
    bool do_write = (a.write_logits != 0) || !greedy;
    bool emit_conf = (a._pad & 1) != 0;
    float cap_ref = a.softcap > 0.f ? a.softcap : 30.f;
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
    float w_exp_sum = 0.f;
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
            if (emit_conf) {
                w_exp_sum = expf(logit - cap_ref);
            }
            w_best_v = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)v))));
            w_best_i = v;
        }
        if (emit_conf) {
            w_exp_sum = lf_warp_sum(w_exp_sum);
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
                if (emit_conf) {
                    w_exp_sum += expf(logit - cap_ref);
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
        if (emit_conf) s_esum[wid] = w_exp_sum;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_idx[lane] : INT32_MAX;
        float es = (emit_conf && lane < 8) ? s_esum[lane] : 0.f;
        if (emit_conf) {
#pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                es += __shfl_xor_sync(0xffffffffu, es, mask);
            }
        }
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
            if (emit_conf) {
                a.part_vals[a.num_parts + blockIdx.x] = es;
            }
        }
    }
    lf_pdl_launch();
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

// Fast 7-CTA pass (`grid = [gamma, 1, 1], block = [256, 1, 1]`) finding `argmax_v(base_logits[s, v] + fold_bias[v])`
// into `a.part_idxs[s]` so `ink2_mtp_fold_stage1_fp8` has an immediate exact Cauchy-Schwarz lower bound!
LF_KERNEL(ink2_mtp_base_max, Ink2MtpFoldSampleArgs) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    int s = (int)blockIdx.x;
    lf_pdl_wait();
    const float* brow = a.base_logits + (int64_t)s * a.vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int v = (int)threadIdx.x; v < a.unpadded_vocab; v += (int)blockDim.x) {
        float val = brow[v] + lf_bf(a.fold_bias[v]);
        if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }
    int32_t winner = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        a.part_idxs[s] = (winner >= 0) ? winner : 0;
    }
    lf_pdl_launch();
}

// Stage 2 final reduction over `part_vals` / `part_idxs` (`grid = [1, B, 1], block = [256, 1, 1]`).
// When `a.fold_bias != nullptr`, writes top-1 softmax confidence `exp(best_v - cap) / sum_v exp(logit_v - cap)`
// as a `float` to `(float*)a.fold_bias`!
LF_KERNEL(ink2_mtp_fold_stage2, Ink2MtpFoldSampleArgs) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    __shared__ float s_red[32];

    int b = blockIdx.y;
    lf_pdl_wait();
    const float* pv = a.part_vals + (int64_t)b * a.num_parts;
    const int32_t* pi = a.part_idxs + (int64_t)b * a.num_parts;

    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    float exp_acc = 0.f;
    bool emit_conf = (a.fold_bias != nullptr);
    const float* pe = pv + a.num_parts;
    for (int i = threadIdx.x; i < a.num_parts; i += blockDim.x) {
        float v = pv[i];
        int32_t idx = pi[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
        if (emit_conf) {
            exp_acc += pe[i];
        }
    }
    float total_exp = emit_conf ? ink2_block_sum(exp_acc, s_red) : 1.f;
    // Also reduce best_v across CTA when emitting confidence
    float max_v = emit_conf ? ink2_block_max(best_v, s_red) : best_v;
    int32_t winner = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    if (threadIdx.x == 0) {
        int out_off = (a._pad > 0) ? (b * a._pad + (a.step_idx + 1)) : 0;
        a.out_tok[out_off] = winner >= 0 ? winner : 0;
        if (emit_conf) {
            float cap_ref = a.softcap > 0.f ? a.softcap : 30.f;
            float num = (max_v > -INFINITY) ? expf(max_v - cap_ref) : 0.f;
            *((float*)a.fold_bias) = fminf(1.f, num / fmaxf(total_exp, 1e-20f));
        }
    }
    lf_pdl_launch();
}

// Parallel 2-stage greedy or Gumbel-Max sampler across `[rows, num_parts]` (`block = [256, 1, 1]`).
// When `a.temp_ptr != nullptr && a.temp_ptr[row] > 1e-5f`, applies Gumbel-Max using `a.rng_ptr[row]`.
LF_KERNEL(ink2_argmax_stage1, Ink2VocabRedArgs) {
    int row = blockIdx.x;
    int part = blockIdx.y;
    lf_pdl_wait();
    if (row >= a.rows || part >= a.num_parts) {
        lf_pdl_launch();
        return;
    }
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
    lf_pdl_launch();
}

LF_KERNEL(ink2_argmax_stage2, Ink2VocabRedArgs) {
    int row = blockIdx.x;
    lf_pdl_wait();
    if (row >= a.rows) {
        lf_pdl_launch();
        return;
    }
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
    lf_pdl_launch();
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
    return lf_e4m3x2_to_f16x2_u32(pair);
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
    lf_pdl_wait();
    if (a.m <= 0 || N <= 0 || K <= 0) {
        lf_pdl_launch();
        return;
    }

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
    lf_pdl_launch();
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
    lf_pdl_wait();
    if (M <= 0 || n0 >= N || K <= 0) {
        lf_pdl_launch();
        return;
    }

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
    lf_pdl_launch();
}

// Coalesced `M == 1` W8A16 GEMV (`grid = [ceil(N / 4), 1, 1], block = [128, 1, 1]`):
// 4 warps/CTA (1 row/warp), 128-bit `uint4` (512B contiguous/warp) `E4M3` weight loads + shared-memory `x`.
LF_KERNEL(ink2_w8a16_gemv_m1, Ink2W8A16GemmArgs) {
    __shared__ __align__(16) float s_x[2048];

    int N = a.n;
    int K = a.k;
    lf_pdl_wait();
    if (a.m <= 0 || N <= 0 || K <= 0) {
        lf_pdl_launch();
        return;
    }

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
        ink2_w8a16_write_elem(a.out, nr, nr, scaled, a.mode & 15, a.softcap, a._pad);
    }
    lf_pdl_launch();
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
    lf_pdl_wait();
    if (M <= 0 || n0 >= N) {
        lf_pdl_launch();
        return;
    }

    const bool is_mxfp8_w = (a.mode & 16) != 0;
    const int out_mode = a.mode & 15;
    const int k32_steps = K >> 5;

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
    int sk = (int)blockIdx.y;
    int num_sk = max(1, (int)gridDim.y);
    const bool inline_sk = (num_sk > 1) && (a.scratch != 0);
    float* sk_part_base = inline_sk ? (float*)a.scratch : (float*)a.out;

    if (fast_k128 && K > 0) {
        int n_steps_tot = K >> 7;
        int s_lo = (sk * n_steps_tot) / num_sk;
        int s_hi = ((sk + 1) * n_steps_tot) / num_sk;
        if (s_lo < s_hi) {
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
                } else if ((M <= 8) ? (wr < 8) : true) {
                    uint4* dx4 = (uint4*)&s_x[st][wr][wc];
                    dx4[0] = make_uint4(0, 0, 0, 0);
                    dx4[1] = make_uint4(0, 0, 0, 0);
                }
#if LF_ARCH >= 800
                asm volatile("cp.async.commit_group;\n");
#endif
            };

            stage_load(0, s_lo * 128);
            for (int step = s_lo; step < s_hi; ++step) {
                int cur = (step - s_lo) & 1;
                if (step + 1 < s_hi) {
                    stage_load(((step - s_lo) + 1) & 1, (step + 1) * 128);
#if LF_ARCH >= 800
                    asm volatile("cp.async.wait_group 1;\n");
#endif
                } else {
#if LF_ARCH >= 800
                    asm volatile("cp.async.wait_group 0;\n");
#endif
                }
                __syncthreads();

                float t0_acc[4] = {0.f, 0.f, 0.f, 0.f};
                float t1_acc[4] = {0.f, 0.f, 0.f, 0.f};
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
                    ink2_mma_f16_m16n8k16(is_mxfp8_w ? t0_acc : acc0, af, b0, b1);
                    if (M > 8) {
                        uint32_t b2 = *(const uint32_t*)&s_x[cur][8 + g][s_col + 2 * t];
                        uint32_t b3 = *(const uint32_t*)&s_x[cur][8 + g][s_col + 8 + 2 * t];
                        ink2_mma_f16_m16n8k16(is_mxfp8_w ? t1_acc : acc1, af, b2, b3);
                    }
                }
                if (is_mxfp8_w) {
                    int ks_blk = step * 4 + wid;
                    float bsc0 = (n0 + g < N) ? lf_e8m0_value(__ldg((const uint8_t*)a.w_scales + (int64_t)(n0 + g) * k32_steps + ks_blk)) : 0.f;
                    float bsc1 = (n0 + 8 + g < N) ? lf_e8m0_value(__ldg((const uint8_t*)a.w_scales + (int64_t)(n0 + 8 + g) * k32_steps + ks_blk)) : 0.f;
                    acc0[0] = fmaf(t0_acc[0], bsc0, acc0[0]);
                    acc0[1] = fmaf(t0_acc[1], bsc0, acc0[1]);
                    acc0[2] = fmaf(t0_acc[2], bsc1, acc0[2]);
                    acc0[3] = fmaf(t0_acc[3], bsc1, acc0[3]);
                    if (M > 8) {
                        acc1[0] = fmaf(t1_acc[0], bsc0, acc1[0]);
                        acc1[1] = fmaf(t1_acc[1], bsc0, acc1[1]);
                        acc1[2] = fmaf(t1_acc[2], bsc1, acc1[2]);
                        acc1[3] = fmaf(t1_acc[3], bsc1, acc1[3]);
                    }
                }
                __syncthreads();
            }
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
                float t0_acc[4] = {0.f, 0.f, 0.f, 0.f};
                float t1_acc[4] = {0.f, 0.f, 0.f, 0.f};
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
                    ink2_mma_f16_m16n8k16(is_mxfp8_w ? t0_acc : acc0, af, b0, b1);
                    if (M > 8) {
                        uint32_t b2 = *(const uint32_t*)&s_x[0][8 + g][s_col + 2 * t];
                        uint32_t b3 = *(const uint32_t*)&s_x[0][8 + g][s_col + 8 + 2 * t];
                        ink2_mma_f16_m16n8k16(is_mxfp8_w ? t1_acc : acc1, af, b2, b3);
                    }
                }
                if (is_mxfp8_w) {
                    int ks_blk = k_sub >> 5;
                    float bsc0 = (n0 + g < N && ks_blk < k32_steps) ? lf_e8m0_value(__ldg((const uint8_t*)a.w_scales + (int64_t)(n0 + g) * k32_steps + ks_blk)) : 0.f;
                    float bsc1 = (n0 + 8 + g < N && ks_blk < k32_steps) ? lf_e8m0_value(__ldg((const uint8_t*)a.w_scales + (int64_t)(n0 + 8 + g) * k32_steps + ks_blk)) : 0.f;
                    acc0[0] = fmaf(t0_acc[0], bsc0, acc0[0]);
                    acc0[1] = fmaf(t0_acc[1], bsc0, acc0[1]);
                    acc0[2] = fmaf(t0_acc[2], bsc1, acc0[2]);
                    acc0[3] = fmaf(t0_acc[3], bsc1, acc0[3]);
                    if (M > 8) {
                        acc1[0] = fmaf(t1_acc[0], bsc0, acc1[0]);
                        acc1[1] = fmaf(t1_acc[1], bsc0, acc1[1]);
                        acc1[2] = fmaf(t1_acc[2], bsc1, acc1[2]);
                        acc1[3] = fmaf(t1_acc[3], bsc1, acc1[3]);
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
            float scaled = is_mxfp8_w ? sum : (sum * __ldg(a.w_scales + n_col));
            if (num_sk > 1) {
                sk_part_base[((int64_t)(sk * M + m_row) * N) + n_col] = scaled;
            } else {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row * N + n_col, n_col, scaled, out_mode, a.softcap, a._pad);
            }
        }
    }

    if (inline_sk) {
        __shared__ int s_is_last;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t* ctrs = (uint32_t*)((uint8_t*)a.scratch + 4 * 16 * 4608 * 4);
            uint32_t prev;
#if LF_ARCH >= 700
            asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(ctrs + blockIdx.x) : "memory");
#else
            prev = atomicAdd(ctrs + blockIdx.x, 1u);
#endif
            if (prev + 1u == (uint32_t)num_sk) {
                atomicExch(ctrs + blockIdx.x, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (s_is_last) {
            __threadfence();
            for (int idx = tid; idx < total_out; idx += 128) {
                int m_row = idx >> 4;
                int n_col = n0 + (idx & 15);
                if (n_col < N) {
                    float tot = 0.f;
                    for (int s = 0; s < num_sk; ++s) {
                        tot += sk_part_base[((int64_t)(s * M + m_row) * N) + n_col];
                    }
                    ink2_w8a16_write_elem(a.out, (int64_t)m_row * N + n_col, n_col, tot, out_mode, a.softcap, a._pad);
                }
            }
        }
    }
    lf_pdl_launch();
}

// Fast Split-K (`num_sk = a.k`) reduction for `ink2_w8a16_gemm_m16` (`grid = [ceil((M * N) / 256), 1, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_w8a16_splitk_reduce, Ink2W8A16GemmArgs) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int total = a.m * a.n;
    lf_pdl_wait();
    if (idx < total) {
        const float* part = (const float*)a.x_bf16;
        int n_col = idx % a.n;
        float sum = 0.f;
        for (int s = 0; s < a.k; ++s) {
            sum += part[(int64_t)s * total + idx];
        }
        ink2_w8a16_write_elem(a.out, idx, n_col, sum, a.mode & 15, a.softcap, a._pad);
    }
    lf_pdl_launch();
}

// Lossless branch-free conversion of 2 packed E4M3 codes into packed `bf16x2` (`HMMA.16816.BF16`).
LF_DEV uint32_t ink2_e4m3x2_to_bf16x2(uint16_t pair) {
    return lf_e4m3x2_to_bf16x2_u32(pair);
}

// Table form of `ink2_e4m3x2_to_bf16x2` (`lut[i] = bf16(e4m3(i))`, built by the caller with
// `ink2_e4m3x2_to_bf16x2(i) & 0xffff`): the software E4M3->BF16 sequence is ~36 integer ops
// (sm_86 has no hw fp8 convert), which left the small-M GEMM ALU-bound (ncu: ALU 65%,
// issue slots 47%). Two lookups replace it; bit-identical by construction.
LF_DEV uint32_t ink2_e4m3x2_bf16x2_lut(uint32_t pair, const uint16_t* lut) {
    return (uint32_t)lut[pair & 0xffu] | ((uint32_t)lut[(pair >> 8) & 0xffu] << 16);
}

// 4x4 in-warp butterfly transpose across `t = lane & 3` turning one coalesced 16B `uint4` row load
// (`32` BF16 cols per `g = lane >> 2`) into 4 `HMMA.16816.BF16` `B` operands (`ks=0 b0,b1`, `ks=1 b0,b1`).
LF_DEV void ink2_transpose_4x4_b32(uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, int t) {
    uint32_t p0 = (t & 1) ? w0 : w1;
    uint32_t p2 = (t & 1) ? w2 : w3;
    p0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    p2 = __shfl_xor_sync(0xffffffffu, p2, 1);
    if (t & 1) { w0 = p0; w2 = p2; } else { w1 = p0; w3 = p2; }

    uint32_t q0 = (t & 2) ? w0 : w2;
    uint32_t q1 = (t & 2) ? w1 : w3;
    q0 = __shfl_xor_sync(0xffffffffu, q0, 2);
    q1 = __shfl_xor_sync(0xffffffffu, q1, 2);
    if (t & 2) { w0 = q0; w1 = q1; } else { w2 = q0; w3 = q1; }
}

// Multi-segment warp-ring `m = 1..16` Tensor-Core GEMM + optional tile-argmax (`mode == 3`):
// - `grid = [total_tiles_16, 1, 1], block = [splits * 32, 1, 1]` (`1 <= splits <= 6`).
// - Up to 3 independent `(W, x, out)` segments in a single kernel launch (e.g. `q_only + wk + wv`).
// - Warp-private 3-stage `16 x 128B` `cp.async` rings with stages `0..1` issued BEFORE `lf_pdl_wait()`,
//   zero `__syncthreads()` in the `K` loop, and zero `splitk_reduce` launch!
template <int MAX_SPLITS, int K_SLOTS = 3>
__device__ __forceinline__ void ink2_rows_gemm_body(const Ink2RowsGemmArgs& a) {
    union SmemU {
        uint4 sw[MAX_SPLITS][K_SLOTS][16][8];
        float acc[MAX_SPLITS][16][17];
    };
    __shared__ __align__(16) SmemU smu;

    const int tile = (int)blockIdx.x;
    const int M = a.m;
    const int K = a.k;
    const int splits = (int)(blockDim.x >> 5);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    int total_tiles = a.seg[a.seg_count - 1].tile_end;
    if (M <= 0 || M > 16 || K <= 0 || wid >= MAX_SPLITS || tile >= total_tiles) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const int seg_idx = (tile < a.seg[0].tile_end) ? 0
                      : ((a.seg_count < 3 || tile < a.seg[1].tile_end) ? 1 : 2);
    const int tile_start = (seg_idx == 0) ? 0 : a.seg[seg_idx - 1].tile_end;
    const Ink2RowsGemmSeg s = a.seg[seg_idx];
    const int N = s.n;
    const int n0 = (tile - tile_start) * 16;
    if (n0 >= N) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const bool is_mxfp8 = (s.flags & 1) != 0;
    const bool is_bf16_w = (s.flags & 2) != 0;
    const uint64_t policy = (s.flags & 4) ? ink2_evict_first_policy() : 0ull;
    const int k32_steps = K >> 5;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    if (!is_bf16_w && (K & 127) == 0 && (((uintptr_t)s.w_codes & 15u) == 0) && (((uintptr_t)s.x_bf16 & 15u) == 0)) {
        const int tot_stages = K >> 7;
        const int my_stages = (tot_stages > wid) ? ((tot_stages - 1 - wid) / splits + 1) : 0;
        const int r_lo = lane >> 3;
        const int c16_lane = lane & 7;

        auto issue_stage = [&](int s_i) {
            int slot = s_i % K_SLOTS;
            int k0 = (wid + s_i * splits) * 128;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                int r = r_lo + 4 * u;
                int sw_c = c16_lane ^ (r & 7);
                void* dst = &smu.sw[wid][slot][r][sw_c];
#if LF_ARCH >= 800
                int r_clamp = (n0 + r < N) ? (n0 + r) : (N - 1);
                const void* gw = s.w_codes + (int64_t)r_clamp * K + k0 + c16_lane * 16;
                if (n0 + r < N) {
                    ink2_cp_async16_evict(dst, gw, policy);
                } else {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;"
                                 :: "r"(lf_smem_u32(dst)), "l"(gw) : "memory");
                }
#else
                *(uint4*)dst = (n0 + r < N)
                    ? __ldg((const uint4*)(s.w_codes + (int64_t)(n0 + r) * K + k0 + c16_lane * 16))
                    : make_uint4(0, 0, 0, 0);
#endif
            }
            lf_cp_async_commit();
        };

        // Preload initial weight stages BEFORE `lf_pdl_wait()` to overlap GDDR7 startup with prior kernel tail!
        constexpr int PRIME_CAP = (K_SLOTS >= 3) ? 2 : 1;
        const int prime = min(PRIME_CAP, my_stages);
        for (int p = 0; p < prime; ++p) issue_stage(p);

        lf_pdl_wait();

        for (int s_i = 0; s_i < my_stages; ++s_i) {
            if constexpr (K_SLOTS >= 3) {
                if (s_i + 2 < my_stages) {
                    issue_stage(s_i + 2);
                    lf_cp_async_wait<2>();
                } else if (s_i + 1 < my_stages) {
                    lf_cp_async_wait<1>();
                } else {
                    lf_cp_async_wait<0>();
                }
            } else {
                if (s_i + 1 < my_stages) {
                    issue_stage(s_i + 1);
                    lf_cp_async_wait<1>();
                } else {
                    lf_cp_async_wait<0>();
                }
            }
            __syncwarp();

            int slot = s_i % K_SLOTS;
            int k0 = (wid + s_i * splits) * 128;
            uint32_t ws4_0 = 0u, ws4_1 = 0u;
            if (is_mxfp8) {
                int ks_blk0 = k0 >> 5;
                const uint8_t* ws_u8 = (const uint8_t*)s.w_scales;
                if ((k32_steps & 3) == 0 && (((uintptr_t)ws_u8 & 3u) == 0)) {
                    if (n0 + g < N) ws4_0 = __ldg((const uint32_t*)(ws_u8 + (int64_t)(n0 + g) * k32_steps + ks_blk0));
                    if (n0 + 8 + g < N) ws4_1 = __ldg((const uint32_t*)(ws_u8 + (int64_t)(n0 + 8 + g) * k32_steps + ks_blk0));
                } else {
                    for (int bi = 0; bi < 4; ++bi) {
                        if (n0 + g < N && ks_blk0 + bi < k32_steps) {
                            ws4_0 |= ((uint32_t)__ldg(ws_u8 + (int64_t)(n0 + g) * k32_steps + ks_blk0 + bi)) << (8 * bi);
                        }
                        if (n0 + 8 + g < N && ks_blk0 + bi < k32_steps) {
                            ws4_1 |= ((uint32_t)__ldg(ws_u8 + (int64_t)(n0 + 8 + g) * k32_steps + ks_blk0 + bi)) << (8 * bi);
                        }
                    }
                }
            }
#pragma unroll
            for (int b32 = 0; b32 < 4; ++b32) {
                int k32 = k0 + b32 * 32;
                uint4 xu0 = (g < M)
                    ? __ldg((const uint4*)(s.x_bf16 + (int64_t)g * K + k32 + t * 8))
                    : make_uint4(0, 0, 0, 0);
                ink2_transpose_4x4_b32(xu0.x, xu0.y, xu0.z, xu0.w, t);
                uint4 xu1 = make_uint4(0, 0, 0, 0);
                if (M > 8) {
                    if (8 + g < M) {
                        xu1 = __ldg((const uint4*)(s.x_bf16 + (int64_t)(8 + g) * K + k32 + t * 8));
                    }
                    ink2_transpose_4x4_b32(xu1.x, xu1.y, xu1.z, xu1.w, t);
                }

                float t0_acc[4] = {0.f, 0.f, 0.f, 0.f};
                float t1_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int sw_c = ((b32 << 1) | ks) ^ g;
                    const uint16_t* row0 = (const uint16_t*)&smu.sw[wid][slot][g][sw_c];
                    const uint16_t* row1 = (const uint16_t*)&smu.sw[wid][slot][8 + g][sw_c];
                    uint32_t af[4] = {
                        ink2_e4m3x2_to_bf16x2(row0[t]),
                        ink2_e4m3x2_to_bf16x2(row1[t]),
                        ink2_e4m3x2_to_bf16x2(row0[4 + t]),
                        ink2_e4m3x2_to_bf16x2(row1[4 + t]),
                    };
                    uint32_t b0 = (ks == 0) ? xu0.x : xu0.z;
                    uint32_t b1 = (ks == 0) ? xu0.y : xu0.w;
                    ink2_mma_bf16_m16n8k16_mtp(is_mxfp8 ? t0_acc : acc0, af, b0, b1);
                    if (M > 8) {
                        uint32_t b2 = (ks == 0) ? xu1.x : xu1.z;
                        uint32_t b3 = (ks == 0) ? xu1.y : xu1.w;
                        ink2_mma_bf16_m16n8k16_mtp(is_mxfp8 ? t1_acc : acc1, af, b2, b3);
                    }
                }
                if (is_mxfp8) {
                    float bsc0 = (n0 + g < N) ? lf_e8m0_value((uint8_t)((ws4_0 >> (8 * b32)) & 0xFFu)) : 0.f;
                    float bsc1 = (n0 + 8 + g < N) ? lf_e8m0_value((uint8_t)((ws4_1 >> (8 * b32)) & 0xFFu)) : 0.f;
                    acc0[0] = fmaf(t0_acc[0], bsc0, acc0[0]);
                    acc0[1] = fmaf(t0_acc[1], bsc0, acc0[1]);
                    acc0[2] = fmaf(t0_acc[2], bsc1, acc0[2]);
                    acc0[3] = fmaf(t0_acc[3], bsc1, acc0[3]);
                    if (M > 8) {
                        acc1[0] = fmaf(t1_acc[0], bsc0, acc1[0]);
                        acc1[1] = fmaf(t1_acc[1], bsc0, acc1[1]);
                        acc1[2] = fmaf(t1_acc[2], bsc1, acc1[2]);
                        acc1[3] = fmaf(t1_acc[3], bsc1, acc1[3]);
                    }
                }
            }
            if (s_i + 1 < my_stages) __syncwarp();
        }
    } else if (is_bf16_w && (K & 63) == 0) {
        // BF16 weights (`--bf16` mode): 64-BF16 (`128B`) stages in the same `2 KiB` ring!
        const bf16_t* w_bf = (const bf16_t*)s.w_codes;
        const int tot_stages = K >> 6;
        const int my_stages = (tot_stages > wid) ? ((tot_stages - 1 - wid) / splits + 1) : 0;
        const int r_lo = lane >> 3;
        const int c8_lane = lane & 7;
        auto issue_bf16 = [&](int s_i) {
            int slot = s_i % K_SLOTS;
            int k0 = (wid + s_i * splits) * 64;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                int r = r_lo + 4 * u;
                int sw_c = c8_lane ^ (r & 7);
                void* dst = &smu.sw[wid][slot][r][sw_c];
#if LF_ARCH >= 800
                int r_clamp = (n0 + r < N) ? (n0 + r) : (N - 1);
                const void* gw = w_bf + (int64_t)r_clamp * K + k0 + c8_lane * 8;
                if (n0 + r < N) {
                    ink2_cp_async16_evict(dst, gw, policy);
                } else {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;"
                                 :: "r"(lf_smem_u32(dst)), "l"(gw) : "memory");
                }
#else
                *(uint4*)dst = (n0 + r < N)
                    ? __ldg((const uint4*)(w_bf + (int64_t)(n0 + r) * K + k0 + c8_lane * 8))
                    : make_uint4(0, 0, 0, 0);
#endif
            }
            lf_cp_async_commit();
        };
        constexpr int PRIME_BF = (K_SLOTS >= 3) ? 2 : 1;
        const int prime = min(PRIME_BF, my_stages);
        for (int p = 0; p < prime; ++p) issue_bf16(p);
        lf_pdl_wait();
        for (int s_i = 0; s_i < my_stages; ++s_i) {
            if constexpr (K_SLOTS >= 3) {
                if (s_i + 2 < my_stages) { issue_bf16(s_i + 2); lf_cp_async_wait<2>(); }
                else if (s_i + 1 < my_stages) { lf_cp_async_wait<1>(); }
                else { lf_cp_async_wait<0>(); }
            } else {
                if (s_i + 1 < my_stages) { issue_bf16(s_i + 1); lf_cp_async_wait<1>(); }
                else { lf_cp_async_wait<0>(); }
            }
            __syncwarp();
            int slot = s_i % K_SLOTS;
            int k0 = (wid + s_i * splits) * 64;
#pragma unroll
            for (int b32 = 0; b32 < 2; ++b32) {
                int k32 = k0 + b32 * 32;
                uint4 xu0 = (g < M) ? __ldg((const uint4*)(s.x_bf16 + (int64_t)g * K + k32 + t * 8)) : make_uint4(0,0,0,0);
                ink2_transpose_4x4_b32(xu0.x, xu0.y, xu0.z, xu0.w, t);
                uint4 xu1 = make_uint4(0,0,0,0);
                if (M > 8) {
                    if (8 + g < M) xu1 = __ldg((const uint4*)(s.x_bf16 + (int64_t)(8 + g) * K + k32 + t * 8));
                    ink2_transpose_4x4_b32(xu1.x, xu1.y, xu1.z, xu1.w, t);
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int sw_c0 = ((b32 << 2) | (ks << 1) | 0) ^ g;
                    int sw_c1 = ((b32 << 2) | (ks << 1) | 1) ^ g;
                    const uint32_t* r0_lo = (const uint32_t*)&smu.sw[wid][slot][g][sw_c0];
                    const uint32_t* r1_lo = (const uint32_t*)&smu.sw[wid][slot][8 + g][sw_c0];
                    const uint32_t* r0_hi = (const uint32_t*)&smu.sw[wid][slot][g][sw_c1];
                    const uint32_t* r1_hi = (const uint32_t*)&smu.sw[wid][slot][8 + g][sw_c1];
                    uint32_t af[4] = { r0_lo[t], r1_lo[t], r0_hi[t], r1_hi[t] };
                    uint32_t b0 = (ks == 0) ? xu0.x : xu0.z;
                    uint32_t b1 = (ks == 0) ? xu0.y : xu0.w;
                    ink2_mma_bf16_m16n8k16_mtp(acc0, af, b0, b1);
                    if (M > 8) {
                        uint32_t b2 = (ks == 0) ? xu1.x : xu1.z;
                        uint32_t b3 = (ks == 0) ? xu1.y : xu1.w;
                        ink2_mma_bf16_m16n8k16_mtp(acc1, af, b2, b3);
                    }
                }
            }
            __syncwarp();
        }
    } else {
        // Generic unaligned fallback (toy checkpoints with arbitrary K)
        lf_pdl_wait();
        for (int k0 = wid * 16; k0 < K; k0 += splits * 16) {
            uint32_t af[4] = {0u, 0u, 0u, 0u};
            for (int half_k = 0; half_k < 2; ++half_k) {
                for (int r_h = 0; r_h < 2; ++r_h) {
                    int row = n0 + r_h * 8 + g;
                    int col = k0 + half_k * 8 + 2 * t;
                    bf16_t b_lo = 0, b_hi = 0;
                    if (row < N && col < K) {
                        b_lo = is_bf16_w ? ((const bf16_t*)s.w_codes)[(int64_t)row * K + col]
                                         : lf_tobf(lf_e4m3_to_f32(s.w_codes[(int64_t)row * K + col]));
                    }
                    if (row < N && col + 1 < K) {
                        b_hi = is_bf16_w ? ((const bf16_t*)s.w_codes)[(int64_t)row * K + col + 1]
                                         : lf_tobf(lf_e4m3_to_f32(s.w_codes[(int64_t)row * K + col + 1]));
                    }
                    uint32_t w;
                    bf16_t* wp = (bf16_t*)&w;
                    wp[0] = b_lo; wp[1] = b_hi;
                    af[half_k * 2 + r_h] = w;
                }
            }
            auto pack_b = [&](int r_m, int col) -> uint32_t {
                uint32_t w = 0;
                bf16_t* bp = (bf16_t*)&w;
                if (r_m < M && col < K) bp[0] = s.x_bf16[(int64_t)r_m * K + col];
                if (r_m < M && col + 1 < K) bp[1] = s.x_bf16[(int64_t)r_m * K + col + 1];
                return w;
            };
            float t0_acc[4] = {0.f, 0.f, 0.f, 0.f};
            float t1_acc[4] = {0.f, 0.f, 0.f, 0.f};
            ink2_mma_bf16_m16n8k16_mtp(is_mxfp8 ? t0_acc : acc0, af, pack_b(g, k0 + 2 * t), pack_b(g, k0 + 8 + 2 * t));
            if (M > 8) {
                ink2_mma_bf16_m16n8k16_mtp(is_mxfp8 ? t1_acc : acc1, af, pack_b(8 + g, k0 + 2 * t), pack_b(8 + g, k0 + 8 + 2 * t));
            }
            if (is_mxfp8) {
                int ks_blk = k0 >> 5;
                const uint8_t* ws_u8 = (const uint8_t*)s.w_scales;
                float bsc0 = (n0 + g < N) ? lf_e8m0_value(ws_u8[(int64_t)(n0 + g) * k32_steps + ks_blk]) : 0.f;
                float bsc1 = (n0 + 8 + g < N) ? lf_e8m0_value(ws_u8[(int64_t)(n0 + 8 + g) * k32_steps + ks_blk]) : 0.f;
                for (int i = 0; i < 2; ++i) {
                    acc0[i] = fmaf(t0_acc[i], bsc0, acc0[i]);
                    acc0[2 + i] = fmaf(t0_acc[2 + i], bsc1, acc0[2 + i]);
                    if (M > 8) {
                        acc1[i] = fmaf(t1_acc[i], bsc0, acc1[i]);
                        acc1[2 + i] = fmaf(t1_acc[2 + i], bsc1, acc1[2 + i]);
                    }
                }
            }
        }
    }

    // Trigger dependent kernel prologue now so it overlaps with our smem reduction + global store!
    lf_pdl_launch();

    if (splits > 1 || a.mode == 3) {
        __syncthreads();
        smu.acc[wid][2 * t][g] = acc0[0];
        smu.acc[wid][2 * t + 1][g] = acc0[1];
        smu.acc[wid][2 * t][8 + g] = acc0[2];
        smu.acc[wid][2 * t + 1][8 + g] = acc0[3];
        if (M > 8) {
            smu.acc[wid][8 + 2 * t][g] = acc1[0];
            smu.acc[wid][8 + 2 * t + 1][g] = acc1[1];
            smu.acc[wid][8 + 2 * t][8 + g] = acc1[2];
            smu.acc[wid][8 + 2 * t + 1][8 + g] = acc1[3];
        }
        __syncthreads();

        if (a.mode == 3) {
            // Fused tile-argmax over the 16 output columns of this tile for each `m_row`!
            const int n_loc = tid & 15;
            const int r_grp = tid >> 4;
            const int grp_cnt = (int)blockDim.x >> 4;
            const int n_col = n0 + n_loc;
            const int valid_lim = (a.unpadded_n > 0) ? min(N, a.unpadded_n) : N;
            const float row_sc = (!is_mxfp8 && !is_bf16_w && n_col < valid_lim)
                ? __ldg(((const float*)s.w_scales) + n_col)
                : 1.f;
            for (int m_row = r_grp; m_row < M; m_row += grp_cnt) {
                float best_v = -INFINITY;
                int32_t best_i = INT32_MAX;
                if (n_col < valid_lim) {
                    float sum = smu.acc[0][m_row][n_loc];
                    for (int w = 1; w < splits; ++w) sum += smu.acc[w][m_row][n_loc];
                    float val = sum * row_sc;
                    best_v = (a.softcap > 0.f) ? a.softcap * tanhf(val / a.softcap) : val;
                    best_i = n_col;
                }
#pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
                    if (ov > best_v || (ov == best_v && oi < best_i)) {
                        best_v = ov;
                        best_i = oi;
                    }
                }
                if (n_loc == 0) {
                    int64_t out_off = (int64_t)m_row * total_tiles + tile;
                    ((float*)s.out)[out_off] = best_v;
                    a.argmax_idxs[out_off] = best_i;
                }
            }
            return;
        }

        const int total_out = M * 16;
        for (int idx = tid; idx < total_out; idx += (int)blockDim.x) {
            int m_row = idx >> 4;
            int n_loc = idx & 15;
            int n_col = n0 + n_loc;
            if (n_col < N) {
                float sum = smu.acc[0][m_row][n_loc];
                for (int w = 1; w < splits; ++w) sum += smu.acc[w][m_row][n_loc];
                if (!is_mxfp8 && !is_bf16_w) {
                    sum *= __ldg(((const float*)s.w_scales) + n_col);
                }
                ink2_w8a16_write_elem(s.out, (int64_t)m_row * N + n_col, n_col, sum, a.mode, a.softcap, a.unpadded_n);
            }
        }
    } else {
        // Single-warp (`splits == 1`) direct register store with ZERO shared-memory epilogue!
        float rs0 = (!is_mxfp8 && !is_bf16_w && n0 + g < N) ? __ldg(((const float*)s.w_scales) + n0 + g) : 1.f;
        float rs1 = (!is_mxfp8 && !is_bf16_w && n0 + 8 + g < N) ? __ldg(((const float*)s.w_scales) + n0 + 8 + g) : 1.f;
#pragma unroll
        for (int col_off = 0; col_off < 2; ++col_off) {
            int mr0 = 2 * t + col_off;
            if (mr0 < M) {
                if (n0 + g < N) {
                    ink2_w8a16_write_elem(s.out, (int64_t)mr0 * N + n0 + g, n0 + g, acc0[col_off] * rs0, a.mode, a.softcap, a.unpadded_n);
                }
                if (n0 + 8 + g < N) {
                    ink2_w8a16_write_elem(s.out, (int64_t)mr0 * N + n0 + 8 + g, n0 + 8 + g, acc0[2 + col_off] * rs1, a.mode, a.softcap, a.unpadded_n);
                }
            }
            if (M > 8) {
                int mr1 = 8 + 2 * t + col_off;
                if (mr1 < M) {
                    if (n0 + g < N) {
                        ink2_w8a16_write_elem(s.out, (int64_t)mr1 * N + n0 + g, n0 + g, acc1[col_off] * rs0, a.mode, a.softcap, a.unpadded_n);
                    }
                    if (n0 + 8 + g < N) {
                        ink2_w8a16_write_elem(s.out, (int64_t)mr1 * N + n0 + 8 + g, n0 + 8 + g, acc1[2 + col_off] * rs1, a.mode, a.softcap, a.unpadded_n);
                    }
                }
            }
        }
    }
}

LF_KERNEL(ink2_rows_gemm_s2, Ink2RowsGemmArgs) { ink2_rows_gemm_body<2, 3>(a); }
LF_KERNEL(ink2_rows_gemm_s3, Ink2RowsGemmArgs) { ink2_rows_gemm_body<3, 3>(a); }
LF_KERNEL(ink2_rows_gemm_s4, Ink2RowsGemmArgs) { ink2_rows_gemm_body<4, 2>(a); }
LF_KERNEL(ink2_rows_gemm_s6, Ink2RowsGemmArgs) { ink2_rows_gemm_body<6, 2>(a); }
LF_KERNEL(ink2_rows_gemm_s8, Ink2RowsGemmArgs) { ink2_rows_gemm_body<8, 2>(a); }
LF_KERNEL(ink2_rows_gemm,    Ink2RowsGemmArgs) { ink2_rows_gemm_body<6, 3>(a); }

// 8-weight-row/tile (`A = x [16, 16]`, `B = W [8, 16]`) warp-ring GEMM for `N <= 16384`:
// Doubles CTA count (`288` CTAs on `W_o`, `652` CTAs on `QKV`), halves `E4M3 -> BF16` conversions,
// and cuts per-warp 3-stage ring smem to `3 KiB/warp` (`9 KiB` at `s3`, `18 KiB` at `s6` -> `K_SLOTS = 3`!).
template <int MAX_SPLITS>
__device__ __forceinline__ void ink2_rows_gemm8_body(const Ink2RowsGemmArgs& a) {
    union SmemU8 {
        uint4 sw[MAX_SPLITS][3][8][8];
        float acc[MAX_SPLITS][16][9];
    };
    __shared__ __align__(16) SmemU8 smu;

    const int tile = (int)blockIdx.x;
    const int M = a.m;
    const int K = a.k;
    const int splits = (int)(blockDim.x >> 5);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    int total_tiles = a.seg[a.seg_count - 1].tile_end;
    if (M <= 0 || M > 16 || K <= 0 || wid >= MAX_SPLITS || tile >= total_tiles) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const int seg_idx = (tile < a.seg[0].tile_end) ? 0
                      : ((a.seg_count < 3 || tile < a.seg[1].tile_end) ? 1 : 2);
    const int tile_start = (seg_idx == 0) ? 0 : a.seg[seg_idx - 1].tile_end;
    const Ink2RowsGemmSeg s = a.seg[seg_idx];
    const int N = s.n;
    const int n0 = (tile - tile_start) * 8;
    if (n0 >= N) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const bool is_mxfp8 = (s.flags & 1) != 0;
    const bool is_bf16_w = (s.flags & 2) != 0;
    const int k32_steps = K >> 5;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    if (!is_bf16_w && (K & 127) == 0 && (((uintptr_t)s.w_codes & 15u) == 0) && (((uintptr_t)s.x_bf16 & 15u) == 0)) {
        const int tot_stages = K >> 7;
        const int my_stages = (tot_stages > wid) ? ((tot_stages - 1 - wid) / splits + 1) : 0;
        const int r_lo = lane >> 3;
        const int c16_lane = lane & 7;

        auto issue_stage = [&](int s_i) {
            int slot = s_i % 3;
            int k0 = (wid + s_i * splits) * 128;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                int r = r_lo + 4 * u;
                int sw_c = c16_lane ^ r;
                void* dst = &smu.sw[wid][slot][r][sw_c];
#if LF_ARCH >= 800
                int r_clamp = (n0 + r < N) ? (n0 + r) : (N - 1);
                const void* gw = s.w_codes + (int64_t)r_clamp * K + k0 + c16_lane * 16;
                if (n0 + r < N) {
                    ink2_cp_async16_evict(dst, gw, 0ull);
                } else {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;"
                                 :: "r"(lf_smem_u32(dst)), "l"(gw) : "memory");
                }
#else
                *(uint4*)dst = (n0 + r < N)
                    ? __ldg((const uint4*)(s.w_codes + (int64_t)(n0 + r) * K + k0 + c16_lane * 16))
                    : make_uint4(0, 0, 0, 0);
#endif
            }
            lf_cp_async_commit();
        };

        const int prime = min(2, my_stages);
        for (int p = 0; p < prime; ++p) issue_stage(p);

        if (a.seg_count > 0) {
            lf_pdl_wait();
        }

        for (int s_i = 0; s_i < my_stages; ++s_i) {
            if (s_i + 2 < my_stages) {
                issue_stage(s_i + 2);
                lf_cp_async_wait<2>();
            } else if (s_i + 1 < my_stages) {
                lf_cp_async_wait<1>();
            } else {
                lf_cp_async_wait<0>();
            }
            __syncwarp();

            int slot = s_i % 3;
            int k0 = (wid + s_i * splits) * 128;
            uint32_t ws4_0 = 0u, ws4_1 = 0u;
            if (is_mxfp8) {
                int ks_blk0 = k0 >> 5;
                const uint8_t* ws_u8 = (const uint8_t*)s.w_scales;
                int wr0 = n0 + 2 * t;
                int wr1 = n0 + 2 * t + 1;
                if ((k32_steps & 3) == 0 && (((uintptr_t)ws_u8 & 3u) == 0)) {
                    if (wr0 < N) ws4_0 = __ldg((const uint32_t*)(ws_u8 + (int64_t)wr0 * k32_steps + ks_blk0));
                    if (wr1 < N) ws4_1 = __ldg((const uint32_t*)(ws_u8 + (int64_t)wr1 * k32_steps + ks_blk0));
                } else {
                    for (int bi = 0; bi < 4; ++bi) {
                        if (wr0 < N && ks_blk0 + bi < k32_steps) ws4_0 |= ((uint32_t)__ldg(ws_u8 + (int64_t)wr0 * k32_steps + ks_blk0 + bi)) << (8 * bi);
                        if (wr1 < N && ks_blk0 + bi < k32_steps) ws4_1 |= ((uint32_t)__ldg(ws_u8 + (int64_t)wr1 * k32_steps + ks_blk0 + bi)) << (8 * bi);
                    }
                }
            }
#pragma unroll
            for (int b32 = 0; b32 < 4; ++b32) {
                int k32 = k0 + b32 * 32;
                uint4 xu0 = (g < M)
                    ? __ldg((const uint4*)(s.x_bf16 + (int64_t)g * K + k32 + t * 8))
                    : make_uint4(0, 0, 0, 0);
                ink2_transpose_4x4_b32(xu0.x, xu0.y, xu0.z, xu0.w, t);
                uint4 xu1 = make_uint4(0, 0, 0, 0);
                if (M > 8) {
                    if (8 + g < M) {
                        xu1 = __ldg((const uint4*)(s.x_bf16 + (int64_t)(8 + g) * K + k32 + t * 8));
                    }
                    ink2_transpose_4x4_b32(xu1.x, xu1.y, xu1.z, xu1.w, t);
                }

                float t_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int sw_c = ((b32 << 1) | ks) ^ g;
                    const uint16_t* wrow = (const uint16_t*)&smu.sw[wid][slot][g][sw_c];
                    uint32_t b0 = ink2_e4m3x2_to_bf16x2(wrow[t]);
                    uint32_t b1 = ink2_e4m3x2_to_bf16x2(wrow[4 + t]);
                    uint32_t af[4] = {
                        (ks == 0) ? xu0.x : xu0.z,
                        (ks == 0) ? xu1.x : xu1.z,
                        (ks == 0) ? xu0.y : xu0.w,
                        (ks == 0) ? xu1.y : xu1.w,
                    };
                    ink2_mma_bf16_m16n8k16_mtp(is_mxfp8 ? t_acc : acc, af, b0, b1);
                }
                if (is_mxfp8) {
                    float bsc0 = (n0 + 2 * t < N) ? lf_e8m0_value((uint8_t)((ws4_0 >> (8 * b32)) & 0xFFu)) : 0.f;
                    float bsc1 = (n0 + 2 * t + 1 < N) ? lf_e8m0_value((uint8_t)((ws4_1 >> (8 * b32)) & 0xFFu)) : 0.f;
                    acc[0] = fmaf(t_acc[0], bsc0, acc[0]);
                    acc[1] = fmaf(t_acc[1], bsc1, acc[1]);
                    acc[2] = fmaf(t_acc[2], bsc0, acc[2]);
                    acc[3] = fmaf(t_acc[3], bsc1, acc[3]);
                }
            }
            if (s_i + 1 < my_stages) __syncwarp();
        }
    } else if (is_bf16_w && (K & 63) == 0) {
        const bf16_t* w_bf = (const bf16_t*)s.w_codes;
        const int tot_stages = K >> 6;
        const int my_stages = (tot_stages > wid) ? ((tot_stages - 1 - wid) / splits + 1) : 0;
        const int r_lo = lane >> 3;
        const int c8_lane = lane & 7;
        auto issue_bf16 = [&](int s_i) {
            int slot = s_i % 3;
            int k0 = (wid + s_i * splits) * 64;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                int r = r_lo + 4 * u;
                int sw_c = c8_lane ^ r;
                void* dst = &smu.sw[wid][slot][r][sw_c];
#if LF_ARCH >= 800
                int r_clamp = (n0 + r < N) ? (n0 + r) : (N - 1);
                const void* gw = w_bf + (int64_t)r_clamp * K + k0 + c8_lane * 8;
                if (n0 + r < N) {
                    ink2_cp_async16_evict(dst, gw, 0ull);
                } else {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;"
                                 :: "r"(lf_smem_u32(dst)), "l"(gw) : "memory");
                }
#else
                *(uint4*)dst = (n0 + r < N)
                    ? __ldg((const uint4*)(w_bf + (int64_t)(n0 + r) * K + k0 + c8_lane * 8))
                    : make_uint4(0, 0, 0, 0);
#endif
            }
            lf_cp_async_commit();
        };
        const int prime = min(2, my_stages);
        for (int p = 0; p < prime; ++p) issue_bf16(p);
        lf_pdl_wait();
        for (int s_i = 0; s_i < my_stages; ++s_i) {
            if (s_i + 2 < my_stages) { issue_bf16(s_i + 2); lf_cp_async_wait<2>(); }
            else if (s_i + 1 < my_stages) { lf_cp_async_wait<1>(); }
            else { lf_cp_async_wait<0>(); }
            __syncwarp();
            int slot = s_i % 3;
            int k0 = (wid + s_i * splits) * 64;
#pragma unroll
            for (int b32 = 0; b32 < 2; ++b32) {
                int k32 = k0 + b32 * 32;
                uint4 xu0 = (g < M) ? __ldg((const uint4*)(s.x_bf16 + (int64_t)g * K + k32 + t * 8)) : make_uint4(0,0,0,0);
                ink2_transpose_4x4_b32(xu0.x, xu0.y, xu0.z, xu0.w, t);
                uint4 xu1 = make_uint4(0,0,0,0);
                if (M > 8) {
                    if (8 + g < M) xu1 = __ldg((const uint4*)(s.x_bf16 + (int64_t)(8 + g) * K + k32 + t * 8));
                    ink2_transpose_4x4_b32(xu1.x, xu1.y, xu1.z, xu1.w, t);
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int sw_c0 = ((b32 << 2) | (ks << 1) | 0) ^ g;
                    int sw_c1 = ((b32 << 2) | (ks << 1) | 1) ^ g;
                    uint32_t b0 = ((const uint32_t*)&smu.sw[wid][slot][g][sw_c0])[t];
                    uint32_t b1 = ((const uint32_t*)&smu.sw[wid][slot][g][sw_c1])[t];
                    uint32_t af[4] = {
                        (ks == 0) ? xu0.x : xu0.z,
                        (ks == 0) ? xu1.x : xu1.z,
                        (ks == 0) ? xu0.y : xu0.w,
                        (ks == 0) ? xu1.y : xu1.w,
                    };
                    ink2_mma_bf16_m16n8k16_mtp(acc, af, b0, b1);
                }
            }
            if (s_i + 1 < my_stages) __syncwarp();
        }
    }

    lf_pdl_launch();

    __syncthreads();
    if (g < M) {
        smu.acc[wid][g][2 * t] = acc[0];
        smu.acc[wid][g][2 * t + 1] = acc[1];
    }
    if (8 + g < M) {
        smu.acc[wid][8 + g][2 * t] = acc[2];
        smu.acc[wid][8 + g][2 * t + 1] = acc[3];
    }
    __syncthreads();

    const int total_out = M * 8;
    for (int idx = tid; idx < total_out; idx += (int)blockDim.x) {
        int m_row = idx >> 3;
        int n_loc = idx & 7;
        int n_col = n0 + n_loc;
        if (n_col < N) {
            float sum = smu.acc[0][m_row][n_loc];
            for (int w = 1; w < splits; ++w) sum += smu.acc[w][m_row][n_loc];
            if (!is_mxfp8 && !is_bf16_w) {
                sum *= __ldg(((const float*)s.w_scales) + n_col);
            }
            ink2_w8a16_write_elem(s.out, (int64_t)m_row * N + n_col, n_col, sum, a.mode, a.softcap, a.unpadded_n);
        }
    }
}

LF_DEV int ink2_rows_slot_idx(int r, int c) {
    return (r << 4) + (c ^ ((r & 1) << 2));
}

LF_DEV int ink2_rows_slot_idx8(int r, int c) {
    return (r << 3) + (c ^ ((r & 1) << 2));
}

LF_DEV uint32_t ink2_e8m0_bf16x2(uint32_t e8) {
    uint32_t h = (e8 & 0xffu) << 7;
    return h | (h << 16);
}

LF_DEV uint32_t ink2_bf16x2_mul_u32(uint32_t a, uint32_t b) {
#if LF_ARCH >= 900
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
#elif LF_ARCH >= 800
    uint32_t d;
    const uint32_t z = 0u;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(z));
    return d;
#else
    const bf16_t* pa = (const bf16_t*)&a;
    const bf16_t* pb = (const bf16_t*)&b;
    uint32_t d;
    bf16_t* pd = (bf16_t*)&d;
    pd[0] = lf_tobf(lf_bf(pa[0]) * lf_bf(pb[0]));
    pd[1] = lf_tobf(lf_bf(pa[1]) * lf_bf(pb[1]));
    return d;
#endif
}

// High-bandwidth zero-shuffle `W @ X^T` (`A = W [16, 16]`, `B = X [8, 16]`) warp-ring GEMM:
// - `256`-byte weight stages (`16` rows x `256`B = `4 KiB`/slot, `3` slots = `12 KiB`/warp dynamic smem).
// - `NT = 1` for `m = 1..8`, `NT = 2` for `m = 9..16`; `splits = 1..4` independent of `m` (bit-exact `m=1` vs `m=8`).
// - Pre-`pdl_wait` weight ring prime + branch-guarded `lf_pdl_wait()` + pre-`cp.async.wait` `x` & `MXFP8` scale loads.
template <int NT>
__device__ __forceinline__ void ink2_rows_gemm_nt_body(const Ink2RowsGemmArgs& a, uint4* ring) {
    const int tile = (int)blockIdx.x;
    const int M = a.m;
    const int K = a.k;
    const int splits = (int)(blockDim.x >> 5);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int total_tiles = a.seg[a.seg_count - 1].tile_end;
    if (M <= 0 || tile >= total_tiles) {
        if (a.seg_count > 0) lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const int seg_idx = (tile < a.seg[0].tile_end) ? 0
                      : ((a.seg_count < 3 || tile < a.seg[1].tile_end) ? 1 : 2);
    const int tile_start = (seg_idx == 0) ? 0 : a.seg[seg_idx - 1].tile_end;
    const Ink2RowsGemmSeg s = a.seg[seg_idx];
    const int N = s.n;
    const int n0 = (tile - tile_start) * 16;
    if (n0 >= N) {
        if (a.seg_count > 0) lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const bool is_mxfp8 = (s.flags & 1) != 0;
    const bool is_bf16_w = (s.flags & 2) != 0;
    const int k_bytes = is_bf16_w ? 2 : 1;
    const int k_per_stage = is_bf16_w ? 128 : 256;
    const int tot_stages = is_bf16_w ? (K >> 7) : (K >> 8);
    const int stages = (tot_stages > wid) ? ((tot_stages - 1 - wid) / splits + 1) : 0;
    const int k32_steps = K >> 5;
    uint4* buf = ring + wid * 3 * 256;

    auto issue = [&](int i) {
        if (i < stages) {
            const int stage = wid + i * splits;
            uint4* slot = buf + (i % 3) * 256;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int idx = q * 32 + lane;
                const int r = idx >> 4;
                const int c = idx & 15;
                const int row = min(n0 + r, N - 1);
                const uint8_t* src =
                    s.w_codes + (size_t)row * (size_t)(K * k_bytes) + (size_t)stage * 256u + (size_t)c * 16u;
#if LF_ARCH >= 800
                ink2_cp_async16_evict(slot + ink2_rows_slot_idx(r, c), src, 0ull);
#else
                slot[ink2_rows_slot_idx(r, c)] = __ldg((const uint4*)src);
#endif
            }
        }
        lf_cp_async_commit();
    };

    issue(0);
    issue(1);
    // Runtime branch prevents `ptxas` from hoisting `griddepcontrol.wait` above weight prefetches.
    if (a.seg_count > 0) {
        lf_pdl_wait();
    }

    const uint4* x_vec[NT];
    bool live[NT];
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int col_row = g + 8 * n;
        x_vec[n] = (const uint4*)(s.x_bf16 + (size_t)col_row * (size_t)K);
        live[n] = col_row < M;
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    }

    if (!is_bf16_w) {
        for (int i = 0; i < stages; ++i) {
            issue(i + 2);
            const int stage = wid + i * splits;
            uint2 sc_a = make_uint2(0u, 0u);
            uint2 sc_b = make_uint2(0u, 0u);
            if (is_mxfp8) {
                const uint8_t* ws = (const uint8_t*)s.w_scales;
                const int ra = min(n0 + g, N - 1);
                const int rb = min(n0 + g + 8, N - 1);
                sc_a = __ldg((const uint2*)(ws + (size_t)ra * (size_t)k32_steps + (size_t)stage * 8u));
                sc_b = __ldg((const uint2*)(ws + (size_t)rb * (size_t)k32_steps + (size_t)stage * 8u));
            }
            uint4 xv[NT][8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int xi = stage * 32 + c * 2 + h;
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        xv[n][2 * j + h] = live[n] ? __ldg(x_vec[n] + xi) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            lf_cp_async_wait<2>();
            __syncwarp();

            const uint4* slot = buf + (i % 3) * 256;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const uint4 av = slot[ink2_rows_slot_idx(g, c)];
                const uint4 bv = slot[ink2_rows_slot_idx(g + 8, c)];
                const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
                const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
                uint32_t scale_a = 0u, scale_b = 0u;
                if (is_mxfp8) {
                    const int sc_idx = c >> 1;
                    const int sc_sh = 8 * (sc_idx & 3);
                    scale_a = ink2_e8m0_bf16x2(((sc_idx < 4 ? sc_a.x : sc_a.y) >> sc_sh) & 0xffu);
                    scale_b = ink2_e8m0_bf16x2(((sc_idx < 4 ? sc_b.x : sc_b.y) >> sc_sh) & 0xffu);
                }
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t a0 = ink2_e4m3x2_to_bf16x2((uint16_t)(aw[q] & 0xffffu));
                    uint32_t a1 = ink2_e4m3x2_to_bf16x2((uint16_t)(bw[q] & 0xffffu));
                    uint32_t a2 = ink2_e4m3x2_to_bf16x2((uint16_t)(aw[q] >> 16));
                    uint32_t a3 = ink2_e4m3x2_to_bf16x2((uint16_t)(bw[q] >> 16));
                    if (is_mxfp8) {
                        a0 = ink2_bf16x2_mul_u32(a0, scale_a);
                        a1 = ink2_bf16x2_mul_u32(a1, scale_b);
                        a2 = ink2_bf16x2_mul_u32(a2, scale_a);
                        a3 = ink2_bf16x2_mul_u32(a3, scale_b);
                    }
                    uint32_t af[4] = {a0, a1, a2, a3};
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const uint4 v = xv[n][2 * j + (q >> 1)];
                        const uint32_t x0 = (q & 1) == 0 ? v.x : v.z;
                        const uint32_t x1 = (q & 1) == 0 ? v.y : v.w;
                        ink2_mma_bf16_m16n8k16_mtp(acc[n], af, x0, x1);
                    }
                }
            }
            __syncwarp();
        }
    } else {
        for (int i = 0; i < stages; ++i) {
            issue(i + 2);
            const int stage = wid + i * splits;
            uint4 xv[NT][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const int xi = stage * 16 + c;
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    xv[n][j] = live[n] ? __ldg(x_vec[n] + xi) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            lf_cp_async_wait<2>();
            __syncwarp();

            const uint4* slot = buf + (i % 3) * 256;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 4 * j + t;
                const uint4 av = slot[ink2_rows_slot_idx(g, c)];
                const uint4 bv = slot[ink2_rows_slot_idx(g + 8, c)];
                uint32_t af0[4] = {av.x, bv.x, av.y, bv.y};
                uint32_t af1[4] = {av.z, bv.z, av.w, bv.w};
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const uint4 v = xv[n][j];
                    ink2_mma_bf16_m16n8k16_mtp(acc[n], af0, v.x, v.y);
                    ink2_mma_bf16_m16n8k16_mtp(acc[n], af1, v.z, v.w);
                }
            }
            __syncwarp();
        }
    }

    lf_cp_async_wait<0>();
    __syncwarp();
    lf_pdl_launch();

    if (splits > 1) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            reinterpret_cast<float4*>(buf)[n * 32 + lane] =
                make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
        }
        __syncthreads();
        if (wid != 0) return;
        for (int w = 1; w < splits; ++w) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const float4 p = reinterpret_cast<const float4*>(ring + w * 768)[n * 32 + lane];
                acc[n][0] += p.x;
                acc[n][1] += p.y;
                acc[n][2] += p.z;
                acc[n][3] += p.w;
            }
        }
    }

    if (a.mode == 3) {
        const int valid_lim = (a.unpadded_n > 0) ? min(N, a.unpadded_n) : N;
        float sc[2] = {1.f, 1.f};
        if (!is_mxfp8 && !is_bf16_w) {
            const float* scales = (const float*)s.w_scales;
            if (n0 + g < valid_lim) sc[0] = __ldg(scales + n0 + g);
            if (n0 + 8 + g < valid_lim) sc[1] = __ldg(scales + n0 + 8 + g);
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int e_col = 0; e_col < 2; ++e_col) {
                const int col = 8 * n + 2 * t + e_col;
                float best_v = -INFINITY;
                int32_t best_i = INT32_MAX;
                if (col < M) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int row = n0 + g + h * 8;
                        if (row < valid_lim) {
                            float val = acc[n][2 * h + e_col] * sc[h];
                            if (a.softcap > 0.f) val = a.softcap * tanhf(val / a.softcap);
                            if (val > best_v || (val == best_v && row < best_i)) {
                                best_v = val;
                                best_i = row;
                            }
                        }
                    }
                }
#pragma unroll
                for (int offset = 4; offset <= 16; offset <<= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
                    if (ov > best_v || (ov == best_v && oi < best_i)) {
                        best_v = ov;
                        best_i = oi;
                    }
                }
                if (g == 0 && col < M) {
                    const int64_t dst = (int64_t)col * total_tiles + tile;
                    ((float*)s.out)[dst] = best_v;
                    a.argmax_idxs[dst] = best_i;
                }
            }
        }
        return;
    }

    float sc0 = (!is_mxfp8 && !is_bf16_w && n0 + g < N) ? __ldg(((const float*)s.w_scales) + n0 + g) : 1.f;
    float sc1 = (!is_mxfp8 && !is_bf16_w && n0 + 8 + g < N) ? __ldg(((const float*)s.w_scales) + n0 + 8 + g) : 1.f;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = 8 * n + 2 * t + (e & 1);
            const int row = n0 + g + (e >> 1) * 8;
            if (col < M && row < N) {
                const float sum = acc[n][e] * ((e < 2) ? sc0 : sc1);
                ink2_w8a16_write_elem(s.out, (int64_t)col * N + row, row, sum, a.mode, a.softcap, a.unpadded_n);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
ink2_rows_gemm_nt1(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 ring[];
    ink2_rows_gemm_nt_body<1>(a, ring);
}

extern "C" __global__ void __launch_bounds__(256)
ink2_rows_gemm_nt2(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 ring[];
    ink2_rows_gemm_nt_body<2>(a, ring);
}

extern "C" __global__ void __launch_bounds__(256)
ink2_rows_gemm_nt3(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 ring[];
    ink2_rows_gemm_nt_body<3>(a, ring);
}

extern "C" __global__ void __launch_bounds__(256)
ink2_rows_gemm_nt4(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 ring[];
    ink2_rows_gemm_nt_body<4>(a, ring);
}

// High-occupancy `128`-byte-stage (`6 KiB`/warp dynamic smem) zero-shuffle `W @ X^T`
// for `N <= 16384` (`QKV` `splits=6`, `W_o` `splits=6`, `MTP` `splits=6..8`).
template <int NT>
__device__ __forceinline__ void ink2_rows_gemm_nt128_body(const Ink2RowsGemmArgs& a, uint4* ring) {
    const int tile = (int)blockIdx.x;
    const int M = a.m;
    const int K = a.k;
    const int splits = (int)(blockDim.x >> 5);
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int total_tiles = a.seg[a.seg_count - 1].tile_end;
    if (M <= 0 || tile >= total_tiles) {
        if (a.seg_count > 0) lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const int seg_idx = (tile < a.seg[0].tile_end) ? 0
                      : ((a.seg_count < 3 || tile < a.seg[1].tile_end) ? 1 : 2);
    const int tile_start = (seg_idx == 0) ? 0 : a.seg[seg_idx - 1].tile_end;
    const Ink2RowsGemmSeg s = a.seg[seg_idx];
    const int N = s.n;
    const int n0 = (tile - tile_start) * 16;
    if (n0 >= N) {
        if (a.seg_count > 0) lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const bool is_mxfp8 = (s.flags & 1) != 0;
    const int tot_stages = K >> 7;
    const int stages = (tot_stages > wid) ? ((tot_stages - 1 - wid) / splits + 1) : 0;
    const int k32_steps = K >> 5;
    uint4* buf = ring + wid * 3 * 128;

    auto issue = [&](int i) {
        if (i < stages) {
            const int stage = wid + i * splits;
            uint4* slot = buf + (i % 3) * 128;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int idx = q * 32 + lane;
                const int r = idx >> 3;
                const int c = idx & 7;
                const int row = min(n0 + r, N - 1);
                const uint8_t* src =
                    s.w_codes + (size_t)row * (size_t)K + (size_t)stage * 128u + (size_t)c * 16u;
#if LF_ARCH >= 800
                ink2_cp_async16_evict(slot + ink2_rows_slot_idx8(r, c), src, 0ull);
#else
                slot[ink2_rows_slot_idx8(r, c)] = __ldg((const uint4*)src);
#endif
            }
        }
        lf_cp_async_commit();
    };

    issue(0);
    issue(1);
    // Build the E4M3->BF16 table while the first stages are already in flight (512 B of shared).
    __shared__ uint16_t s_e4m3_lut[256];
    for (int li = tid; li < 256; li += (int)blockDim.x) {
        s_e4m3_lut[li] = (uint16_t)(ink2_e4m3x2_to_bf16x2((uint16_t)li) & 0xffffu);
    }
    __syncthreads();
    if (a.seg_count > 0) {
        lf_pdl_wait();
    }

    const uint4* x_vec[NT];
    bool live[NT];
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int col_row = g + 8 * n;
        x_vec[n] = (const uint4*)(s.x_bf16 + (size_t)col_row * (size_t)K);
        live[n] = col_row < M;
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    }

    for (int i = 0; i < stages; ++i) {
        issue(i + 2);
        const int stage = wid + i * splits;
        uint32_t ws4_a = 0u, ws4_b = 0u;
        if (is_mxfp8) {
            const uint8_t* ws = (const uint8_t*)s.w_scales;
            const int ra = min(n0 + g, N - 1);
            const int rb = min(n0 + g + 8, N - 1);
            ws4_a = __ldg((const uint32_t*)(ws + (size_t)ra * (size_t)k32_steps + (size_t)stage * 4u));
            ws4_b = __ldg((const uint32_t*)(ws + (size_t)rb * (size_t)k32_steps + (size_t)stage * 4u));
        }
        uint4 xv_j[NT][2];
        {
            const int c0 = t;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int xi = stage * 16 + c0 * 2 + h;
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    xv_j[n][h] = live[n] ? __ldg(x_vec[n] + xi) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        lf_cp_async_wait<2>();
        __syncwarp();

        const uint4* slot = buf + (i % 3) * 128;
#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int j = 0; j < 2; ++j) {
            const int c = 4 * j + t;
            if (j == 1) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int xi = stage * 16 + c * 2 + h;
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        xv_j[n][h] = live[n] ? __ldg(x_vec[n] + xi) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            const uint4 av = slot[ink2_rows_slot_idx8(g, c)];
            const uint4 bv = slot[ink2_rows_slot_idx8(g + 8, c)];
            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            uint32_t scale_a = 0u, scale_b = 0u;
            if (is_mxfp8) {
                const int sc_sh = 8 * (c >> 1);
                scale_a = ink2_e8m0_bf16x2((ws4_a >> sc_sh) & 0xffu);
                scale_b = ink2_e8m0_bf16x2((ws4_b >> sc_sh) & 0xffu);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t a0 = ink2_e4m3x2_bf16x2_lut(aw[q] & 0xffffu, s_e4m3_lut);
                uint32_t a1 = ink2_e4m3x2_bf16x2_lut(bw[q] & 0xffffu, s_e4m3_lut);
                uint32_t a2 = ink2_e4m3x2_bf16x2_lut(aw[q] >> 16, s_e4m3_lut);
                uint32_t a3 = ink2_e4m3x2_bf16x2_lut(bw[q] >> 16, s_e4m3_lut);
                if (is_mxfp8) {
                    a0 = ink2_bf16x2_mul_u32(a0, scale_a);
                    a1 = ink2_bf16x2_mul_u32(a1, scale_b);
                    a2 = ink2_bf16x2_mul_u32(a2, scale_a);
                    a3 = ink2_bf16x2_mul_u32(a3, scale_b);
                }
                uint32_t af[4] = {a0, a1, a2, a3};
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const uint4 v = xv_j[n][q >> 1];
                    const uint32_t x0 = (q & 1) == 0 ? v.x : v.z;
                    const uint32_t x1 = (q & 1) == 0 ? v.y : v.w;
                    ink2_mma_bf16_m16n8k16_mtp(acc[n], af, x0, x1);
                }
            }
        }
        __syncwarp();
    }

    lf_cp_async_wait<0>();
    __syncwarp();
    lf_pdl_launch();

    if (splits > 1) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            reinterpret_cast<float4*>(buf)[n * 32 + lane] =
                make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
        }
        __syncthreads();
        if (wid != 0) return;
        for (int w = 1; w < splits; ++w) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const float4 p = reinterpret_cast<const float4*>(ring + w * 384)[n * 32 + lane];
                acc[n][0] += p.x;
                acc[n][1] += p.y;
                acc[n][2] += p.z;
                acc[n][3] += p.w;
            }
        }
    }

    float sc0 = (!is_mxfp8 && n0 + g < N) ? __ldg(((const float*)s.w_scales) + n0 + g) : 1.f;
    float sc1 = (!is_mxfp8 && n0 + 8 + g < N) ? __ldg(((const float*)s.w_scales) + n0 + 8 + g) : 1.f;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = 8 * n + 2 * t + (e & 1);
            const int row = n0 + g + (e >> 1) * 8;
            if (col < M && row < N) {
                const float sum = acc[n][e] * ((e < 2) ? sc0 : sc1);
                ink2_w8a16_write_elem(s.out, (int64_t)col * N + row, row, sum, a.mode, a.softcap, a.unpadded_n);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
ink2_rows_gemm_nt128_1(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 ring[];
    ink2_rows_gemm_nt128_body<1>(a, ring);
}

extern "C" __global__ void __launch_bounds__(256, 2)
ink2_rows_gemm_nt128_2(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 ring[];
    ink2_rows_gemm_nt128_body<2>(a, ring);
}

extern "C" __global__ void __launch_bounds__(256)
ink2_rows_gemm_nt128_3(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 ring[];
    ink2_rows_gemm_nt128_body<3>(a, ring);
}

extern "C" __global__ void __launch_bounds__(256)
ink2_rows_gemm_nt128_4(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 ring[];
    ink2_rows_gemm_nt128_body<4>(a, ring);
}

// Zero-weight-smem direct warp-row FP8 / MXFP8 GEMV for `m = 1..2` (`grid = [total_tiles * 4, 1, 1], block = [128, 1, 1]`).
// Stages only `X [1..2, K]` in shared memory (`4.5..12 KiB`), preloads the first 1,024 K-columns of `W` BEFORE `lf_pdl_wait()`,
// and streams the rest directly from L2/GDDR7 with zero `cp.async` weight smem round-trips and zero split-K barriers!
template <int MCap>
__device__ __forceinline__ void ink2_rows_gemv_body(const Ink2RowsGemmArgs& a, uint4* smem_x) {
    const int cta = (int)blockIdx.x;
    const int tile = cta >> 2;
    const int sub = cta & 3;
    const int M = a.m;
    const int K = a.k;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int total_tiles = a.seg[a.seg_count - 1].tile_end;
    if (M <= 0 || tile >= total_tiles) {
        if (a.seg_count > 0) lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const int seg_idx = (tile < a.seg[0].tile_end) ? 0
                      : ((a.seg_count < 3 || tile < a.seg[1].tile_end) ? 1 : 2);
    const int tile_start = (seg_idx == 0) ? 0 : a.seg[seg_idx - 1].tile_end;
    const Ink2RowsGemmSeg s = a.seg[seg_idx];
    const int N = s.n;
    const int cta_row0 = (tile - tile_start) * 16 + (sub << 2);
    const int row = cta_row0 + wid;
    const bool valid_row = row < N;
    const bool is_mxfp8 = (s.flags & 1) != 0;
    const int steps = K >> 8;

    uint2 w_pre[4];
    uint8_t ms_pre[4] = {0u, 0u, 0u, 0u};
    float row_sc = 1.f;
    const uint2* w_row2 = valid_row ? (const uint2*)(s.w_codes + (size_t)row * (size_t)K) : nullptr;
    const uint8_t* ws_mx = (valid_row && is_mxfp8)
        ? (((const uint8_t*)s.w_scales) + (size_t)row * (size_t)(K >> 5))
        : nullptr;

    if (valid_row) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p < steps) {
                w_pre[p] = __ldg(w_row2 + p * 32 + lane);
                if (is_mxfp8) {
                    ms_pre[p] = __ldg(ws_mx + p * 8 + (lane >> 2));
                }
            } else {
                w_pre[p] = make_uint2(0u, 0u);
            }
        }
        if (!is_mxfp8 && lane == 0) {
            row_sc = __ldg(((const float*)s.w_scales) + row);
        }
    }

    if (a.seg_count > 0) {
        lf_pdl_wait();
    }
    if (cta_row0 >= N) {
        lf_pdl_launch();
        return;
    }

    const int k8 = K >> 3;
    uint4* s_x0 = smem_x;
    uint4* s_x1 = smem_x + k8;
    const uint4* gx0 = (const uint4*)s.x_bf16;
    for (int i = tid; i < k8; i += 128) {
        s_x0[i] = __ldg(gx0 + i);
    }
    if constexpr (MCap == 2) {
        if (M > 1) {
            const uint4* gx1 = (const uint4*)(s.x_bf16 + K);
            for (int i = tid; i < k8; i += 128) {
                s_x1[i] = __ldg(gx1 + i);
            }
        }
    }
    __syncthreads();

    float acc0 = 0.f;
    float acc1 = 0.f;
    if (valid_row) {
        for (int st = 0; st < steps; ++st) {
            uint2 wu = (st == 0) ? w_pre[0]
                     : (st == 1) ? w_pre[1]
                     : (st == 2) ? w_pre[2]
                     : (st == 3) ? w_pre[3]
                                 : __ldg(w_row2 + st * 32 + lane);
            uint32_t d01 = ink2_e4m3x2_to_bf16x2((uint16_t)(wu.x & 0xffffu));
            uint32_t d23 = ink2_e4m3x2_to_bf16x2((uint16_t)(wu.x >> 16));
            uint32_t d45 = ink2_e4m3x2_to_bf16x2((uint16_t)(wu.y & 0xffffu));
            uint32_t d67 = ink2_e4m3x2_to_bf16x2((uint16_t)(wu.y >> 16));
            uint4 wb_u = make_uint4(d01, d23, d45, d67);
            const bf16_t* wbp = (const bf16_t*)&wb_u;

            uint4 x0u = s_x0[st * 32 + lane];
            const bf16_t* x0p = (const bf16_t*)&x0u;
            float p0 = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                p0 = fmaf(lf_bf(x0p[j]), lf_bf(wbp[j]), p0);
            }
            float bsc = 1.f;
            if (is_mxfp8) {
                uint8_t sb = (st == 0) ? ms_pre[0]
                           : (st == 1) ? ms_pre[1]
                           : (st == 2) ? ms_pre[2]
                           : (st == 3) ? ms_pre[3]
                                       : __ldg(ws_mx + st * 8 + (lane >> 2));
                bsc = lf_e8m0_value(sb);
            }
            acc0 = fmaf(p0, bsc, acc0);

            if constexpr (MCap == 2) {
                if (M > 1) {
                    uint4 x1u = s_x1[st * 32 + lane];
                    const bf16_t* x1p = (const bf16_t*)&x1u;
                    float p1 = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        p1 = fmaf(lf_bf(x1p[j]), lf_bf(wbp[j]), p1);
                    }
                    acc1 = fmaf(p1, bsc, acc1);
                }
            }
        }
    }
    lf_pdl_launch();

    if (valid_row) {
        acc0 = lf_warp_sum(acc0);
        if constexpr (MCap == 2) {
            if (M > 1) {
                acc1 = lf_warp_sum(acc1);
            }
        }
        if (lane == 0) {
            float sum0 = is_mxfp8 ? acc0 : (acc0 * row_sc);
            ink2_w8a16_write_elem(s.out, row, row, sum0, a.mode, a.softcap, a.unpadded_n);
            if constexpr (MCap == 2) {
                if (M > 1) {
                    float sum1 = is_mxfp8 ? acc1 : (acc1 * row_sc);
                    ink2_w8a16_write_elem(s.out, (int64_t)N + row, row, sum1, a.mode, a.softcap, a.unpadded_n);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6)
ink2_rows_gemv_m1(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 smem_x[];
    ink2_rows_gemv_body<1>(a, smem_x);
}

extern "C" __global__ void __launch_bounds__(128, 6)
ink2_rows_gemv_m2(const __grid_constant__ Ink2RowsGemmArgs a) {
    extern __shared__ uint4 smem_x[];
    ink2_rows_gemv_body<2>(a, smem_x);
}

LF_KERNEL(ink2_rows_gemm8_s3, Ink2RowsGemmArgs) { ink2_rows_gemm8_body<3>(a); }
LF_KERNEL(ink2_rows_gemm8_s4, Ink2RowsGemmArgs) { ink2_rows_gemm8_body<4>(a); }
LF_KERNEL(ink2_rows_gemm8_s6, Ink2RowsGemmArgs) { ink2_rows_gemm8_body<6>(a); }

// Stage-2 reduction for `ink2_rows_gemm` `mode == 3` tile-argmax (`grid = [rows, 1, 1], block = [256, 1, 1]`).
// Reads `a.part_vals [rows, num_parts]` + `a.part_idxs [rows, num_parts]` and writes `a.out_tok [rows]`.
LF_KERNEL(ink2_vocab_argmax_stage2, Ink2VocabRedArgs) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    const int row = (int)blockIdx.x;
    lf_pdl_wait();
    if (row >= a.rows) {
        lf_pdl_launch();
        return;
    }

    const float* pv = a.part_vals + (int64_t)row * a.num_parts;
    const int32_t* pi = a.part_idxs + (int64_t)row * a.num_parts;
    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;

    int tid = (int)threadIdx.x;
    int vec4_end = a.num_parts & ~3;
    for (int i = tid * 4; i < vec4_end; i += 256 * 4) {
        float4 fv = ((const float4*)(pv + i))[0];
        int4 iv = ((const int4*)(pi + i))[0];
        if (fv.x > best_v || (fv.x == best_v && iv.x < best_i)) { best_v = fv.x; best_i = iv.x; }
        if (fv.y > best_v || (fv.y == best_v && iv.y < best_i)) { best_v = fv.y; best_i = iv.y; }
        if (fv.z > best_v || (fv.z == best_v && iv.z < best_i)) { best_v = fv.z; best_i = iv.z; }
        if (fv.w > best_v || (fv.w == best_v && iv.w < best_i)) { best_v = fv.w; best_i = iv.w; }
    }
    for (int i = vec4_end + tid; i < a.num_parts; i += 256) {
        float v = pv[i];
        int32_t idx = pi[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }

    int32_t winner = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    int32_t chosen = (winner >= 0) ? winner : 0;

    // Optional near-lossless speculative acceptance margin (`--spec-margin <delta>`, default `0.0` = disabled):
    // When `a.anchor_tok != nullptr` and `margin > 0.f`, checks whether `drafts[row + 1]` is within `margin`
    // logits of `max_logit` (`s_val[0]`) using a 1-row FP8 dot product across the 256 threads in ~0.15 us!
    if (a.anchor_tok != nullptr && a.draft_logits != nullptr && a.logits != nullptr && row + 1 < a.rows) {
        const uint64_t packed = (uint64_t)a.rng_ptr;
        const float margin = __uint_as_float((uint32_t)(packed >> 32));
        const float softcap = __uint_as_float((uint32_t)(packed & 0xFFFFFFFFu));
        if (margin > 0.f) {
            __syncthreads();
            const float max_logit = s_val[0];
            const int32_t d_tok = a.anchor_tok[row + 1];
            const int32_t d_tok_safe = (d_tok >= 0 && d_tok < a.unpadded_vocab) ? d_tok : 0;
            const int K = a.vocab_size; // repurposed to pass `hidden` (`2304`)
            const bf16_t* x_row = ((const bf16_t*)a.logits) + (int64_t)row * K;
            const uint8_t* w_row = ((const uint8_t*)a.draft_logits) + (int64_t)d_tok_safe * K;
            float part = 0.f;
            for (int c = tid; c < K; c += 256) {
                part = fmaf(lf_bf(x_row[c]), lf_e4m3_to_f32(__ldg(w_row + c)), part);
            }
            float raw = ink2_block_sum(part, s_val) * __ldg(a.temp_ptr + d_tok_safe);
            float d_logit = (softcap > 0.f) ? (softcap * tanhf(raw / softcap)) : raw;
            if (tid == 0 && d_tok >= 0 && d_tok < a.unpadded_vocab && d_tok != chosen && d_logit >= max_logit - margin) {
                chosen = d_tok;
            }
        }
    }

    if (tid == 0) {
        a.out_tok[row] = chosen;
    }
    lf_pdl_launch();
}

// Prefill (`M >= 64, K % 64 == 0`) SM120 FP8 / MXFP8 Tensor-Core GEMM (`grid = [ceil(N / 128), ceil(M / 128), 1], block = [256, 1, 1]`):
// 8 warps (`4 × 2`), double-buffered `cp.async.cg` into bank-conflict-free `[128][80]` `E4M3` tiles + `QMMA.SF.16832`.
// When `(a.mode & 16) != 0`, `a.w_scales` is `const uint8_t* [N, K / 32]` (`UE8M0` per-32 block scales); else `const float* [N]` row scales.
LF_KERNEL(ink2_fp8_tc_gemm_128x128, Ink2Fp8TcGemmArgs) {
    __shared__ __align__(16) uint8_t s_w[2][128][80];
    __shared__ __align__(16) uint8_t s_x[2][128][80];
    __shared__ __align__(16) uint8_t s_xs[2][128][4];
    __shared__ __align__(16) uint8_t s_ws[2][128][4];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    int n_cta = (int)blockIdx.x * 128;
    int m_cta = (int)blockIdx.y * 128;
    if (n_cta >= N || m_cta >= M || K <= 0 || (K & 63) != 0) return;

    const bool is_mxfp8_w = (a.mode & 16) != 0;
    const int out_mode = a.mode & 15;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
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
        } else if (is_mxfp8_w) {
            int r = tid - 128;
            if (n_cta + r < N) {
                const uint8_t* wsb = (const uint8_t*)a.w_scales + (int64_t)(n_cta + r) * k32_steps + ks0;
                uint16_t ws2 = __ldg((const uint16_t*)wsb);
                s_ws[st][r][0] = (uint8_t)(ws2 & 0xFFu);
                s_ws[st][r][1] = (uint8_t)(ws2 >> 8);
            } else {
                s_ws[st][r][0] = 0u;
                s_ws[st][r][1] = 0u;
            }
        }
#if LF_ARCH >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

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
#if LF_ARCH >= 800 && LF_ARCH < 1200
            uint32_t ha[2][4];
            float sa0[2], sa1[2];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr = wn * 32 + ni * 16;
                ha[ni][0] = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_w[cur][nr + g][k_off + 2 * t0]);
                ha[ni][1] = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_w[cur][nr + 8 + g][k_off + 2 * t0]);
                ha[ni][2] = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_w[cur][nr + g][k_off + 8 + 2 * t0]);
                ha[ni][3] = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_w[cur][nr + 8 + g][k_off + 8 + 2 * t0]);
                sa0[ni] = is_mxfp8_w ? lf_e8m0_value(s_ws[cur][nr + g][ks]) : 1.f;
                sa1[ni] = is_mxfp8_w ? lf_e8m0_value(s_ws[cur][nr + 8 + g][ks]) : 1.f;
            }
            uint32_t ha_hi[2][4];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr = wn * 32 + ni * 16;
                ha_hi[ni][0] = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_w[cur][nr + g][k_off + 16 + 2 * t0]);
                ha_hi[ni][1] = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_w[cur][nr + 8 + g][k_off + 16 + 2 * t0]);
                ha_hi[ni][2] = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_w[cur][nr + g][k_off + 24 + 2 * t0]);
                ha_hi[ni][3] = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_w[cur][nr + 8 + g][k_off + 24 + 2 * t0]);
            }
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr = wm * 64 + mi * 8;
                uint32_t hb0 = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_x[cur][mr + g][k_off + 2 * t0]);
                uint32_t hb1 = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_x[cur][mr + g][k_off + 8 + 2 * t0]);
                uint32_t hb2 = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_x[cur][mr + g][k_off + 16 + 2 * t0]);
                uint32_t hb3 = lf_e4m3x2_to_f16x2_u32(*(const uint16_t*)&s_x[cur][mr + g][k_off + 24 + 2 * t0]);
                uint8_t sfb_u0 = s_xs[cur][mr + 2 * t0][ks];
                uint8_t sfb_u1 = s_xs[cur][mr + 2 * t0 + 1][ks];
                float sb0 = (sfb_u0 == 0u) ? 0.f : lf_e8m0_value(sfb_u0);
                float sb1 = (sfb_u1 == 0u) ? 0.f : lf_e8m0_value(sfb_u1);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    float raw[4] = {0.f, 0.f, 0.f, 0.f};
                    ink2_mma_f16_m16n8k16(raw, ha[ni], hb0, hb1);
                    ink2_mma_f16_m16n8k16(raw, ha_hi[ni], hb2, hb3);
                    acc[ni][mi][0] += (raw[0] * sa0[ni]) * sb0;
                    acc[ni][mi][1] += (raw[1] * sa0[ni]) * sb1;
                    acc[ni][mi][2] += (raw[2] * sa1[ni]) * sb0;
                    acc[ni][mi][3] += (raw[3] * sa1[ni]) * sb1;
                }
            }
#else
            uint32_t ra[2][4];
            uint32_t sfa[2];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr = wn * 32 + ni * 16;
                ra[ni][0] = *(const uint32_t*)&s_w[cur][nr + g][k_off + 4 * t0];
                ra[ni][1] = *(const uint32_t*)&s_w[cur][nr + 8 + g][k_off + 4 * t0];
                ra[ni][2] = *(const uint32_t*)&s_w[cur][nr + g][k_off + 16 + 4 * t0];
                ra[ni][3] = *(const uint32_t*)&s_w[cur][nr + 8 + g][k_off + 16 + 4 * t0];
                sfa[ni] = is_mxfp8_w ? (uint32_t)s_ws[cur][nr + m_sf][ks] : 0x7Fu;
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
                    ink2_mma_mxfp8_m16n8k32(acc[ni][mi], ra[ni], rb, sfa[ni], sfb);
                }
            }
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n0 = n_cta + wn * 32 + ni * 16 + g;
        int n1 = n0 + 8;
        float ws0 = is_mxfp8_w ? 1.f : ((n0 < N) ? __ldg(a.w_scales + n0) : 0.f);
        float ws1 = is_mxfp8_w ? 1.f : ((n1 < N) ? __ldg(a.w_scales + n1) : 0.f);
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0;
            int m1 = m0 + 1;
            if (m0 < M) {
                if (n0 < N) {
                    ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n0, n0, acc[ni][mi][0] * ws0, out_mode, a.softcap, a.unpadded_n);
                }
                if (n1 < N) {
                    ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n1, n1, acc[ni][mi][2] * ws1, out_mode, a.softcap, a.unpadded_n);
                }
            }
            if (m1 < M) {
                if (n0 < N) {
                    ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n0, n0, acc[ni][mi][1] * ws0, out_mode, a.softcap, a.unpadded_n);
                }
                if (n1 < N) {
                    ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n1, n1, acc[ni][mi][3] * ws1, out_mode, a.softcap, a.unpadded_n);
                }
            }
        }
    }
}

// 64x64 Blackwell MXFP8/FP8 Tensor-Core GEMM (`block = [128, 1, 1]`, 4 warps, 20 KiB smem -> 4 CTAs/SM!).
// Delivers 4X more CTAs than 128x128 on M = 32..512 (batched spec decode & medium prefill),
// plus deterministic Split-K via `gridDim.z > 1` (writes `sk` plane at `out + sk * M * N` for F32 `out_mode == 1`).
LF_KERNEL(ink2_fp8_tc_gemm_64x64, Ink2Fp8TcGemmArgs) {
    __shared__ __align__(16) uint8_t s_w[2][64][80];
    __shared__ __align__(16) uint8_t s_x[2][64][80];
    __shared__ __align__(16) uint8_t s_xs[2][64][4];
    __shared__ __align__(16) uint8_t s_ws[2][64][4];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    int n_cta = (int)blockIdx.x * 64;
    int m_cta = (int)blockIdx.y * 64;
    int sk = (int)blockIdx.z;
    int n_sk = (int)gridDim.z;
    if (n_cta >= N || m_cta >= M || K <= 0 || (K & 63) != 0) return;

    const bool is_mxfp8_w = (a.mode & 16) != 0;
    const int out_mode = a.mode & 15;
    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;         // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 1;           // 0..1 -> 32 cols/warp
    int wm = wid >> 1;          // 0..1 -> 32 rows/warp
    int k32_steps = K >> 5;
    int total_steps = K >> 6;
    int step_beg = (total_steps * sk) / n_sk;
    int step_end = (total_steps * (sk + 1)) / n_sk;
    if (step_beg >= step_end) return;

    float acc[2][4][4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.f;
        }
    }

    auto stage_load = [&](int st, int step) {
        int k0 = step * 64;
        int ks0 = step * 2;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = tid + u * 128; // 0..255 = 64 rows * 4 uint4s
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
        if (tid < 64) {
            if (m_cta + tid < M) {
                uint16_t sc2 = __ldg((const uint16_t*)(a.x_scale + (int64_t)(m_cta + tid) * k32_steps + ks0));
                s_xs[st][tid][0] = (uint8_t)(sc2 & 0xFFu);
                s_xs[st][tid][1] = (uint8_t)(sc2 >> 8);
            } else {
                s_xs[st][tid][0] = 0u;
                s_xs[st][tid][1] = 0u;
            }
        } else if (is_mxfp8_w) {
            int r = tid - 64;
            if (n_cta + r < N) {
                const uint8_t* wsb = (const uint8_t*)a.w_scales + (int64_t)(n_cta + r) * k32_steps + ks0;
                uint16_t ws2 = __ldg((const uint16_t*)wsb);
                s_ws[st][r][0] = (uint8_t)(ws2 & 0xFFu);
                s_ws[st][r][1] = (uint8_t)(ws2 >> 8);
            } else {
                s_ws[st][r][0] = 0u;
                s_ws[st][r][1] = 0u;
            }
        }
#if LF_ARCH >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

    stage_load(0, step_beg);
    for (int step = step_beg; step < step_end; ++step) {
        int cur = (step - step_beg) & 1;
        if (step + 1 < step_end) {
            stage_load(((step - step_beg) + 1) & 1, step + 1);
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
            uint32_t sfa[2];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr = wn * 32 + ni * 16;
                ra[ni][0] = *(const uint32_t*)&s_w[cur][nr + g][k_off + 4 * t0];
                ra[ni][1] = *(const uint32_t*)&s_w[cur][nr + 8 + g][k_off + 4 * t0];
                ra[ni][2] = *(const uint32_t*)&s_w[cur][nr + g][k_off + 16 + 4 * t0];
                ra[ni][3] = *(const uint32_t*)&s_w[cur][nr + 8 + g][k_off + 16 + 4 * t0];
                sfa[ni] = is_mxfp8_w ? (uint32_t)s_ws[cur][nr + m_sf][ks] : 0x7Fu;
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr = wm * 32 + mi * 8;
                uint32_t rb[2] = {
                    *(const uint32_t*)&s_x[cur][mr + g][k_off + 4 * t0],
                    *(const uint32_t*)&s_x[cur][mr + g][k_off + 16 + 4 * t0],
                };
                uint32_t sfb = (uint32_t)s_xs[cur][mr + g][ks];
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    ink2_mma_mxfp8_m16n8k32(acc[ni][mi], ra[ni], rb, sfa[ni], sfb);
                }
            }
        }
        __syncthreads();
    }

    int64_t plane_off = (int64_t)sk * M * N;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n0 = n_cta + wn * 32 + ni * 16 + g;
        int n1 = n0 + 8;
        float ws0 = is_mxfp8_w ? 1.f : ((n0 < N) ? __ldg(a.w_scales + n0) : 0.f);
        float ws1 = is_mxfp8_w ? 1.f : ((n1 < N) ? __ldg(a.w_scales + n1) : 0.f);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
            int m1 = m0 + 1;
            if (m0 < M) {
                if (n0 < N) {
                    ink2_w8a16_write_elem(a.out, plane_off + (int64_t)m0 * N + n0, n0, acc[ni][mi][0] * ws0, out_mode, a.softcap, a.unpadded_n);
                }
                if (n1 < N) {
                    ink2_w8a16_write_elem(a.out, plane_off + (int64_t)m0 * N + n1, n1, acc[ni][mi][2] * ws1, out_mode, a.softcap, a.unpadded_n);
                }
            }
            if (m1 < M) {
                if (n0 < N) {
                    ink2_w8a16_write_elem(a.out, plane_off + (int64_t)m1 * N + n0, n0, acc[ni][mi][1] * ws0, out_mode, a.softcap, a.unpadded_n);
                }
                if (n1 < N) {
                    ink2_w8a16_write_elem(a.out, plane_off + (int64_t)m1 * N + n1, n1, acc[ni][mi][3] * ws1, out_mode, a.softcap, a.unpadded_n);
                }
            }
        }
    }
}

// Ampere (`sm_80`/`sm_86`, no hardware FP8 TC) fused `W8(E4M3/MXFP8) x A16(BF16)` `128x128x64` `HMMA.16816.F32.BF16` GEMM:
// - Reads raw `a.x_q` as `const bf16_t*` directly via `cp.async.cg` (zero `ink2_mxfp8_quant_x` launches!).
// - Unpacks `E4M3` (+ per-32 `UE8M0` scale for MXFP8) -> `bf16_t` ONCE into `s_w[128][72]` in parallel with `cp.async.cg`.
// - Runs pure `64 x HMMA.16816.F32.BF16` per warp (`154.8 TFLOPS` on RTX A6000) with zero inner-loop FP32 scale ops!
// `grid = [ceil(M / 128), ceil(N / 128), 1], block = [256, 1, 1]`, `36 KiB` smem -> `2 CTAs/SM` under 100 KiB carveout.
extern "C" __global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 1)
#else
__launch_bounds__(256, 2)
#endif
void ink2_w8a16_hmma_bf16_128x128(
    const __grid_constant__ Ink2Fp8TcGemmArgs a
) {
    __shared__ __align__(128) bf16_t s_w[128][72];
    __shared__ __align__(128) bf16_t s_x[128][72];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    int m_cta = (int)blockIdx.x * 128;
    int n_cta = (int)blockIdx.y * 128;
    if (n_cta >= N || m_cta >= M || K <= 0 || (K & 63) != 0) return;

    const bool is_mxfp8_w = (a.mode & 16) != 0;
    const int out_mode = a.mode & 15;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid & 3;
    int wm = wid >> 2;
    int n_steps = K >> 6;
    int k32_steps = K >> 5;
    int n_sk = (int)gridDim.z;
    int sk = (int)blockIdx.z;
    int step_beg = (n_steps * sk) / n_sk;
    int step_end = (n_steps * (sk + 1)) / n_sk;

    // E4M3 -> BF16 table in shared (512 B), built with the same helper the scalar sequence used, so the
    // unpack below is bit-identical. sm_86 has no hw fp8 cvt; the ~36-op software sequence per pair was
    // most of this kernel's instruction count (4 pairs per thread per K-step vs ~16 HMMA).
    __shared__ __align__(16) uint16_t s_e4m3_lut[256];
    if (tid < 256) {
        s_e4m3_lut[tid] = (uint16_t)(lf_e4m3x2_to_bf16x2_u32((uint16_t)tid) & 0xffffu);
    }
    __syncthreads();

    const bf16_t* xb = (const bf16_t*)a.x_q;
    int nr_w = tid >> 1;      // 0..127
    int tk32 = tid & 1;       // 0..1 (32 E4M3 weights = 1 MXFP8 block per thread!)
    int xr0 = tid >> 3;       // 0..31
    int xc8 = (tid & 7) * 8;  // 0, 8, ..., 56
    int r_glob = n_cta + nr_w;
    bool r_ok = (r_glob < N);
    const uint8_t* w_row = r_ok ? (a.w_codes + (int64_t)r_glob * K) : nullptr;
    const uint8_t* ws_row = (r_ok && is_mxfp8_w) ? ((const uint8_t*)a.w_scales + (int64_t)r_glob * k32_steps) : nullptr;

    float acc[2][8][4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.f;
        }
    }

    auto unpack_e4m3_x8_bf16 = [](uint4 raw, bool scale_en, uint32_t sc2, const uint16_t* lut, bf16_t* dst16) {
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t w = words[j];
            uint32_t b0 = (uint32_t)lut[w & 0xffu] | ((uint32_t)lut[(w >> 8) & 0xffu] << 16);
            uint32_t b1 = (uint32_t)lut[(w >> 16) & 0xffu] | ((uint32_t)lut[(w >> 24) & 0xffu] << 16);
            if (scale_en) {
#if LF_ARCH >= 800
                asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(b0) : "r"(b0), "r"(sc2), "r"(0u));
                asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(b1) : "r"(b1), "r"(sc2), "r"(0u));
#else
                bf16_t* p0 = (bf16_t*)&b0;
                bf16_t* p1 = (bf16_t*)&b1;
                float s = lf_bf(*(const bf16_t*)&sc2);
                p0[0] = lf_tobf(lf_bf(p0[0]) * s); p0[1] = lf_tobf(lf_bf(p0[1]) * s);
                p1[0] = lf_tobf(lf_bf(p1[0]) * s); p1[1] = lf_tobf(lf_bf(p1[1]) * s);
#endif
            }
            *(uint32_t*)(dst16 + j * 4 + 0) = b0;
            *(uint32_t*)(dst16 + j * 4 + 2) = b1;
        }
    };

    for (int step = step_beg; step < step_end; ++step) {
        int k0 = step * 64;
#pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            int mr = ms * 32 + xr0;
            int mg = m_cta + mr;
            bf16_t* dst = &s_x[mr][xc8];
#if LF_ARCH >= 800
            if (mg < M) {
                uint32_t sa = (uint32_t)__cvta_generic_to_shared(dst);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(xb + (int64_t)mg * K + k0 + xc8) : "memory");
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
#else
            *(uint4*)dst = (mg < M) ? __ldg((const uint4*)(xb + (int64_t)mg * K + k0 + xc8)) : make_uint4(0u, 0u, 0u, 0u);
#endif
        }
#if LF_ARCH >= 800
        asm volatile("cp.async.commit_group;\n");
#endif

        bf16_t* wd = &s_w[nr_w][tk32 * 32];
        if (r_ok) {
            uint4 w0 = __ldg((const uint4*)(w_row + k0 + tk32 * 32 + 0));
            uint4 w1 = __ldg((const uint4*)(w_row + k0 + tk32 * 32 + 16));
            uint32_t sc2 = 0u;
            if (is_mxfp8_w) {
                uint8_t sb = __ldg(ws_row + step * 2 + tk32);
                float sc = (sb == 0u) ? 0.f : lf_e8m0_value(sb);
                uint16_t sb_bf = (uint16_t)(__float_as_uint(sc) >> 16);
                sc2 = (uint32_t)sb_bf | ((uint32_t)sb_bf << 16);
            }
            unpack_e4m3_x8_bf16(w0, is_mxfp8_w, sc2, s_e4m3_lut, wd + 0);
            unpack_e4m3_x8_bf16(w1, is_mxfp8_w, sc2, s_e4m3_lut, wd + 16);
        } else {
            *(uint4*)(wd + 0)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(wd + 8)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(wd + 16) = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(wd + 24) = make_uint4(0u, 0u, 0u, 0u);
        }

#if LF_ARCH >= 800
        asm volatile("cp.async.wait_group 0;\n");
#endif
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            // Uniform per-warp skip of N quarters entirely past N (128x128 tile is 4 x 32-col warps;
            // e.g. N=64 skips half the warps).
            if (n_cta + wn * 32 >= N) continue;
            int ko = ks * 16;
            uint32_t af0[4], af1[4];
#if LF_ARCH >= 800
            {
                int r0 = wn * 32 + (lane & 15);
                int c0 = ko + ((lane >> 4) * 8);
                uint32_t sa0 = (uint32_t)__cvta_generic_to_shared(&s_w[r0][c0]);
                uint32_t sa1 = (uint32_t)__cvta_generic_to_shared(&s_w[r0 + 16][c0]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(sa0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(sa1));
            }
#else
            int nr0 = wn * 32, nr1 = nr0 + 16;
            af0[0] = *(const uint32_t*)&s_w[nr0 + g][ko + 2 * t0];
            af0[1] = *(const uint32_t*)&s_w[nr0 + 8 + g][ko + 2 * t0];
            af0[2] = *(const uint32_t*)&s_w[nr0 + g][ko + 8 + 2 * t0];
            af0[3] = *(const uint32_t*)&s_w[nr0 + 8 + g][ko + 8 + 2 * t0];
            af1[0] = *(const uint32_t*)&s_w[nr1 + g][ko + 2 * t0];
            af1[1] = *(const uint32_t*)&s_w[nr1 + 8 + g][ko + 2 * t0];
            af1[2] = *(const uint32_t*)&s_w[nr1 + g][ko + 8 + 2 * t0];
            af1[3] = *(const uint32_t*)&s_w[nr1 + 8 + g][ko + 8 + 2 * t0];
#endif
#pragma unroll
            for (int mp = 0; mp < 4; ++mp) {
                int mb = wm * 64 + mp * 16;
                // Uniform per-warp skip of 16-row tiles entirely past M (e.g. m=39 skips the whole
                // upper 64-row half and the 48..63 tile -> ~2.7x less HMMA work for short prompts).
                if (m_cta + mb >= M) continue;
                uint32_t bf[4];
#if LF_ARCH >= 800
                int rb = mb + (lane & 7) + (((lane >> 4) & 1) * 8);
                int cb = ko + (((lane >> 3) & 1) * 8);
                uint32_t sb_a = (uint32_t)__cvta_generic_to_shared(&s_x[rb][cb]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(sb_a));
#else
                bf[0] = *(const uint32_t*)&s_x[mb + g][ko + 2 * t0];
                bf[1] = *(const uint32_t*)&s_x[mb + g][ko + 8 + 2 * t0];
                bf[2] = *(const uint32_t*)&s_x[mb + 8 + g][ko + 2 * t0];
                bf[3] = *(const uint32_t*)&s_x[mb + 8 + g][ko + 8 + 2 * t0];
#endif
                ink2_mma_bf16_m16n8k16_mtp(acc[0][2 * mp + 0], af0, bf[0], bf[1]);
                ink2_mma_bf16_m16n8k16_mtp(acc[0][2 * mp + 1], af0, bf[2], bf[3]);
                ink2_mma_bf16_m16n8k16_mtp(acc[1][2 * mp + 0], af1, bf[0], bf[1]);
                ink2_mma_bf16_m16n8k16_mtp(acc[1][2 * mp + 1], af1, bf[2], bf[3]);
            }
        }
        __syncthreads();
    }

    if (n_sk > 1) {
        // Split-K: write raw f32 partials to `(float*)a.out + sk * M * N`; the host launches
        // `ink2_w8a16_hmma_bf16_splitk_reduce` to sum planes and apply `mode`/softcap/unpadded.
        float* plane = (float*)a.out + (int64_t)sk * (int64_t)M * N;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g;
            int n1 = n0 + 8;
            float ws0 = is_mxfp8_w ? 1.f : ((n0 < N) ? __ldg(a.w_scales + n0) : 0.f);
            float ws1 = is_mxfp8_w ? 1.f : ((n1 < N) ? __ldg(a.w_scales + n1) : 0.f);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0;
                int m1 = m0 + 1;
                if (m0 < M) {
                    if (n0 < N) plane[(int64_t)m0 * N + n0] = acc[ni][mi][0] * ws0;
                    if (n1 < N) plane[(int64_t)m0 * N + n1] = acc[ni][mi][2] * ws1;
                }
                if (m1 < M) {
                    if (n0 < N) plane[(int64_t)m1 * N + n0] = acc[ni][mi][1] * ws0;
                    if (n1 < N) plane[(int64_t)m1 * N + n1] = acc[ni][mi][3] * ws1;
                }
            }
        }
        return;
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n0 = n_cta + wn * 32 + ni * 16 + g;
        int n1 = n0 + 8;
        float ws0 = is_mxfp8_w ? 1.f : ((n0 < N) ? __ldg(a.w_scales + n0) : 0.f);
        float ws1 = is_mxfp8_w ? 1.f : ((n1 < N) ? __ldg(a.w_scales + n1) : 0.f);
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0;
            int m1 = m0 + 1;
            if (m0 < M) {
                if (n0 < N) ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n0, n0, acc[ni][mi][0] * ws0, out_mode, a.softcap, a.unpadded_n);
                if (n1 < N) ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n1, n1, acc[ni][mi][2] * ws1, out_mode, a.softcap, a.unpadded_n);
            }
            if (m1 < M) {
                if (n0 < N) ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n0, n0, acc[ni][mi][1] * ws0, out_mode, a.softcap, a.unpadded_n);
                if (n1 < N) ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n1, n1, acc[ni][mi][3] * ws1, out_mode, a.softcap, a.unpadded_n);
            }
        }
    }
}

// Split-K reduction for `ink2_w8a16_hmma_bf16_128x128` (`gridDim.z > 1` wrote f32 partial planes at
// `a.w_codes + plane * M * N`). Sums planes in fp32, then applies the kernel's output mode/softcap/unpadded.
LF_KERNEL(ink2_w8a16_hmma_bf16_splitk_reduce, Ink2W8A16GemmArgs) {
    int M = a.m;
    int N = a.n;
    int64_t total = (int64_t)M * N;
    int planes = (int)a.scratch;
    int out_mode = a.mode & 15;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
        const float* p = (const float*)a.w_codes + idx;
        float sum = 0.f;
        for (int s = 0; s < planes; ++s) sum += p[(int64_t)s * total];
        ink2_w8a16_write_elem(a.out, idx, (int)(idx % N), sum, out_mode, a.softcap, a._pad);
    }
}

// Pure-cubin BF16 Tensor-Core GEMM (`M > 16`, `grid = [ceil(N / 64), ceil(M / 64), 1], block = [128, 1, 1]`):
// Replaces cuBLAS (`CUBLAS_COMPUTE_32F`) across all `BF16 -> BF16` (`mode = 0`), `BF16 -> F32` (`mode = 1`),
// and `BF16 -> softcap F32` (`mode = 2`, `_pad = unpadded_n`) GEMMs (`36 KiB` static smem -> 2 CTAs/SM!).
LF_KERNEL(ink2_bf16_tc_gemm_64x64, Ink2W8A16GemmArgs) {
    __shared__ __align__(16) bf16_t s_w[2][64][72];
    __shared__ __align__(16) bf16_t s_x[2][64][72];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    int n_cta = (int)blockIdx.x * 64;
    int m_cta = (int)blockIdx.y * 64;
    if (n_cta >= N || m_cta >= M || K <= 0) return;

    const bf16_t* w_all = (const bf16_t*)a.w_codes;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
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

    bool fast_k64 = ((K & 63) == 0) && (((uintptr_t)w_all & 15u) == 0) && (((uintptr_t)a.x_bf16 & 15u) == 0);
    if (fast_k64) {
        int n_steps = K >> 6;
        auto stage_load = [&](int st, int k0) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                int idx = tid + u * 128;
                int r = idx >> 3;
                int c8 = (idx & 7) * 8;
                const bf16_t* gw = w_all + (int64_t)(n_cta + r) * K + k0 + c8;
                const bf16_t* gx = a.x_bf16 + (int64_t)(m_cta + r) * K + k0 + c8;
#if LF_ARCH >= 800
                uint32_t sw_a = (uint32_t)__cvta_generic_to_shared(&s_w[st][r][c8]);
                uint32_t sx_a = (uint32_t)__cvta_generic_to_shared(&s_x[st][r][c8]);
                if (n_cta + r < N) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_a), "l"(gw));
                } else {
                    *(uint4*)&s_w[st][r][c8] = make_uint4(0, 0, 0, 0);
                }
                if (m_cta + r < M) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sx_a), "l"(gx));
                } else {
                    *(uint4*)&s_x[st][r][c8] = make_uint4(0, 0, 0, 0);
                }
#else
                *(uint4*)&s_w[st][r][c8] = (n_cta + r < N) ? __ldg((const uint4*)gw) : make_uint4(0, 0, 0, 0);
                *(uint4*)&s_x[st][r][c8] = (m_cta + r < M) ? __ldg((const uint4*)gx) : make_uint4(0, 0, 0, 0);
#endif
            }
#if LF_ARCH >= 800
            asm volatile("cp.async.commit_group;\n");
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

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k_off = ks * 16;
                uint32_t af[2][4];
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int nr = n_sub + ni * 16;
                    af[ni][0] = *(const uint32_t*)&s_w[cur][nr + g][k_off + 2 * t];
                    af[ni][1] = *(const uint32_t*)&s_w[cur][nr + 8 + g][k_off + 2 * t];
                    af[ni][2] = *(const uint32_t*)&s_w[cur][nr + g][k_off + 8 + 2 * t];
                    af[ni][3] = *(const uint32_t*)&s_w[cur][nr + 8 + g][k_off + 8 + 2 * t];
                }
                uint32_t bf[4][2];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int mr = m_sub + mi * 8;
                    bf[mi][0] = *(const uint32_t*)&s_x[cur][mr + g][k_off + 2 * t];
                    bf[mi][1] = *(const uint32_t*)&s_x[cur][mr + g][k_off + 8 + 2 * t];
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        ink2_mma_bf16_m16n8k16_mtp(acc[ni][mi], af[ni], bf[mi][0], bf[mi][1]);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += 64) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                int idx = tid + u * 128;
                int r = idx >> 3;
                int c8 = (idx & 7) * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_w[0][r][c8 + j] = (n_cta + r < N && k0 + c8 + j < K) ? __ldg(w_all + (int64_t)(n_cta + r) * K + k0 + c8 + j) : (bf16_t)0;
                    s_x[0][r][c8 + j] = (m_cta + r < M && k0 + c8 + j < K) ? __ldg(a.x_bf16 + (int64_t)(m_cta + r) * K + k0 + c8 + j) : (bf16_t)0;
                }
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k_off = ks * 16;
                if (k0 + k_off < K) {
                    uint32_t af[2][4];
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int nr = n_sub + ni * 16;
                        af[ni][0] = *(const uint32_t*)&s_w[0][nr + g][k_off + 2 * t];
                        af[ni][1] = *(const uint32_t*)&s_w[0][nr + 8 + g][k_off + 2 * t];
                        af[ni][2] = *(const uint32_t*)&s_w[0][nr + g][k_off + 8 + 2 * t];
                        af[ni][3] = *(const uint32_t*)&s_w[0][nr + 8 + g][k_off + 8 + 2 * t];
                    }
                    uint32_t bf[4][2];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        int mr = m_sub + mi * 8;
                        bf[mi][0] = *(const uint32_t*)&s_x[0][mr + g][k_off + 2 * t];
                        bf[mi][1] = *(const uint32_t*)&s_x[0][mr + g][k_off + 8 + 2 * t];
                    }
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            ink2_mma_bf16_m16n8k16_mtp(acc[ni][mi], af[ni], bf[mi][0], bf[mi][1]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n0 = n_cta + n_sub + ni * 16 + g;
        int n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = m_cta + m_sub + mi * 8 + 2 * t;
            int m1 = m0 + 1;
            if (m0 < M) {
                if (n0 < N) ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n0, n0, acc[ni][mi][0], a.mode, a.softcap, a._pad);
                if (n1 < N) ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n1, n1, acc[ni][mi][2], a.mode, a.softcap, a._pad);
            }
            if (m1 < M) {
                if (n0 < N) ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n0, n0, acc[ni][mi][1], a.mode, a.softcap, a._pad);
                if (n1 < N) ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n1, n1, acc[ni][mi][3], a.mode, a.softcap, a._pad);
            }
        }
    }
}

// Coalesced `M == 1` MXFP8 (`E4M3` + `UE8M0` per 32 cols) GEMV (`grid = [ceil(N / 4), 1, 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_mxfp8_gemv_m1, Ink2W8A16GemmArgs) {
    __shared__ __align__(16) float s_x[2048];

    int N = a.n;
    int K = a.k;
    lf_pdl_wait();
    if (a.m <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) {
        lf_pdl_launch();
        return;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nr = (int)blockIdx.x * 4 + wid;
    int k32_steps = K >> 5;
    const uint8_t* w_row = (nr < N) ? (a.w_codes + (int64_t)nr * K) : nullptr;
    const uint8_t* s_row = (nr < N) ? ((const uint8_t*)a.w_scales + (int64_t)nr * k32_steps) : nullptr;
    float acc = 0.f;

    for (int k_tile = 0; k_tile < K; k_tile += 2048) {
        int k_len = min(2048, K - k_tile);
        for (int i = threadIdx.x; i < k_len; i += 128) {
            s_x[i] = lf_bf(__ldg(a.x_bf16 + k_tile + i));
        }
        __syncthreads();

        if (w_row != nullptr) {
            const uint8_t* w_sub = w_row + k_tile;
            const uint8_t* s_sub = s_row + (k_tile >> 5);
            for (int c = lane * 16; c < k_len; c += 512) {
                uint4 wu = __ldg((const uint4*)(w_sub + c));
                float bscale = lf_e8m0_value(__ldg(s_sub + (c >> 5)));
                const uint16_t* wp = (const uint16_t*)&wu;
                float blk = 0.f;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    uint32_t f16x2 = ink2_e4m3x2_to_f16x2(wp[p]);
                    const __half* hp = (const __half*)&f16x2;
                    blk = fmaf(__half2float(hp[0]), s_x[c + 2 * p], blk);
                    blk = fmaf(__half2float(hp[1]), s_x[c + 2 * p + 1], blk);
                }
                acc = fmaf(blk, bscale, acc);
            }
        }
        __syncthreads();
    }

    acc = lf_warp_sum(acc);
    if (lane == 0 && nr < N) {
        ink2_w8a16_write_elem(a.out, nr, nr, acc, a.mode & 15, a.softcap, a._pad);
    }
    lf_pdl_launch();
}

// Exact unquantized-X (`BF16`/`F16`) per-warp 4-stage `cp.async` ring small-M (`1 <= M <= 8, K % 32 == 0`) GEMM:
// - Stages `x_bf16 [M, k_len]` (`<= 1536` cols = `24 KiB`) ONCE per super-tile, eliminating `144` `quant_x` launches/round!
// - Warp-private 4-stage `cp.async.cg` weight ring with ZERO `__syncthreads()` inside the K loop!
// - Exact `E4M3 -> F16` (`FP8` row-scale) or `E4M3 * UE8M0 -> BF16` (`MXFP8` per-32 scale) hardware widening!
// - 100% bit-for-bit row-invariant across `M = 1..8` (so `step_m1` and `verify(w=2,4,8)` emit identical tokens)!
LF_KERNEL(ink2_w8a16_warp_ring_m8, Ink2W8A16GemmArgs) {
    __shared__ __align__(16) uint8_t  s_w_ring[4][4][16][48];
    __shared__ __align__(16) uint16_t s_x[8][1536];
    __shared__ float s_acc[4][8][16];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 31) != 0) return;

    const bool is_mxfp8_w = (a.mode & 16) != 0;
    const bool k_split4 = (a.mode & 32) != 0;
    const int out_mode = a.mode & 15;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int r_ld = lane >> 1;
    int c_ld = (lane & 1) * 16;

    int n_base = k_split4 ? ((int)blockIdx.x * 16) : ((int)blockIdx.x * 64 + wid * 16);
    if ((k_split4 ? ((int)blockIdx.x * 16) : ((int)blockIdx.x * 64)) >= N) return;

    int k32_total = K >> 5;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k_sup = 0; k_sup < K; k_sup += 1536) {
        int k_len = min(1536, K - k_sup);
        int ks_sup = k_sup >> 5;
        int ks_cnt = k_len >> 5;

        int total_vec8 = M * (k_len >> 3);
        for (int idx = tid; idx < total_vec8; idx += 128) {
            int mr = idx / (k_len >> 3);
            int c8 = (idx % (k_len >> 3)) * 8;
            uint4 xu = __ldg((const uint4*)(a.x_bf16 + (int64_t)mr * K + k_sup + c8));
            if (is_mxfp8_w) {
                *(uint4*)&s_x[mr][c8] = xu;
            } else {
                const bf16_t* bp = (const bf16_t*)&xu;
                __half2* hp = (__half2*)&s_x[mr][c8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hp[j] = __floats2half2_rn(lf_bf(bp[2 * j]), lf_bf(bp[2 * j + 1]));
                }
            }
        }
        __syncthreads();

        if (n_base < N) {
            int ks_first = k_split4 ? wid : 0;
            int ks_stride = k_split4 ? 4 : 1;
            int n_iters = (ks_first < ks_cnt) ? ((ks_cnt - 1 - ks_first) / ks_stride + 1) : 0;

            auto issue_w = [&](int slot, int it) {
                int ks_loc = ks_first + it * ks_stride;
                const uint8_t* gw = a.w_codes + (int64_t)(n_base + r_ld) * K + k_sup + ks_loc * 32 + c_ld;
#if LF_ARCH >= 800
                uint32_t sw_a = (uint32_t)__cvta_generic_to_shared(&s_w_ring[wid][slot][r_ld][c_ld]);
                if (n_base + r_ld < N) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_a), "l"(gw));
                } else {
                    *(uint4*)&s_w_ring[wid][slot][r_ld][c_ld] = make_uint4(0, 0, 0, 0);
                }
                asm volatile("cp.async.commit_group;\n");
#else
                *(uint4*)&s_w_ring[wid][slot][r_ld][c_ld] = (n_base + r_ld < N)
                    ? __ldg((const uint4*)gw)
                    : make_uint4(0, 0, 0, 0);
#endif
            };

            int preload = min(3, n_iters);
            for (int p = 0; p < preload; ++p) {
                issue_w(p, p);
            }

            for (int it = 0; it < n_iters; ++it) {
                int slot = it & 3;
                if (it + 3 < n_iters) {
                    issue_w((it + 3) & 3, it + 3);
#if LF_ARCH >= 800
                    asm volatile("cp.async.wait_group 3;\n");
#endif
                } else {
                    int rem = (n_iters - 1) - it;
#if LF_ARCH >= 800
                    if (rem == 2) {
                        asm volatile("cp.async.wait_group 2;\n");
                    } else if (rem == 1) {
                        asm volatile("cp.async.wait_group 1;\n");
                    } else {
                        asm volatile("cp.async.wait_group 0;\n");
                    }
#endif
                }
                __syncwarp();

                int ks_loc = ks_first + it * ks_stride;
                int k_off = ks_loc * 32;
                float bsc0 = 1.f, bsc1 = 1.f;
                if (is_mxfp8_w) {
                    int r0 = n_base + g;
                    int r1 = r0 + 8;
                    bsc0 = (r0 < N) ? lf_e8m0_value(__ldg((const uint8_t*)a.w_scales + (int64_t)r0 * k32_total + ks_sup + ks_loc)) : 0.f;
                    bsc1 = (r1 < N) ? lf_e8m0_value(__ldg((const uint8_t*)a.w_scales + (int64_t)r1 * k32_total + ks_sup + ks_loc)) : 0.f;
                }

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int col0 = sub * 16;
                    uint16_t p0 = *(const uint16_t*)&s_w_ring[wid][slot][g][col0 + 2 * t0];
                    uint16_t p1 = *(const uint16_t*)&s_w_ring[wid][slot][8 + g][col0 + 2 * t0];
                    uint16_t p2 = *(const uint16_t*)&s_w_ring[wid][slot][g][col0 + 8 + 2 * t0];
                    uint16_t p3 = *(const uint16_t*)&s_w_ring[wid][slot][8 + g][col0 + 8 + 2 * t0];
                    uint32_t b0 = (g < M) ? *(const uint32_t*)&s_x[g][k_off + col0 + 2 * t0] : 0u;
                    uint32_t b1 = (g < M) ? *(const uint32_t*)&s_x[g][k_off + col0 + 8 + 2 * t0] : 0u;
                    if (is_mxfp8_w) {
                        auto scale_bf16x2 = [](uint16_t wp, float sc) -> uint32_t {
                            uint32_t h2 = ink2_e4m3x2_to_f16x2(wp);
                            const __half* hp = (const __half*)&h2;
                            uint32_t out;
                            bf16_t* bp = (bf16_t*)&out;
                            bp[0] = lf_tobf(__half2float(hp[0]) * sc);
                            bp[1] = lf_tobf(__half2float(hp[1]) * sc);
                            return out;
                        };
                        uint32_t af[4] = {
                            scale_bf16x2(p0, bsc0),
                            scale_bf16x2(p1, bsc1),
                            scale_bf16x2(p2, bsc0),
                            scale_bf16x2(p3, bsc1),
                        };
                        ink2_mma_bf16_m16n8k16_mtp(acc, af, b0, b1);
                    } else {
                        uint32_t af[4] = {
                            ink2_e4m3x2_to_f16x2(p0),
                            ink2_e4m3x2_to_f16x2(p1),
                            ink2_e4m3x2_to_f16x2(p2),
                            ink2_e4m3x2_to_f16x2(p3),
                        };
                        ink2_mma_f16_m16n8k16(acc, af, b0, b1);
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    if (k_split4) {
        int m0 = 2 * t0;
        int m1 = m0 + 1;
        if (m0 < 8) {
            s_acc[wid][m0][g] = acc[0];
            s_acc[wid][m0][8 + g] = acc[2];
        }
        if (m1 < 8) {
            s_acc[wid][m1][g] = acc[1];
            s_acc[wid][m1][8 + g] = acc[3];
        }
        __syncthreads();

        int total_out = M * 16;
        for (int idx = tid; idx < total_out; idx += 128) {
            int mr = idx >> 4;
            int n_loc = idx & 15;
            int nc = n_base + n_loc;
            if (nc < N) {
                float sum = s_acc[0][mr][n_loc] + s_acc[1][mr][n_loc] + s_acc[2][mr][n_loc] + s_acc[3][mr][n_loc];
                float ws = is_mxfp8_w ? 1.f : __ldg(a.w_scales + nc);
                ink2_w8a16_write_elem(a.out, (int64_t)mr * N + nc, nc, sum * ws, out_mode, a.softcap, a._pad);
            }
        }
    } else if (n_base < N) {
        int n0 = n_base + g;
        int n1 = n0 + 8;
        float ws0 = is_mxfp8_w ? 1.f : ((n0 < N) ? __ldg(a.w_scales + n0) : 0.f);
        float ws1 = is_mxfp8_w ? 1.f : ((n1 < N) ? __ldg(a.w_scales + n1) : 0.f);
        int m0 = 2 * t0;
        int m1 = m0 + 1;
        if (m0 < M) {
            if (n0 < N) ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n0, n0, acc[0] * ws0, out_mode, a.softcap, a._pad);
            if (n1 < N) ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n1, n1, acc[2] * ws1, out_mode, a.softcap, a._pad);
        }
        if (m1 < M) {
            if (n0 < N) ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n0, n0, acc[1] * ws0, out_mode, a.softcap, a._pad);
            if (n1 < N) ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n1, n1, acc[3] * ws1, out_mode, a.softcap, a._pad);
        }
    }
}

// Per-warp 4-stage `cp.async` ring SM120 `QMMA.SF.16832` small-M (`1 <= M <= 8, K % 32 == 0`) GEMM
// (`block = [128, 1, 1]`):
// - Stages pre-quantized `x_q [M, K]` + `x_scale [M, K / 32]` ONCE per `3072`-col super-tile (`24 KiB`),
//   avoiding redundant per-CTA BF16->F16 unpacking across up to `12,504` CTAs!
// - Runs a warp-private 4-stage `cp.async.cg` weight ring with ZERO `__syncthreads()` inside the K loop!
// - When `(a.mode & 32) != 0` (`N < 4096`, e.g. `W_o = 2304`, `kv_pack = 1056`): 4 warps split `K` 4-ways
//   on `16` output rows (`grid = [ceil(N / 16), 1, 1]`), keeping all `170` RTX 5090 SMs busy!
// - When `(a.mode & 32) == 0` (`N >= 4096`, e.g. `q_all_pack = 7832`, `unembed_w = 200064`): each warp
//   independently owns `16` output rows (`64` rows/CTA, `grid = [ceil(N / 64), 1, 1]`, zero cross-warp reduction!).
// - 100% row-invariant across `M = 1..8`!
LF_KERNEL(ink2_qmma_warp_ring_m8, Ink2Fp8TcGemmArgs) {
    __shared__ __align__(16) uint8_t s_w_ring[4][4][16][48];
    __shared__ __align__(16) uint8_t s_xq[8][3072];
    __shared__ __align__(16) uint8_t s_xs[8][96];
    __shared__ float s_acc[4][8][16];

    int M = a.m;
    int N = a.n;
    int K = a.k;
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K & 31) != 0) return;

    const bool is_mxfp8_w = (a.mode & 16) != 0;
    const bool k_split4 = (a.mode & 32) != 0;
    const int out_mode = a.mode & 15;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int r_ld = lane >> 1;
    int c_ld = (lane & 1) * 16;

    int n_base = k_split4 ? ((int)blockIdx.x * 16) : ((int)blockIdx.x * 64 + wid * 16);
    if ((k_split4 ? ((int)blockIdx.x * 16) : ((int)blockIdx.x * 64)) >= N) return;

    int k32_total = K >> 5;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k_sup = 0; k_sup < K; k_sup += 3072) {
        int k_len = min(3072, K - k_sup);
        int ks_sup = k_sup >> 5;
        int ks_cnt = k_len >> 5;

        // Cooperatively stage `x_q [M, k_len]` and `x_scale [M, ks_cnt]` once for the super-tile
        int total_vec16 = M * (k_len >> 4);
        for (int idx = tid; idx < total_vec16; idx += 128) {
            int mr = idx / (k_len >> 4);
            int c16 = (idx % (k_len >> 4)) * 16;
            *(uint4*)&s_xq[mr][c16] = __ldg((const uint4*)(a.x_q + (int64_t)mr * K + k_sup + c16));
        }
        int total_sc = M * ks_cnt;
        for (int idx = tid; idx < total_sc; idx += 128) {
            int mr = idx / ks_cnt;
            int ks_i = idx % ks_cnt;
            s_xs[mr][ks_i] = __ldg(a.x_scale + (int64_t)mr * k32_total + ks_sup + ks_i);
        }
        __syncthreads();

        if (n_base < N) {
            int ks_first = k_split4 ? wid : 0;
            int ks_stride = k_split4 ? 4 : 1;
            int n_iters = (ks_first < ks_cnt) ? ((ks_cnt - 1 - ks_first) / ks_stride + 1) : 0;

            auto issue_w = [&](int slot, int it) {
                int ks_loc = ks_first + it * ks_stride;
                const uint8_t* gw = a.w_codes + (int64_t)(n_base + r_ld) * K + k_sup + ks_loc * 32 + c_ld;
#if LF_ARCH >= 800
                uint32_t sw_a = (uint32_t)__cvta_generic_to_shared(&s_w_ring[wid][slot][r_ld][c_ld]);
                if (n_base + r_ld < N) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sw_a), "l"(gw));
                } else {
                    *(uint4*)&s_w_ring[wid][slot][r_ld][c_ld] = make_uint4(0, 0, 0, 0);
                }
                asm volatile("cp.async.commit_group;\n");
#else
                *(uint4*)&s_w_ring[wid][slot][r_ld][c_ld] = (n_base + r_ld < N)
                    ? __ldg((const uint4*)gw)
                    : make_uint4(0, 0, 0, 0);
#endif
            };

            int preload = min(3, n_iters);
            for (int p = 0; p < preload; ++p) {
                issue_w(p, p);
            }

            for (int it = 0; it < n_iters; ++it) {
                int slot = it & 3;
                if (it + 3 < n_iters) {
                    issue_w((it + 3) & 3, it + 3);
#if LF_ARCH >= 800
                    asm volatile("cp.async.wait_group 3;\n");
#endif
                } else {
                    int rem = (n_iters - 1) - it;
#if LF_ARCH >= 800
                    if (rem == 2) {
                        asm volatile("cp.async.wait_group 2;\n");
                    } else if (rem == 1) {
                        asm volatile("cp.async.wait_group 1;\n");
                    } else {
                        asm volatile("cp.async.wait_group 0;\n");
                    }
#endif
                }
                __syncwarp();

                int ks_loc = ks_first + it * ks_stride;
                int k_off = ks_loc * 32;
                uint32_t ra[4] = {
                    *(const uint32_t*)&s_w_ring[wid][slot][g][4 * t0],
                    *(const uint32_t*)&s_w_ring[wid][slot][8 + g][4 * t0],
                    *(const uint32_t*)&s_w_ring[wid][slot][g][16 + 4 * t0],
                    *(const uint32_t*)&s_w_ring[wid][slot][8 + g][16 + 4 * t0],
                };
                uint32_t rb[2] = {0u, 0u};
                uint32_t sfb = 0u;
                if (g < M) {
                    rb[0] = *(const uint32_t*)&s_xq[g][k_off + 4 * t0];
                    rb[1] = *(const uint32_t*)&s_xq[g][k_off + 16 + 4 * t0];
                    sfb = (uint32_t)s_xs[g][ks_loc];
                }
                uint32_t sfa = 0x7Fu;
                if (is_mxfp8_w) {
                    sfa = (n_base + m_sf < N)
                        ? (uint32_t)__ldg((const uint8_t*)a.w_scales + (int64_t)(n_base + m_sf) * k32_total + ks_sup + ks_loc)
                        : 0u;
                }
                ink2_mma_mxfp8_m16n8k32(acc, ra, rb, sfa, sfb);
                __syncwarp();
            }
        }
        __syncthreads();
    }

    if (k_split4) {
        int m0 = 2 * t0;
        int m1 = m0 + 1;
        if (m0 < 8) {
            s_acc[wid][m0][g] = acc[0];
            s_acc[wid][m0][8 + g] = acc[2];
        }
        if (m1 < 8) {
            s_acc[wid][m1][g] = acc[1];
            s_acc[wid][m1][8 + g] = acc[3];
        }
        __syncthreads();

        int total_out = M * 16;
        for (int idx = tid; idx < total_out; idx += 128) {
            int mr = idx >> 4;
            int n_loc = idx & 15;
            int nc = n_base + n_loc;
            if (nc < N) {
                float sum = s_acc[0][mr][n_loc] + s_acc[1][mr][n_loc] + s_acc[2][mr][n_loc] + s_acc[3][mr][n_loc];
                float ws = is_mxfp8_w ? 1.f : __ldg(a.w_scales + nc);
                ink2_w8a16_write_elem(a.out, (int64_t)mr * N + nc, nc, sum * ws, out_mode, a.softcap, a.unpadded_n);
            }
        }
    } else if (n_base < N) {
        int n0 = n_base + g;
        int n1 = n0 + 8;
        float ws0 = is_mxfp8_w ? 1.f : ((n0 < N) ? __ldg(a.w_scales + n0) : 0.f);
        float ws1 = is_mxfp8_w ? 1.f : ((n1 < N) ? __ldg(a.w_scales + n1) : 0.f);
        int m0 = 2 * t0;
        int m1 = m0 + 1;
        if (m0 < M) {
            if (n0 < N) ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n0, n0, acc[0] * ws0, out_mode, a.softcap, a.unpadded_n);
            if (n1 < N) ink2_w8a16_write_elem(a.out, (int64_t)m0 * N + n1, n1, acc[2] * ws1, out_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < M) {
            if (n0 < N) ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n0, n0, acc[1] * ws0, out_mode, a.softcap, a.unpadded_n);
            if (n1 < N) ink2_w8a16_write_elem(a.out, (int64_t)m1 * N + n1, n1, acc[3] * ws1, out_mode, a.softcap, a.unpadded_n);
        }
    }
}

// Batched / Prefill (`M > 16`) W8A16 / MXFP8 fallback Tensor-Core GEMM (`grid = [ceil(N / 64), ceil(M / 64), 1], block = [128, 1, 1]`):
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

    const bool is_mxfp8_w = (a.mode & 16) != 0;
    const int out_mode = a.mode & 15;
    const int k32_steps = K >> 5;
    for (int k0 = 0; k0 < K; k0 += 32) {
        int ks_blk = k0 >> 5;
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
            if (is_mxfp8_w) {
                float bsc = (n_cta + r < N && ks_blk < k32_steps)
                    ? lf_e8m0_value(__ldg((const uint8_t*)a.w_scales + (int64_t)(n_cta + r) * k32_steps + ks_blk))
                    : 0.f;
                const __half* hp = (const __half*)&wf16;
                bf16_t* wb = (bf16_t*)&s_w[r][c2];
                wb[0] = lf_tobf(__half2float(hp[0]) * bsc);
                wb[1] = lf_tobf(__half2float(hp[1]) * bsc);
                bf16_t* xb = (bf16_t*)&s_x[r][c2];
                xb[0] = (m_cta + r < M && k0 + c2 < K) ? __ldg(a.x_bf16 + (int64_t)(m_cta + r) * K + k0 + c2) : (bf16_t)0;
                xb[1] = (m_cta + r < M && k0 + c2 + 1 < K) ? __ldg(a.x_bf16 + (int64_t)(m_cta + r) * K + k0 + c2 + 1) : (bf16_t)0;
            } else {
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
                    if (is_mxfp8_w) {
                        ink2_mma_bf16_m16n8k16_mtp(acc[ni][mi], af[ni], bf[mi][0], bf[mi][1]);
                    } else {
                        ink2_mma_f16_m16n8k16(acc[ni][mi], af[ni], bf[mi][0], bf[mi][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n_col0 = n_cta + n_sub + ni * 16 + g;
        int n_col1 = n_col0 + 8;
        float sc0 = is_mxfp8_w ? 1.f : ((n_col0 < N) ? __ldg(a.w_scales + n_col0) : 0.f);
        float sc1 = is_mxfp8_w ? 1.f : ((n_col1 < N) ? __ldg(a.w_scales + n_col1) : 0.f);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m_row0 = m_cta + m_sub + mi * 8 + 2 * t;
            int m_row1 = m_row0 + 1;
            if (m_row0 < M && n_col0 < N) {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row0 * N + n_col0, n_col0, acc[ni][mi][0] * sc0, out_mode, a.softcap, a._pad);
            }
            if (m_row1 < M && n_col0 < N) {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row1 * N + n_col0, n_col0, acc[ni][mi][1] * sc0, out_mode, a.softcap, a._pad);
            }
            if (m_row0 < M && n_col1 < N) {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row0 * N + n_col1, n_col1, acc[ni][mi][2] * sc1, out_mode, a.softcap, a._pad);
            }
            if (m_row1 < M && n_col1 < N) {
                ink2_w8a16_write_elem(a.out, (int64_t)m_row1 * N + n_col1, n_col1, acc[ni][mi][3] * sc1, out_mode, a.softcap, a._pad);
            }
        }
    }
}

// Coalesced per-row `e4m3` FP8 fold + softcap + greedy/Gumbel stage 1 (`grid = [ceil(vocab_size / 128), 1, 1], block = [256, 1, 1]`):
// Halves `fold_weight` HBM3e reads across all 7 Markov steps (`uint2` = 8 `e4m3` bytes/lane vs `uint4` = 16 BF16 bytes/lane).
LF_KERNEL(ink2_mtp_fold_stage1_fp8, Ink2MtpFoldFp8Args) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_esum[8];
    __shared__ float s_lat_l2;
    __shared__ float s_lb_raw;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    lf_pdl_wait();
    float temp = a.temp_ptr ? a.temp_ptr[0] : 0.f;
    bool greedy = (temp <= 1e-5f);
    bool do_write = (a.write_logits != 0) || !greedy;
    bool emit_conf = (a._pad & 1) != 0;
    bool shortlist = ((a._pad & 4) != 0) && greedy && !do_write;
    bool cs_prune = ((a._pad & 2) != 0) && greedy && !do_write && !shortlist && (a.rank == 256);
    float cap_ref = a.softcap > 0.f ? a.softcap : 30.f;
    float inv_t = greedy ? 0.f : (1.f / temp);
    uint64_t seed = (!cs_prune && !shortlist && a.rng_ptr) ? a.rng_ptr[0] : 1ULL;
    uint64_t step_salt = seed ^ ((uint64_t)(a.step_idx + 1) * 0x9E3779B97F4A7C15ULL);
    const int32_t* sl_ids = shortlist ? (const int32_t*)a.rng_ptr : nullptr;

    float lat[8] = {0.f};
    if (a.rank == 256) {
        uint4 lu = *(const uint4*)(a.latent + lane * 8);
        const bf16_t* lb = (const bf16_t*)&lu;
#pragma unroll
        for (int j = 0; j < 8; ++j) lat[j] = lf_bf(lb[j]);
    }

    if (cs_prune) {
        if (wid == 0) {
            float lsq = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) lsq = fmaf(lat[j], lat[j], lsq);
            lsq = lf_warp_sum(lsq);
            int32_t v0 = ((const int32_t*)a.rng_ptr)[a.step_idx];
            if (v0 < 0 || v0 >= a.unpadded_vocab) v0 = 0;
            uint2 wu0 = __ldg((const uint2*)(a.fold_weight + (int64_t)v0 * 256 + lane * 8));
            const uint16_t* wp0 = (const uint16_t*)&wu0;
            float d0 = 0.f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t f16x2 = ink2_e4m3x2_to_f16x2(wp0[p]);
                const __half* hp = (const __half*)&f16x2;
                d0 = fmaf(lat[2 * p], __half2float(hp[0]), d0);
                d0 = fmaf(lat[2 * p + 1], __half2float(hp[1]), d0);
            }
            d0 = lf_warp_sum(d0);
            if (lane == 0) {
                s_lat_l2 = sqrtf(lsq);
                s_lb_raw = __ldg(a.base_logits + v0) + lf_bf(__ldg(a.fold_bias + v0)) + d0 * __ldg(a.fold_scale + v0);
            }
        }
        __syncthreads();
    }

    float w_best_v = -INFINITY;
    int32_t w_best_i = INT32_MAX;
    float w_exp_sum = 0.f;
    int v_base = (int)blockIdx.x * 128 + wid * 16;

    int tile_limit = shortlist ? a.vocab_size : a.unpadded_vocab;
    if (a.rank == 256 && v_base + 16 <= tile_limit) {
        float my_base_fb = (lane < 16)
            ? (__ldg(a.base_logits + v_base + lane) + lf_bf(__ldg(a.fold_bias + v_base + lane)))
            : -INFINITY;
        bool skip_tile = false;
        if (cs_prune) {
            const float* row_l2 = (const float*)a.out_logits;
            float my_ub = (lane < 16) ? (my_base_fb + s_lat_l2 * __ldg(row_l2 + v_base + lane)) : -INFINITY;
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                my_ub = fmaxf(my_ub, __shfl_xor_sync(0xffffffffu, my_ub, mask));
            }
            my_ub = __shfl_sync(0xffffffffu, my_ub, 0);
            // Only skip the 4 KiB `fold_weight` load if NO row in this 16-row tile can come within 5 nats of `s_lb_raw`!
            // That preserves 100% bit-exact greedy argmax (`< s_lb_raw`) AND `< 0.2%` softmax denominator accuracy!
            skip_tile = (my_ub < s_lb_raw - 5.0f);
        }

        if (skip_tile) {
            if (emit_conf && lane < 16) {
                float approx_logit = a.softcap > 0.f ? a.softcap * tanhf(my_base_fb / a.softcap) : my_base_fb;
                w_exp_sum = expf(approx_logit - cap_ref);
            }
            if (emit_conf) {
                w_exp_sum = lf_warp_sum(w_exp_sum);
            }
        } else {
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
                int32_t real_id = sl_ids ? __ldg(sl_ids + v) : v;
                if (real_id >= 0 && real_id < a.unpadded_vocab) {
                    float raw = my_base_fb + my_dot * my_wscale;
                    float logit = a.softcap > 0.f ? a.softcap * tanhf(raw / a.softcap) : raw;
                    if (do_write) {
                        a.out_logits[v] = logit;
                    }
                    if (emit_conf) {
                        w_exp_sum = expf(logit - cap_ref);
                    }
                    w_best_v = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)real_id))));
                    w_best_i = real_id;
                }
            }
            if (emit_conf) {
                w_exp_sum = lf_warp_sum(w_exp_sum);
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
        }
    } else {
        for (int r = 0; r < 16; ++r) {
            int v = v_base + r;
            if (v >= a.vocab_size) break;
            int32_t real_id = sl_ids ? __ldg(sl_ids + v) : v;
            if (real_id < 0 || real_id >= a.unpadded_vocab) {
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
                if (emit_conf) {
                    w_exp_sum += expf(logit - cap_ref);
                }
                float sc = greedy ? logit : (logit * inv_t - logf(-logf(ink2_u01(step_salt, (uint64_t)real_id))));
                if (sc > w_best_v || (sc == w_best_v && real_id < w_best_i)) {
                    w_best_v = sc;
                    w_best_i = real_id;
                }
            }
        }
    }

    if (lane == 0) {
        s_val[wid] = w_best_v;
        s_idx[wid] = w_best_i;
        if (emit_conf) s_esum[wid] = w_exp_sum;
    }
    __syncthreads();

    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_idx[lane] : INT32_MAX;
        float es = (emit_conf && lane < 8) ? s_esum[lane] : 0.f;
        if (emit_conf) {
#pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                es += __shfl_xor_sync(0xffffffffu, es, mask);
            }
        }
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
            if (emit_conf) {
                a.part_vals[a.num_parts + blockIdx.x] = es;
            }
        }
    }
    lf_pdl_launch();
}

// Single-warp on-device greedy verdict + state advance for 1-sync `verify(w) -> commit -> draft` CUDA Graphs (`grid = [1, 1, 1], block = [32, 1, 1]`).
LF_KERNEL(ink2_spec_accept_advance, Ink2SpecAcceptArgs) {
    lf_pdl_wait();
    if (threadIdx.x == 0) {
        int32_t* io = a.round_io;
        int bs = a.bs;
        int w = a.width;
        const int32_t* drafts = io + 2;
        const int32_t* preds  = io + 2 + bs;
        int n_acc = 0;
        while (n_acc + 1 < w && preds[n_acc] == drafts[n_acc + 1]) {
            n_acc += 1;
        }
        int emitted = n_acc + 1;
        int32_t next_anchor = preds[n_acc];
        int emit_base = 2 + 3 * bs;
        io[emit_base] = emitted;
        for (int i = 0; i < emitted; ++i) {
            io[emit_base + 1 + i] = preds[i];
        }
        io[emit_base + 1 + bs] = io[1]; // save old_mtp_len before advancing
        io[emit_base + 2 + bs] = n_acc; // save last accepted row idx (emitted - 1) for head_mix!
        io[0] += emitted;               // advance slot.pos
        io[1] += emitted;               // advance slot.mtp_len
        io[2] = next_anchor;            // next round's draft_toks[0] = next_anchor
    }
    lf_pdl_launch();
}

// Fast GPU row gather into compact MTP shortlist tables (`grid = [count, 1, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_mtp_shortlist_gather, Ink2ShortlistGatherArgs) {
    int idx = (int)blockIdx.x;
    lf_pdl_wait();
    if (idx >= a.count) {
        lf_pdl_launch();
        return;
    }
    int dst_slot = a.pairs[idx * 2 + 0];
    int tok_id   = a.pairs[idx * 2 + 1];
    if (threadIdx.x == 0) {
        a.sl_ids[dst_slot] = tok_id;
    }
    if (tok_id < 0 || tok_id >= a.vocab_size) {
        if (threadIdx.x == 0) {
            a.dst_u_scales[dst_slot] = 0.f;
            if (a.dst_f_scales) a.dst_f_scales[dst_slot] = 0.f;
            if (a.dst_f_bias) a.dst_f_bias[dst_slot] = (bf16_t)0;
        }
        lf_pdl_launch();
        return;
    }
    if (threadIdx.x == 0) {
        a.dst_u_scales[dst_slot] = a.src_u_scales[tok_id];
        if (a.dst_f_scales && a.src_f_scales) a.dst_f_scales[dst_slot] = a.src_f_scales[tok_id];
        if (a.dst_f_bias && a.src_f_bias) a.dst_f_bias[dst_slot] = a.src_f_bias[tok_id];
    }
    const uint8_t* su = a.src_u_codes + (int64_t)tok_id * a.hidden;
    uint8_t* du       = a.dst_u_codes + (int64_t)dst_slot * a.hidden;
    if ((a.hidden & 15) == 0) {
        int h16 = a.hidden >> 4;
        for (int i = (int)threadIdx.x; i < h16; i += (int)blockDim.x) {
            ((uint4*)du)[i] = __ldg(((const uint4*)su) + i);
        }
    } else {
        for (int c = (int)threadIdx.x; c < a.hidden; c += (int)blockDim.x) {
            du[c] = su[c];
        }
    }
    if (a.rank > 0 && a.src_f_codes && a.dst_f_codes) {
        const uint8_t* sf = a.src_f_codes + (int64_t)tok_id * a.rank;
        uint8_t* df       = a.dst_f_codes + (int64_t)dst_slot * a.rank;
        for (int c = (int)threadIdx.x; c < a.rank; c += (int)blockDim.x) {
            df[c] = sf[c];
        }
    }
    lf_pdl_launch();
}

LF_DEV void ink2_sort_candidates(float* s_cval, int32_t* s_cidx) {
    const int tid = threadIdx.x;
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                float va = s_cval[tid], vb = s_cval[ixj];
                int32_t ia = s_cidx[tid], ib = s_cidx[ixj];
                bool a_before_b = (va > vb) || (va == vb && ia < ib);
                if (desc != a_before_b) {
                    s_cval[tid] = vb; s_cidx[tid] = ib;
                    s_cval[ixj] = va; s_cidx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

LF_DEV uint64_t ink2_candidate_key(float value, int token) {
    const uint32_t key = lf_f32_mono_key(value == 0.f ? 0.f : value);
    return ((uint64_t)key << 32) | (uint32_t)~token;
}

template<bool Compact>
LF_DEV int32_t ink2_sample_original_id(const uint32_t* ids, int32_t token) {
    if (Compact && ids != nullptr) return (int32_t)ids[token];
    return token;
}

// On-GPU per-row greedy / stochastic (`temperature, top_p, min_p, top_k`) sampler (`grid = [rows, 1, 1], block = [256, 1, 1]`):
// The dense specialization has no metadata loads, reduction, or output mapping.
template<bool Compact>
LF_DEV void ink2_sample_rows_body(const Ink2VocabRedArgs& a) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    __shared__ uint32_t s_hist[256];
    __shared__ float s_cval[256];
    __shared__ int32_t s_cidx[256];
    __shared__ uint32_t s_cnt;
    constexpr int shortlist = 6 * 256;
    __shared__ int32_t s_ids[shortlist];
    __shared__ uint64_t s_prefix;
    __shared__ int s_needed;
    __shared__ bool s_done;
    __shared__ float s_tot_exp;

    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    lf_pdl_wait();
    if (row >= a.rows || a.unpadded_vocab <= 0) {
        lf_pdl_launch();
        return;
    }

    const float* lrow = a.logits + (int64_t)row * a.vocab_size;
    int V = a.unpadded_vocab;
    const uint32_t* original_ids = nullptr;
    if (Compact) {
        const uint32_t* flags = (const uint32_t*)a.part_idxs + (int64_t)row * 64;
        const int unsafe = __syncthreads_or(tid < 64 && flags[tid] != 0);
        if (!unsafe) {
            lrow = a.part_vals + (int64_t)row * 128;
            V = a.num_parts;
            original_ids = (const uint32_t*)(lrow + 64);
        }
    }

    float best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    const int vec4_end = (V & ~3);
    const bool aligned16 = ((((uintptr_t)lrow) & 15u) == 0u);
    if (aligned16) {
        for (int i = tid * 4; i < vec4_end; i += 256 * 4) {
            float4 fv = ((const float4*)(lrow + i))[0];
            if (fv.x > best_v) { best_v = fv.x; best_i = i + 0; }
            if (fv.y > best_v) { best_v = fv.y; best_i = i + 1; }
            if (fv.z > best_v) { best_v = fv.z; best_i = i + 2; }
            if (fv.w > best_v) { best_v = fv.w; best_i = i + 3; }
        }
        for (int i = vec4_end + tid; i < V; i += 256) {
            float v = lrow[i];
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            float v = lrow[i];
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    }
    int32_t greedy_tok = ink2_cta_argmax(best_v, best_i, s_val, s_idx);
    if (greedy_tok < 0) greedy_tok = 0;
    if (tid == 0) s_val[0] = lrow[greedy_tok];
    __syncthreads();
    const float max_l = s_val[0];

    float temp = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    if (a.temp_ptr != nullptr) {
        const float* cfg = a.temp_ptr + row * 4;
        temp  = cfg[0];
        top_p = cfg[1];
        min_p = cfg[2];
        top_k = (int)(cfg[3] + 0.5f);
    }
    if (!(temp > 1e-5f) || top_k == 1 || !(max_l > -1e30f)) {
        if (tid == 0) a.out_tok[row] = ink2_sample_original_id<Compact>(original_ids, greedy_tok);
        lf_pdl_launch();
        return;
    }

    const float inv_temp = 1.f / temp;
    const float min_p_cut = min_p > 0.f ? max_l + logf(min_p) * temp : -INFINITY;
    const int limit = (top_k > 0) ? min(top_k, 256) : 256;

    s_cval[tid] = best_v;
    s_cidx[tid] = best_i;
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    ink2_sort_candidates(s_cval, s_cidx);
    const float floor_l = fmaxf(min_p_cut, s_cval[limit - 1]);
    __syncthreads();
    float my_exp = 0.f;
    for (int i = tid; i < V; i += 256) {
        const float lv = lrow[i];
        if ((top_k <= 0 || top_k > 256) && lv >= min_p_cut)
            my_exp += expf((lv - max_l) * inv_temp);
        if (lv >= floor_l) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < shortlist) s_ids[pos] = i;
        }
    }
    float tot_exp = ink2_block_sum(my_exp, s_val);
    if (tid == 0) s_tot_exp = tot_exp;
    __syncthreads();

    if (s_cnt > 256) {
        const bool compact = s_cnt <= shortlist;
        const int count = compact ? (int)s_cnt : V;
        uint64_t prefix = 0, mask = 0;
        int remaining = limit;
        for (int shift = 56; shift >= 0; shift -= 8) {
            s_hist[tid] = 0;
            __syncthreads();
            for (int j = tid; j < count; j += 256) {
                const int i = compact ? s_ids[j] : j;
                const float lv = lrow[i];
                if (lv < floor_l) continue;
                const uint64_t key = ink2_candidate_key(lv, i);
                if ((key & mask) == prefix)
                    atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                int above = 0;
                for (int b = 255; b >= 0; --b) {
                    const int through = above + (int)s_hist[b];
                    if (through >= remaining) {
                        s_prefix = prefix | (uint64_t(b) << shift);
                        s_needed = remaining - above;
                        s_done = limit - remaining + through <= 256;
                        break;
                    }
                    above = through;
                }
            }
            __syncthreads();
            prefix = s_prefix;
            remaining = s_needed;
            mask |= uint64_t(255) << shift;
            if (s_done) break;
        }
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        for (int j = tid; j < count; j += 256) {
            const int i = compact ? s_ids[j] : j;
            const float lv = lrow[i];
            if (lv >= floor_l && ink2_candidate_key(lv, i) >= prefix) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < 256) {
                    s_cval[pos] = lv;
                    s_cidx[pos] = i;
                }
            }
        }
        __syncthreads();
    } else if (tid < s_cnt) {
        const int i = s_ids[tid];
        s_cval[tid] = lrow[i];
        s_cidx[tid] = i;
    }

    const int n_cand = (int)min(s_cnt, 256u);
    if (tid >= n_cand) {
        s_cval[tid] = -INFINITY;
        s_cidx[tid] = INT32_MAX;
    }
    __syncthreads();
    ink2_sort_candidates(s_cval, s_cidx);

    if (tid == 0) {
        int lim = n_cand;
        if (top_k > 0 && top_k < lim) lim = top_k;
        if (lim <= 0) {
            a.out_tok[row] = ink2_sample_original_id<Compact>(original_ids, greedy_tok);
        } else {
            uint64_t z = (a.rng_ptr != nullptr ? a.rng_ptr[row] : 0x9E3779B97F4A7C15ull) + 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z = z ^ (z >> 31);
            float u01 = (float)((z >> 40) & 0xFFFFFFull) * (1.0f / 16777216.0f);

            float cand_sum = 0.f;
            for (int i = 0; i < lim; ++i) {
                cand_sum += expf((s_cval[i] - max_l) * inv_temp);
            }
            float denom = (top_k > 0 && top_k <= 256) ? cand_sum : fmaxf(cand_sum, s_tot_exp);
            float p_target = (top_p > 0.f && top_p < 1.f) ? (top_p * denom) : denom;

            float kept_sum = 0.f;
            int kept = 0;
            for (int i = 0; i < lim; ++i) {
                kept_sum += expf((s_cval[i] - max_l) * inv_temp);
                kept = i + 1;
                if (kept_sum >= p_target) break;
            }
            float draw = u01 * kept_sum;
            if (draw >= kept_sum) draw = kept_sum * 0.999999f;
            float run = 0.f;
            int32_t picked = s_cidx[0];
            for (int i = 0; i < kept; ++i) {
                run += expf((s_cval[i] - max_l) * inv_temp);
                picked = s_cidx[i];
                if (draw <= run) break;
            }
            a.out_tok[row] = ink2_sample_original_id<Compact>(original_ids,
                (picked >= 0 && picked < V) ? picked : greedy_tok);
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_sample_rows_f32, Ink2VocabRedArgs) {
    ink2_sample_rows_body<false>(a);
}

// Compact TP1 ABI: Ink2VocabRedArgs is unchanged. logits/vocab_size/
// unpadded_vocab still describe FULL logits for GPU-only unsafe-row fallback.
// part_vals = final packet [rows,128] words (64 float values, 64 u32 IDs);
// part_idxs = checked dense-pass flags [rows,64] u32; num_parts = requested k
// (2..64, identical to both selector passes and every row's temp_ptr[3]).
// All other fields retain their dense meanings. Mapping precedes PDL completion
// on EVERY output path; unsafe rows execute the original dense arithmetic.
LF_KERNEL(ink2_sample_rows_compact_f32, Ink2VocabRedArgs) {
    ink2_sample_rows_body<true>(a);
}
