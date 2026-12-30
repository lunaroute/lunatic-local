// Inkling 2 relative-bias + per-token-sink + sigmoid-gate GQA attention (`ink2_gqa_rel_sink_fwd`).
#include "inkling2_common.cuh"

// `cache_is_ring` encoding: 0 = BF16 linear global, 1 = BF16 ring SWA, 2 = FP8 E4M3 linear global (16x K, 32x V).
#define INK2_KV_K_SCALE 16.0f
#define INK2_KV_V_SCALE 32.0f
#define INK2_KV_K_INV   0.0625f
#define INK2_KV_V_INV   0.03125f

LF_DEV void ink2_store_kv_pair(void* k_cache, void* v_cache, int64_t idx, float k_val, float v_val, int cache_mode) {
    if ((cache_mode & 2) != 0) {
        uint8_t kb, vb;
        lf_e4m3x2_from_f32(k_val * INK2_KV_K_SCALE, v_val * INK2_KV_V_SCALE, kb, vb);
        ((uint8_t*)k_cache)[idx] = kb;
        ((uint8_t*)v_cache)[idx] = vb;
    } else {
        ((bf16_t*)k_cache)[idx] = lf_tobf(k_val);
        ((bf16_t*)v_cache)[idx] = lf_tobf(v_val);
    }
}

LF_DEV void ink2_load_fp8x4_f32(const void* base, int64_t idx, float inv_scale, float (&out)[4]) {
    uint32_t packed = *(const uint32_t*)((const uint8_t*)base + idx);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t c = (uint8_t)((packed >> (8 * j)) & 0xFFu);
        out[j] = lf_e4m3_to_f32(c) * inv_scale;
    }
}

LF_DEV uint4 ink2_unpack_fp8x8_to_bf16(uint2 raw, float inv_scale, const uint16_t* lut) {
    uint32_t words[2] = {raw.x, raw.y};
    uint32_t out_u32[4];
#if LF_ARCH >= 800
    __nv_bfloat162 sc2 = __float2bfloat162_rn(inv_scale);
    uint32_t sc_u = *(const uint32_t*)&sc2;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint32_t u = words[w];
        uint32_t b01 = (uint32_t)lut[u & 0xffu] | ((uint32_t)lut[(u >> 8) & 0xffu] << 16);
        uint32_t b23 = (uint32_t)lut[(u >> 16) & 0xffu] | ((uint32_t)lut[(u >> 24) & 0xffu] << 16);
        uint32_t z = 0u;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out_u32[2 * w + 0]) : "r"(b01), "r"(sc_u), "r"(z));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out_u32[2 * w + 1]) : "r"(b23), "r"(sc_u), "r"(z));
    }
#else
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        uint32_t u = words[w];
        float f0 = lf_e4m3_to_f32((uint8_t)(u & 0xFFu)) * inv_scale;
        float f1 = lf_e4m3_to_f32((uint8_t)((u >> 8) & 0xFFu)) * inv_scale;
        float f2 = lf_e4m3_to_f32((uint8_t)((u >> 16) & 0xFFu)) * inv_scale;
        float f3 = lf_e4m3_to_f32((uint8_t)((u >> 24) & 0xFFu)) * inv_scale;
        __nv_bfloat162 b01 = __floats2bfloat162_rn(f0, f1);
        __nv_bfloat162 b23 = __floats2bfloat162_rn(f2, f3);
        out_u32[2 * w + 0] = *(const uint32_t*)&b01;
        out_u32[2 * w + 1] = *(const uint32_t*)&b23;
    }
#endif
    return make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
}

LF_DEV uint4 ink2_load_fp8x8_to_bf16(const void* base, int64_t idx, float inv_scale, const uint16_t* lut) {
    uint2 raw = *(const uint2*)((const uint8_t*)base + idx);
    return ink2_unpack_fp8x8_to_bf16(raw, inv_scale, lut);
}

// Fused attention prep (`grid = [tokens, n_heads + n_kv_heads, 1], block = [128, 1, 1]`):
// - `blockIdx.y < n_heads`: unpacks Q, R, gate, sink from `qpack` and applies Q/Rel L2 clipping + tau scaling.
// - `blockIdx.y >= n_heads`: unpacks/reads K & V, optionally saves verify conv inputs, runs static/dynamic
//   4-tap ShortConvolution, clips K, RMS-norms V, and writes `k_cache` / `v_cache`.
LF_KERNEL(ink2_attn_prep_fused, Ink2AttnPrepArgs) {
    int tok = blockIdx.x;
    int hy = blockIdx.y;
    lf_pdl_wait();
    if (tok >= a.tokens) {
        lf_pdl_launch();
        return;
    }

    __shared__ float s_red[32];
    int hd = a.head_dim;
    int q_dim = a.n_heads * hd;
    int r_dim = a.n_heads * a.d_rel;
    int kv_dim = a.n_kv_heads * hd;
    int q_only = 2 * q_dim + r_dim + a.n_heads;
    int pack_cols = a.has_packed_kv ? (q_only + 2 * kv_dim) : q_only;
    bool is_ragged = ((a._pad & 0x20000) != 0);
    bool seg_mode = ((a._pad & 0x40000) != 0);
    int sub_bs = a._pad & 0xFFFF;
    bool commit_m1 = !seg_mode && !is_ragged && (a.tokens == 1 || sub_bs == 1) && ((a._pad & 0x10000) != 0);
    int b_slot = seg_mode ? 0 : (is_ragged ? a.pos_ptr[tok * 2 + 0] : ((sub_bs > 0) ? (tok / sub_bs) : 0));
    int local_t = seg_mode ? a.pos_ptr[4 + tok] : (is_ragged ? a.pos_ptr[tok * 2 + 1] : ((sub_bs > 0) ? (tok % sub_bs) : tok));
    int base_pos = seg_mode ? a.pos_ptr[0] : (is_ragged ? 0 : (a.pos_ptr ? a.pos_ptr[b_slot] : a.start_pos));

    if (hy < a.n_heads) {
        int qh = hy;
        const bf16_t* prow = a.qpack + (int64_t)tok * pack_cols;
        const bf16_t* q_src = prow + qh * hd;
        const bf16_t* r_src = prow + q_dim + qh * a.d_rel;
        const bf16_t* g_src = prow + q_dim + r_dim + qh * hd;

        float tau = 1.f;
        if (a.log_floor > 0) {
            float ratio = fmaxf((float)(base_pos + local_t + 1) / (float)a.log_floor, 1.f);
            tau = 1.f + a.log_alpha * logf(ratio);
        }

        int64_t qi = ((int64_t)tok * a.n_heads + qh) * hd;
        int64_t ri = ((int64_t)tok * a.n_heads + qh) * a.d_rel;
        const bf16_t* qs = a.q_scale ? a.q_scale + (int64_t)qh * hd : nullptr;
        const bf16_t* rs = a.rel_scale ? a.rel_scale + (int64_t)qh * a.d_rel : nullptr;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            a.gate_out[qi + d] = g_src[d];
        }
        if (threadIdx.x == 0) {
            a.sink_out[(int64_t)tok * a.n_heads + qh] = prow[2 * q_dim + r_dim + qh];
        }

        ink2_clip_head<false>(q_src, qs, a.q_clipped + qi, hd, a.qk_clip, a.clip_eps, tau, s_red);
        if (a.d_rel <= 32) {
            if (threadIdx.x < 32) {
                ink2_clip_head<true>(r_src, rs, a.r_clipped + ri, a.d_rel, a.rel_clip, a.clip_eps, tau, s_red);
            }
        } else {
            ink2_clip_head<false>(r_src, rs, a.r_clipped + ri, a.d_rel, a.rel_clip, a.clip_eps, tau, s_red);
        }
        lf_pdl_launch();
        return;
    }

    int kh = hy - a.n_heads;
    if (kh >= a.n_kv_heads) {
        lf_pdl_launch();
        return;
    }

    int hist = a.kernel - 1;
    float sconv_scale = a.is_dynamic
        ? rsqrtf((float)(2 * a.kernel + 1))
        : rsqrtf((float)(a.kernel + 1));
    bool inline_dyn = a.is_dynamic && (a.k_dyn_w == nullptr);
    int dyn_cols = a.n_kv_heads * a.kernel;
    int kv_in_stride = inline_dyn ? (kv_dim + dyn_cols) : kv_dim;

    auto read_kv = [&](int t_row, int d, bool is_v) -> bf16_t {
        int c = kh * hd + d;
        if (a.has_packed_kv) {
            int off = is_v ? (q_only + kv_dim + c) : (q_only + c);
            return a.qpack[(int64_t)t_row * pack_cols + off];
        } else {
            const bf16_t* base = is_v ? a.v_in : a.k_in;
            return base[(int64_t)t_row * kv_in_stride + c];
        }
    };

    float k_sq = 0.f, v_sq = 0.f;
    float kc_reg = 0.f, vc_reg = 0.f;
    if (hd <= 128 && blockDim.x == 128) {
        int d = threadIdx.x;
        const bf16_t* kcc = is_ragged ? nullptr : ((sub_bs > 0) ? ((const bf16_t* const*)a.k_conv_cache)[b_slot] : a.k_conv_cache);
        const bf16_t* vcc = is_ragged ? nullptr : ((sub_bs > 0) ? ((const bf16_t* const*)a.v_conv_cache)[b_slot] : a.v_conv_cache);
        bf16_t* kc_dst = (is_ragged || sub_bs > 0) ? ((bf16_t* const*)a.k_cache)[b_slot] : a.k_cache;
        bf16_t* vc_dst = (is_ragged || sub_bs > 0) ? ((bf16_t* const*)a.v_cache)[b_slot] : a.v_cache;
        bf16_t k_cur_save = (bf16_t)0, v_cur_save = (bf16_t)0;
        if (d < hd) {
            int c = kh * hd + d;
            bf16_t k_cur_bf = read_kv(tok, d, false);
            bf16_t v_cur_bf = read_kv(tok, d, true);
            k_cur_save = k_cur_bf;
            v_cur_save = v_cur_bf;
            if (a.save_k) a.save_k[(int64_t)tok * kv_dim + c] = k_cur_bf;
            if (a.save_v) a.save_v[(int64_t)tok * kv_dim + c] = v_cur_bf;

            float k_acc = 0.f, v_acc = 0.f;
            if (a.is_dynamic) {
                for (int lag = 0; lag < a.kernel; ++lag) {
                    float kv = (local_t >= lag)
                        ? lf_bf(read_kv(tok - lag, d, false))
                        : (kcc ? lf_bf(kcc[(int64_t)(hist + local_t - lag) * kv_dim + c]) : 0.f);
                    float vv = (local_t >= lag)
                        ? lf_bf(read_kv(tok - lag, d, true))
                        : (vcc ? lf_bf(vcc[(int64_t)(hist + local_t - lag) * kv_dim + c]) : 0.f);
                    bf16_t kdw = inline_dyn
                        ? a.k_in[(int64_t)tok * kv_in_stride + kv_dim + kh * a.kernel + lag]
                        : a.k_dyn_w[((int64_t)tok * a.n_kv_heads + kh) * a.kernel + lag];
                    bf16_t vdw = inline_dyn
                        ? a.v_in[(int64_t)tok * kv_in_stride + kv_dim + kh * a.kernel + lag]
                        : a.v_dyn_w[((int64_t)tok * a.n_kv_heads + kh) * a.kernel + lag];
                    float kw = lf_bf(a.k_sconv_w[(int64_t)lag * kv_dim + c]) + lf_bf(kdw);
                    float vw = lf_bf(a.v_sconv_w[(int64_t)lag * kv_dim + c]) + lf_bf(vdw);
                    k_acc = fmaf(kv, kw, k_acc);
                    v_acc = fmaf(vv, vw, v_acc);
                }
            } else {
                for (int tap = 0; tap < a.kernel; ++tap) {
                    int lag = a.kernel - 1 - tap;
                    float kv = (local_t >= lag)
                        ? lf_bf(read_kv(tok - lag, d, false))
                        : (kcc ? lf_bf(kcc[(int64_t)(hist + local_t - lag) * kv_dim + c]) : 0.f);
                    float vv = (local_t >= lag)
                        ? lf_bf(read_kv(tok - lag, d, true))
                        : (vcc ? lf_bf(vcc[(int64_t)(hist + local_t - lag) * kv_dim + c]) : 0.f);
                    float kw = lf_bf(a.k_sconv_w[(int64_t)c * a.kernel + tap]);
                    float vw = lf_bf(a.v_sconv_w[(int64_t)c * a.kernel + tap]);
                    k_acc = fmaf(kv, kw, k_acc);
                    v_acc = fmaf(vv, vw, v_acc);
                }
            }
            kc_reg = lf_rbf((k_acc + lf_bf(k_cur_bf)) * sconv_scale);
            vc_reg = lf_rbf((v_acc + lf_bf(v_cur_bf)) * sconv_scale);
            k_sq = kc_reg * kc_reg;
            v_sq = vc_reg * vc_reg;
        }
        k_sq = ink2_block_sum(k_sq, s_red);
        v_sq = ink2_block_sum(v_sq, s_red);
        if (d < hd) {
            float k_fac = fminf(1.f, a.qk_clip / ((k_sq > 0.f ? sqrtf(k_sq) : 0.f) + a.clip_eps));
            float v_rstd = rsqrtf(v_sq / (float)hd + a.rms_eps);
            int q_pos = seg_mode ? (base_pos + tok) : (base_pos + local_t);
            int slot = ((a.cache_is_ring & 1) != 0) ? (q_pos % a.cache_cap) : q_pos;
            int64_t kv_idx = (int64_t)slot * kv_dim + kh * hd + d;
            ink2_store_kv_pair(kc_dst, vc_dst, kv_idx, kc_reg * k_fac, vc_reg * v_rstd, a.cache_is_ring);
            if (commit_m1 && hist > 0 && kcc && vcc) {
                int c = kh * hd + d;
                bf16_t* kcw = (bf16_t*)kcc;
                bf16_t* vcw = (bf16_t*)vcc;
                for (int s = 0; s < hist - 1; ++s) {
                    kcw[(int64_t)s * kv_dim + c] = kcw[(int64_t)(s + 1) * kv_dim + c];
                    vcw[(int64_t)s * kv_dim + c] = vcw[(int64_t)(s + 1) * kv_dim + c];
                }
                kcw[(int64_t)(hist - 1) * kv_dim + c] = k_cur_save;
                vcw[(int64_t)(hist - 1) * kv_dim + c] = v_cur_save;
            }
        }
    }
    lf_pdl_launch();
}

// Write clipped K and RMS-normed V for `[start_pos .. start_pos + tokens)` into `k_cache`/`v_cache`
// (`grid = [tokens, n_kv_heads, 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_kv_write_clip_norm, Ink2GqaArgs) {
    int tok = blockIdx.x;
    int kh = blockIdx.y;
    if (tok >= a.tokens || kh >= a.n_kv_heads) return;

    __shared__ float s_red[32];
    int hd = a.head_dim;
    int kv_dim = a.n_kv_heads * hd;
    int base_pos = a.pos_ptr ? a.pos_ptr[0] : a.start_pos;
    int q_pos = base_pos + tok;

    const bf16_t* kc_in = a.k_conv + ((int64_t)tok * a.n_kv_heads + kh) * hd;
    const bf16_t* vc_in = a.v_conv + ((int64_t)tok * a.n_kv_heads + kh) * hd;
    float k_sq = 0.f, v_sq = 0.f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float kv = lf_bf(kc_in[d]);
        float vv = lf_bf(vc_in[d]);
        k_sq += kv * kv;
        v_sq += vv * vv;
    }
    k_sq = ink2_block_sum(k_sq, s_red);
    v_sq = ink2_block_sum(v_sq, s_red);
    float k_fac = fminf(1.f, a.qk_clip / ((k_sq > 0.f ? sqrtf(k_sq) : 0.f) + 1e-6f));
    float v_rstd = rsqrtf(v_sq / (float)hd + a.rms_eps);
    int slot = ((a.cache_is_ring & 1) != 0) ? (q_pos % a.cache_cap) : q_pos;
    int64_t base_idx = (int64_t)slot * kv_dim + kh * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        ink2_store_kv_pair(a.k_cache, a.v_cache, base_idx + d, lf_bf(kc_in[d]) * k_fac, lf_bf(vc_in[d]) * v_rstd, a.cache_is_ring);
    }
}

LF_KERNEL(ink2_gqa_rel_sink_fwd, Ink2GqaArgs) {
    int tok = blockIdx.x;
    int head = blockIdx.y;
    lf_pdl_wait();
    if (tok >= a.tokens || head >= a.n_heads) {
        lf_pdl_launch();
        return;
    }

    int hd = a.head_dim;
    int kv_dim = a.n_kv_heads * hd;
    int group = a.n_heads / a.n_kv_heads;
    int kh = head / group;
    bool ragged_simt = (a._pad == -2);
    bool batched_simt = (a._pad >= 100);
    int sub_bs = batched_simt ? (a._pad - 100) : 0;
    int b_slot = ragged_simt ? a.pos_ptr[tok * 2 + 0] : (batched_simt ? (tok / sub_bs) : 0);
    int local_t = ragged_simt ? a.pos_ptr[tok * 2 + 1] : (batched_simt ? (tok % sub_bs) : tok);
    int base_pos = ragged_simt ? 0 : (a.pos_ptr ? a.pos_ptr[b_slot] : a.start_pos);
    int q_pos = base_pos + local_t;
    bf16_t* k_cache_ptr = (ragged_simt || batched_simt) ? ((bf16_t* const*)a.k_cache)[b_slot] : a.k_cache;
    bf16_t* v_cache_ptr = (ragged_simt || batched_simt) ? ((bf16_t* const*)a.v_cache)[b_slot] : a.v_cache;

    // Fast 8-warp zero-barrier online-softmax path when KV is pre-written (`a._pad == 1`, `-2`, or `>= 100`) and `hd == 128`.
    if ((a._pad == 1 || batched_simt || ragged_simt) && hd == 128 && a.d_rel <= 32 && a.rel_extent <= 1024 && (blockDim.x & 31) == 0 && blockDim.x >= 32 && blockDim.x <= 256) {
        __shared__ float s_r[32];
        __shared__ float s_rel[1024];
        __shared__ float s_wm[8];
        __shared__ float s_wl[8];
        __shared__ float s_wa[8][128];

        const bf16_t* r_in = a.r_clipped + ((int64_t)tok * a.n_heads + head) * a.d_rel;
        if (threadIdx.x < a.d_rel) {
            s_r[threadIdx.x] = lf_bf(r_in[threadIdx.x]);
        }
        __syncthreads();

        int k_min = a.is_local ? max(0, q_pos + 1 - a.sliding_window) : 0;
        int max_dist = min(a.rel_extent, q_pos - k_min + 1);
        for (int dist = threadIdx.x; dist < max_dist; dist += blockDim.x) {
            float acc_r = 0.f;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                if (d < a.d_rel) {
                    acc_r += s_r[d] * lf_bf(__ldg(a.rel_proj + (int64_t)d * a.rel_extent + dist));
                }
            }
            s_rel[dist] = lf_rbf(acc_r);
        }
        __syncthreads();

        int lane = threadIdx.x & 31;
        int wid = threadIdx.x >> 5;
        int nwarps = blockDim.x >> 5;
        int d4 = lane * 4;
        const bf16_t* q_in = a.q_clipped + ((int64_t)tok * a.n_heads + head) * 128;
        uint2 q_u2 = *(const uint2*)(q_in + d4);
        const bf16_t* qb = (const bf16_t*)&q_u2;
        float q0 = lf_bf(qb[0]), q1 = lf_bf(qb[1]), q2 = lf_bf(qb[2]), q3 = lf_bf(qb[3]);

        float sm_scale = rsqrtf(128.f);
        float m_w = -FLT_MAX;
        float l_w = 0.f;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

#pragma unroll 4
        for (int kp = k_min + wid; kp <= q_pos; kp += nwarps) {
            int slot = kp;
            if (((a.cache_is_ring & 1) != 0) && slot >= a.cache_cap) {
                slot %= a.cache_cap;
            }
            int64_t kv_off = (int64_t)slot * kv_dim + kh * 128 + d4;
            float kf[4], vf[4];
            if ((a.cache_is_ring & 2) != 0) {
                ink2_load_fp8x4_f32(k_cache_ptr, kv_off, INK2_KV_K_INV, kf);
                ink2_load_fp8x4_f32(v_cache_ptr, kv_off, INK2_KV_V_INV, vf);
            } else {
                uint2 k_u2 = *(const uint2*)(k_cache_ptr + kv_off);
                uint2 v_u2 = *(const uint2*)(v_cache_ptr + kv_off);
                const bf16_t* kb = (const bf16_t*)&k_u2;
                const bf16_t* vb = (const bf16_t*)&v_u2;
                kf[0] = lf_bf(kb[0]); kf[1] = lf_bf(kb[1]); kf[2] = lf_bf(kb[2]); kf[3] = lf_bf(kb[3]);
                vf[0] = lf_bf(vb[0]); vf[1] = lf_bf(vb[1]); vf[2] = lf_bf(vb[2]); vf[3] = lf_bf(vb[3]);
            }

            float dot = lf_warp_sum(
                q0 * kf[0] + q1 * kf[1] + q2 * kf[2] + q3 * kf[3]
            );
            int dist = q_pos - kp;
            float rb = (dist < a.rel_extent) ? s_rel[dist] : 0.f;
            float s = dot * sm_scale + rb;
            float m_new = fmaxf(m_w, s);
            float alpha = (m_w == -FLT_MAX) ? 0.f : expf(m_w - m_new);
            float beta = expf(s - m_new);
            l_w = l_w * alpha + beta;
            m_w = m_new;
            a0 = a0 * alpha + beta * vf[0];
            a1 = a1 * alpha + beta * vf[1];
            a2 = a2 * alpha + beta * vf[2];
            a3 = a3 * alpha + beta * vf[3];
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
            float lse = m_tot + logf(l_tot);
            float sink = lf_bf(a.sink_raw[(int64_t)tok * a.n_heads + head]);
            float sink_sig = 1.f / (1.f + expf(-(lse - sink)));
            float inv_l = sink_sig / l_tot;
            const bf16_t* g_in = a.gate_raw + ((int64_t)tok * a.n_heads + head) * 128 + d4;
            bf16_t* y_out = a.out + ((int64_t)tok * a.n_heads + head) * 128 + d4;
            float vals[4] = {o0, o1, o2, o3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float g_sig = 1.f / (1.f + expf(-lf_bf(g_in[j])));
                y_out[j] = lf_tobf(vals[j] * g_sig * inv_l);
            }
        }
        lf_pdl_launch();
        return;
    }

    __shared__ float s_red[32];
    __shared__ float s_q[128];
    __shared__ float s_r[32];
    __shared__ float s_acc[128];

    // 1. Write clipped K and RMS-normed V into k_cache / v_cache once per (tok, kh) when not pre-written (`a._pad == 0`).
    if (a._pad == 0 && head == kh * group) {
        const bf16_t* kc_in = a.k_conv + ((int64_t)tok * a.n_kv_heads + kh) * hd;
        const bf16_t* vc_in = a.v_conv + ((int64_t)tok * a.n_kv_heads + kh) * hd;
        float k_sq = 0.f, v_sq = 0.f;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            float kv = lf_bf(kc_in[d]);
            float vv = lf_bf(vc_in[d]);
            k_sq += kv * kv;
            v_sq += vv * vv;
        }
        k_sq = ink2_block_sum(k_sq, s_red);
        __syncthreads();
        v_sq = ink2_block_sum(v_sq, s_red);
        float k_fac = fminf(1.f, a.qk_clip / ((k_sq > 0.f ? sqrtf(k_sq) : 0.f) + 1e-6f));
        float v_rstd = rsqrtf(v_sq / (float)hd + a.rms_eps);
        int slot = a.cache_is_ring ? (q_pos % a.cache_cap) : q_pos;
        bf16_t* kc_out = a.k_cache + (int64_t)slot * kv_dim + kh * hd;
        bf16_t* vc_out = a.v_cache + (int64_t)slot * kv_dim + kh * hd;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            kc_out[d] = lf_tobf(lf_bf(kc_in[d]) * k_fac);
            vc_out[d] = lf_tobf(lf_bf(vc_in[d]) * v_rstd);
        }
        __syncthreads();
    }

    // 2. Load q_h and r_h into shared memory
    const bf16_t* q_in = a.q_clipped + ((int64_t)tok * a.n_heads + head) * hd;
    const bf16_t* r_in = a.r_clipped + ((int64_t)tok * a.n_heads + head) * a.d_rel;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        s_q[d] = lf_bf(q_in[d]);
        s_acc[d] = 0.f;
    }
    for (int d = threadIdx.x; d < a.d_rel; d += blockDim.x) {
        s_r[d] = lf_bf(r_in[d]);
    }
    __syncthreads();

    int k_min = a.is_local ? max(0, q_pos + 1 - a.sliding_window) : 0;
    float sm_scale = rsqrtf((float)hd);
    float m_run = -FLT_MAX;
    float l_run = 0.f;

    // Online-softmax loop across k_min ..= q_pos (one CTA of 128 threads computes 128-dim dot per key,
    // avoiding cross-CTA barriers on current-step keys `kp >= start_pos` by normalizing current-step K/V inline)
    for (int kp = k_min; kp <= q_pos; ++kp) {
        float k_val = 0.f;
        float v_val = 0.f;
        if (a._pad != 0 || kp < base_pos) {
            int slot = ((a.cache_is_ring & 1) != 0) ? (kp % a.cache_cap) : kp;
            int64_t base_idx = (int64_t)slot * kv_dim + kh * hd;
            if (threadIdx.x < hd) {
                if ((a.cache_is_ring & 2) != 0) {
                    k_val = lf_e4m3_to_f32(((const uint8_t*)k_cache_ptr)[base_idx + threadIdx.x]) * INK2_KV_K_INV;
                    v_val = lf_e4m3_to_f32(((const uint8_t*)v_cache_ptr)[base_idx + threadIdx.x]) * INK2_KV_V_INV;
                } else {
                    k_val = lf_bf(k_cache_ptr[base_idx + threadIdx.x]);
                    v_val = lf_bf(v_cache_ptr[base_idx + threadIdx.x]);
                }
            }
        } else {
            int st = kp - base_pos;
            const bf16_t* kc_in = a.k_conv + ((int64_t)st * a.n_kv_heads + kh) * hd;
            const bf16_t* vc_in = a.v_conv + ((int64_t)st * a.n_kv_heads + kh) * hd;
            float kv_raw = threadIdx.x < hd ? lf_bf(kc_in[threadIdx.x]) : 0.f;
            float vv_raw = threadIdx.x < hd ? lf_bf(vc_in[threadIdx.x]) : 0.f;
            float k_sq = ink2_block_sum(kv_raw * kv_raw, s_red);
            __syncthreads();
            float v_sq = ink2_block_sum(vv_raw * vv_raw, s_red);
            float k_fac = fminf(1.f, a.qk_clip / ((k_sq > 0.f ? sqrtf(k_sq) : 0.f) + 1e-6f));
            float v_rstd = rsqrtf(v_sq / (float)hd + a.rms_eps);
            k_val = lf_rbf(kv_raw * k_fac);
            v_val = lf_rbf(vv_raw * v_rstd);
        }

        float prod = (threadIdx.x < hd) ? (s_q[threadIdx.x] * k_val) : 0.f;
        float dot = ink2_block_sum(prod, s_red);
        int dist = q_pos - kp;
        float rb = 0.f;
        if (dist < a.rel_extent) {
            float rp_part = (threadIdx.x < a.d_rel)
                ? (s_r[threadIdx.x] * lf_bf(a.rel_proj[(int64_t)threadIdx.x * a.rel_extent + dist]))
                : 0.f;
            __syncthreads();
            rb = lf_rbf(ink2_block_sum(rp_part, s_red));
        }
        float s = dot * sm_scale + rb;
        float m_new = fmaxf(m_run, s);
        float alpha = (m_run == -FLT_MAX) ? 0.f : expf(m_run - m_new);
        float beta = expf(s - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        if (threadIdx.x < hd) {
            s_acc[threadIdx.x] = s_acc[threadIdx.x] * alpha + beta * v_val;
        }
        __syncthreads();
    }

    float lse = m_run + logf(l_run);
    float sink = lf_bf(a.sink_raw[(int64_t)tok * a.n_heads + head]);
    float sink_sig = 1.f / (1.f + expf(-(lse - sink)));
    const bf16_t* g_in = a.gate_raw + ((int64_t)tok * a.n_heads + head) * hd;
    bf16_t* y_out = a.out + ((int64_t)tok * a.n_heads + head) * hd;
    if (threadIdx.x < hd) {
        float avg = s_acc[threadIdx.x] / l_run;
        float g_sig = 1.f / (1.f + expf(-lf_bf(g_in[threadIdx.x])));
        y_out[threadIdx.x] = lf_tobf(avg * g_sig * sink_sig);
    }
}

// ---------------- Tensor-Core Prefill FlashAttention & GQA-3 Split-KV Decode ----------------

#define INK2_FA_KT 32
#define INK2_FA_LD 136

LF_DEV uint32_t ink2_pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t*)&v;
}

LF_DEV void ink2_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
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

LF_DEV void ink2_ldsm4_k(uint32_t (&r)[4], const bf16_t (&kt)[INK2_FA_KT][INK2_FA_LD], int key_base, int dim_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = &kt[key_base + (lm >> 1) * 8 + lr][dim_base + (lm & 1) * 8];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    r[0] = *(const uint32_t*)&kt[key_base + g][dim_base + 2 * t];
    r[1] = *(const uint32_t*)&kt[key_base + g][dim_base + 8 + 2 * t];
    r[2] = *(const uint32_t*)&kt[key_base + 8 + g][dim_base + 2 * t];
    r[3] = *(const uint32_t*)&kt[key_base + 8 + g][dim_base + 8 + 2 * t];
#endif
}

LF_DEV void ink2_ldsm4_vt(uint32_t (&r)[4], const bf16_t (&vt)[INK2_FA_KT][INK2_FA_LD], int key_base, int dim_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = &vt[key_base + (lm & 1) * 8 + lr][dim_base + (lm >> 1) * 8];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    r[0] = ink2_pack_bf16x2(lf_bf(vt[key_base + 2 * t][dim_base + g]), lf_bf(vt[key_base + 2 * t + 1][dim_base + g]));
    r[1] = ink2_pack_bf16x2(lf_bf(vt[key_base + 8 + 2 * t][dim_base + g]), lf_bf(vt[key_base + 8 + 2 * t + 1][dim_base + g]));
    r[2] = ink2_pack_bf16x2(lf_bf(vt[key_base + 2 * t][dim_base + 8 + g]), lf_bf(vt[key_base + 2 * t + 1][dim_base + 8 + g]));
    r[3] = ink2_pack_bf16x2(lf_bf(vt[key_base + 8 + 2 * t][dim_base + 8 + g]), lf_bf(vt[key_base + 8 + 2 * t + 1][dim_base + 8 + g]));
#endif
}

LF_DEV float ink2_dot16_rp(const uint4 (&rq)[2], const uint4 (&rp)[2], int d_rel) {
    const bf16_t* q0 = (const bf16_t*)&rq[0];
    const bf16_t* q1 = (const bf16_t*)&rq[1];
    const bf16_t* p0 = (const bf16_t*)&rp[0];
    const bf16_t* p1 = (const bf16_t*)&rp[1];
    float acc = 0.f;
    if (d_rel == 16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(q0[j]), lf_bf(p0[j]), acc);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(q1[j]), lf_bf(p1[j]), acc);
    } else {
        // Constant-indexed (unrolled) predicate form: a runtime-bounded loop over `q0[j]`/`p0[j]`
        // forces both `uint4` pairs into local memory (STACK:96), costing every tile.
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j < d_rel) acc = fmaf(lf_bf(q0[j]), lf_bf(p0[j]), acc);
#pragma unroll
        for (int j = 0; j < 8; ++j) if (8 + j < d_rel) acc = fmaf(lf_bf(q1[j]), lf_bf(p1[j]), acc);
    }
    return lf_rbf(acc);
}

LF_DEV uint32_t ink2_pack_e4m3x4(float v0, float v1, float v2, float v3) {
    uint8_t b0, b1, b2, b3;
    lf_e4m3x2_from_f32(v0, v1, b0, b1);
    lf_e4m3x2_from_f32(v2, v3, b2, b3);
    return (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
}

// Single-pass BF16 Tensor-Core FlashAttention-2:
// - `blockDim.x == 384` (`3:1` GQA shared-KV): `grid = [ceil(tokens/64), n_kv_heads, 1]`, 12 warps = 4 Q-subtiles × 3 Q-heads sharing `s_k`/`s_v`/`s_rp4`!
// - `blockDim.x == 128` (generic GQA): `grid = [ceil(tokens/64), n_heads, 1]`, 4 warps × 16 queries of 1 Q-head.
extern "C" __global__ __launch_bounds__(384) void ink2_gqa_prefill_tc(const __grid_constant__ Ink2GqaArgs a) {
    const bool seg_mode = ((a._pad & 0x80000) != 0);
    const bool fast_pf = !seg_mode && ((a._pad & 0x40000) != 0);
    int seg_off = 0;
    int seg_len = a.tokens;
    if (seg_mode) {
        int stab = a.pos_ptr[1];
        int s = (int)blockIdx.z;
        seg_off = a.pos_ptr[stab + 2 * s];
        seg_len = a.pos_ptr[stab + 2 * s + 1];
    }
    int bx = (int)blockIdx.x;
    int by = (int)blockIdx.y;
    if (fast_pf) {
        int lin = by * (int)gridDim.x + bx;
        if (gridDim.y == 4) {
            by = lin & 3;
            bx = (int)gridDim.x - 1 - (lin >> 2);
        } else if (gridDim.y == 8) {
            by = lin & 7;
            bx = (int)gridDim.x - 1 - (lin >> 3);
        } else {
            int ny = (int)gridDim.y;
            by = lin % ny;
            bx = (int)gridDim.x - 1 - (lin / ny);
        }
    }
    int q_tile0 = bx * 64;
    int group = a.n_heads / a.n_kv_heads;
    bool gqa3 = (blockDim.x == 384) && (group == 3);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int kh = gqa3 ? by : (by / group);
    int head = gqa3 ? (kh * 3 + (wid % 3)) : by;
    int q_sub = gqa3 ? (wid / 3) : wid;
    lf_pdl_wait();
    if (q_tile0 >= seg_len || kh >= a.n_kv_heads || head >= a.n_heads || a.head_dim != 128 || a.d_rel > 16) {
        lf_pdl_launch();
        return;
    }

    __shared__ __align__(128) bf16_t s_k[2][INK2_FA_KT][INK2_FA_LD];
    __shared__ __align__(128) bf16_t s_v[2][INK2_FA_KT][INK2_FA_LD];
    __shared__ __align__(16) uint4 s_rp4[96][2];
    __shared__ __align__(16) uint16_t s_e4m3_lut[256];
    const bool is_ring = ((a.cache_is_ring & 1) != 0);
    const bool kv_fp8 = ((a.cache_is_ring & 2) != 0);
    if (kv_fp8 || !fast_pf) {
        for (int li = (int)threadIdx.x; li < 256; li += (int)blockDim.x) {
            s_e4m3_lut[li] = (uint16_t)(lf_e4m3x2_to_bf16x2_u32((uint16_t)li) & 0xffffu);
        }
        __syncthreads();
    }

    int kv_dim = a.n_kv_heads * 128;
    int base_pos = a.pos_ptr ? a.pos_ptr[0] : a.start_pos;

    int qa = q_tile0 + q_sub * 16 + g;
    int qb = qa + 8;

    uint32_t qf[8][4];
    auto ldq = [&](int qi, int d) -> uint32_t {
        if (qi >= seg_len) return 0u;
        return *(const uint32_t*)(a.q_clipped + ((int64_t)(seg_off + qi) * a.n_heads + head) * 128 + d);
    };
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        qf[ks][0] = ldq(qa, 16 * ks + 2 * t);
        qf[ks][1] = ldq(qb, 16 * ks + 2 * t);
        qf[ks][2] = ldq(qa, 16 * ks + 2 * t + 8);
        qf[ks][3] = ldq(qb, 16 * ks + 2 * t + 8);
    }

    auto load_rq = [&](int qi, uint4 (&dst)[2]) {
        if (qi >= seg_len) return;
        const bf16_t* rr = a.r_clipped + ((int64_t)(seg_off + qi) * a.n_heads + head) * a.d_rel;
        if (a.d_rel == 16) {
            dst[0] = __ldg((const uint4*)rr);
            dst[1] = __ldg((const uint4*)rr + 1);
        } else {
            uint32_t w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                if (d < a.d_rel) w[d >> 1] |= (uint32_t)(*(const uint16_t*)(rr + d)) << (16 * (d & 1));
            }
            dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
            dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        }
    };

    int q_max_tok = min(seg_len - 1, q_tile0 + 63);
    int q_pos_min = base_pos + q_tile0;
    int q_pos_max = base_pos + q_max_tok;
    int k_lo = a.is_local ? max(0, q_pos_min + 1 - a.sliding_window) : 0;
    int k_hi = q_pos_max;
    float sm_scale = rsqrtf(128.f);

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    const int n_tiles = (k_hi >= k_lo) ? ((k_hi - k_lo) / INK2_FA_KT + 1) : 0;
#if LF_ARCH >= 800
    const bool use_async_kv = !kv_fp8 || fast_pf;
#else
    const bool use_async_kv = false;
#endif

    auto stage_kv = [&](int st, int k_base) {
#if LF_ARCH >= 800
        if (kv_fp8 && fast_pf) {
            for (int j = (int)threadIdx.x; j < 256; j += (int)blockDim.x) {
                int kr = j >> 3;
                int c16 = (j & 7) * 16;
                int kp = k_base + kr;
                uint32_t sk_a = (uint32_t)__cvta_generic_to_shared(&s_k[st][kr][64 + (c16 >> 1)]);
                uint32_t sv_a = (uint32_t)__cvta_generic_to_shared(&s_v[st][kr][64 + (c16 >> 1)]);
                if (kp <= k_hi) {
                    int slot = is_ring ? (kp % a.cache_cap) : kp;
                    int64_t off = (int64_t)slot * kv_dim + kh * 128 + c16;
                    const void* gk = (const uint8_t*)a.k_cache + off;
                    const void* gv = (const uint8_t*)a.v_cache + off;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sk_a), "l"(gk));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sv_a), "l"(gv));
                } else {
                    *(uint4*)&s_k[st][kr][64 + (c16 >> 1)] = make_uint4(0, 0, 0, 0);
                    *(uint4*)&s_v[st][kr][64 + (c16 >> 1)] = make_uint4(0, 0, 0, 0);
                }
            }
            asm volatile("cp.async.commit_group;\n");
            return;
        }
#endif
        for (int i = (int)threadIdx.x; i < 512; i += (int)blockDim.x) {
            int kr = i >> 4;
            int c8 = (i & 15) * 8;
            int kp = k_base + kr;
            if (kv_fp8) {
                if (kp <= k_hi) {
                    int kp_phys = (seg_mode && kp >= base_pos) ? (base_pos + seg_off + (kp - base_pos)) : kp;
                    int slot = is_ring ? (kp_phys % a.cache_cap) : kp_phys;
                    int64_t off = (int64_t)slot * kv_dim + kh * 128 + c8;
                    *(uint4*)&s_k[st][kr][c8] = ink2_load_fp8x8_to_bf16(a.k_cache, off, INK2_KV_K_INV, s_e4m3_lut);
                    *(uint4*)&s_v[st][kr][c8] = ink2_load_fp8x8_to_bf16(a.v_cache, off, INK2_KV_V_INV, s_e4m3_lut);
                } else {
                    *(uint4*)&s_k[st][kr][c8] = make_uint4(0, 0, 0, 0);
                    *(uint4*)&s_v[st][kr][c8] = make_uint4(0, 0, 0, 0);
                }
            } else {
#if LF_ARCH >= 800
                uint32_t sk_a = (uint32_t)__cvta_generic_to_shared(&s_k[st][kr][c8]);
                uint32_t sv_a = (uint32_t)__cvta_generic_to_shared(&s_v[st][kr][c8]);
                if (kp <= k_hi) {
                    int kp_phys = (seg_mode && kp >= base_pos) ? (base_pos + seg_off + (kp - base_pos)) : kp;
                    int slot = is_ring ? (kp_phys % a.cache_cap) : kp_phys;
                    int64_t off = (int64_t)slot * kv_dim + kh * 128 + c8;
                    const void* gk = a.k_cache + off;
                    const void* gv = a.v_cache + off;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sk_a), "l"(gk));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sv_a), "l"(gv));
                } else {
                    *(uint4*)&s_k[st][kr][c8] = make_uint4(0, 0, 0, 0);
                    *(uint4*)&s_v[st][kr][c8] = make_uint4(0, 0, 0, 0);
                }
#else
                if (kp <= k_hi) {
                    int kp_phys = (seg_mode && kp >= base_pos) ? (base_pos + seg_off + (kp - base_pos)) : kp;
                    int slot = is_ring ? (kp_phys % a.cache_cap) : kp_phys;
                    int64_t off = (int64_t)slot * kv_dim + kh * 128 + c8;
                    *(uint4*)&s_k[st][kr][c8] = __ldg((const uint4*)(a.k_cache + off));
                    *(uint4*)&s_v[st][kr][c8] = __ldg((const uint4*)(a.v_cache + off));
                } else {
                    *(uint4*)&s_k[st][kr][c8] = make_uint4(0, 0, 0, 0);
                    *(uint4*)&s_v[st][kr][c8] = make_uint4(0, 0, 0, 0);
                }
#endif
            }
        }
#if LF_ARCH >= 800
        if (!kv_fp8) {
            asm volatile("cp.async.commit_group;\n");
        }
#endif
    };

    if (n_tiles > 0) {
        stage_kv(0, k_lo);
    }

    for (int ti = 0; ti < n_tiles; ++ti) {
        int k0 = k_lo + ti * INK2_FA_KT;
        int cur = ti & 1;
        if (ti + 1 < n_tiles && use_async_kv) {
            stage_kv((ti + 1) & 1, k0 + INK2_FA_KT);
        }

        int d_base = max(0, q_pos_min - (k0 + INK2_FA_KT - 1));
        int d_end = min(a.rel_extent, q_pos_max - k0 + 1);
        int d_span = max(0, d_end - d_base);
        if (d_span > 0) {
            if (a.d_rel == 16) {
                const uint4* rp_t4 = (const uint4*)(a.rel_proj + 16 * a.rel_extent);
                for (int di = (int)threadIdx.x; di < d_span; di += (int)blockDim.x) {
                    int col = d_base + di;
                    s_rp4[di][0] = __ldg(rp_t4 + col * 2);
                    s_rp4[di][1] = __ldg(rp_t4 + col * 2 + 1);
                }
            } else {
                for (int di = (int)threadIdx.x; di < d_span; di += (int)blockDim.x) {
                    uint4 u0 = make_uint4(0, 0, 0, 0), u1 = make_uint4(0, 0, 0, 0);
                    bf16_t* p0 = (bf16_t*)&u0;
                    bf16_t* p1 = (bf16_t*)&u1;
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        if (d < a.d_rel) p0[d] = __ldg(a.rel_proj + (int64_t)d * a.rel_extent + (d_base + di));
                    }
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        if (8 + d < a.d_rel) p1[d] = __ldg(a.rel_proj + (int64_t)(8 + d) * a.rel_extent + (d_base + di));
                    }
                    s_rp4[di][0] = u0;
                    s_rp4[di][1] = u1;
                }
            }
        }
#if LF_ARCH >= 800
        if (use_async_kv) {
            if (ti + 1 < n_tiles) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
        }
#endif
        __syncthreads();
#if LF_ARCH >= 800
        if (kv_fp8 && fast_pf) {
            for (int j = (int)threadIdx.x; j < 256; j += (int)blockDim.x) {
                int kr = j >> 3;
                int c16 = (j & 7) * 16;
                uint4 raw_k = *(const uint4*)&s_k[cur][kr][64 + (c16 >> 1)];
                uint4 raw_v = *(const uint4*)&s_v[cur][kr][64 + (c16 >> 1)];
                __syncwarp();
                *(uint4*)&s_k[cur][kr][c16] = ink2_unpack_fp8x8_to_bf16(make_uint2(raw_k.x, raw_k.y), INK2_KV_K_INV, s_e4m3_lut);
                *(uint4*)&s_k[cur][kr][c16 + 8] = ink2_unpack_fp8x8_to_bf16(make_uint2(raw_k.z, raw_k.w), INK2_KV_K_INV, s_e4m3_lut);
                *(uint4*)&s_v[cur][kr][c16] = ink2_unpack_fp8x8_to_bf16(make_uint2(raw_v.x, raw_v.y), INK2_KV_V_INV, s_e4m3_lut);
                *(uint4*)&s_v[cur][kr][c16 + 8] = ink2_unpack_fp8x8_to_bf16(make_uint2(raw_v.z, raw_v.w), INK2_KV_V_INV, s_e4m3_lut);
            }
            __syncthreads();
        }
#endif

        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        }
#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b[4];
                ink2_ldsm4_k(b, s_k[cur], 16 * np, 16 * ks);
                ink2_mma_bf16_m16n8k16(s[2 * np], qf[ks], b[0], b[1]);
                ink2_mma_bf16_m16n8k16(s[2 * np + 1], qf[ks], b[2], b[3]);
            }
        }

        float m_tile[2] = {-FLT_MAX, -FLT_MAX};
        bool fast_far = (!a.is_local) && (qa < a.tokens) && (qb < a.tokens) && (k0 + 31 <= q_pos_min - a.rel_extent);
        if (fast_far) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float val = s[nt][c] * sm_scale;
                    s[nt][c] = val;
                    m_tile[c >> 1] = fmaxf(m_tile[c >> 1], val);
                }
            }
        } else {
            uint4 r_qa[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
            uint4 r_qb[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
            if (d_span > 0) {
                load_rq(qa, r_qa);
                load_rq(qb, r_qb);
            }
#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kp = k0 + 8 * nt + 2 * t + (c & 1);
                    int r = c >> 1;
                    int qi = (r == 0) ? qa : qb;
                    int q_pos = base_pos + qi;
                    bool valid = (qi < a.tokens) && (kp <= q_pos) && (!a.is_local || (q_pos - kp < a.sliding_window));
                    if (!valid) {
                        s[nt][c] = -FLT_MAX;
                    } else {
                        int dist = q_pos - kp;
                        float rb = 0.f;
                        if (dist < a.rel_extent) {
                            int di = dist - d_base;
                            uint4 rp[2] = {s_rp4[di][0], s_rp4[di][1]};
                            rb = ink2_dot16_rp(r == 0 ? r_qa : r_qb, rp, a.d_rel);
                        }
                        float val = s[nt][c] * sm_scale + rb;
                        s[nt][c] = val;
                        m_tile[r] = fmaxf(m_tile[r], val);
                    }
                }
            }
        }

        // Quad-wide max over `t = 0..3`
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
        }

        // 3. Online softmax rescale + P @ V
        float p_sum[2] = {0.f, 0.f};
        const bool skip_unit_pf = ((a._pad & 0x100000) != 0);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m_new = fmaxf(M[r], m_tile[r]);
            if (skip_unit_pf ? (m_new > M[r]) : (m_new > -FLT_MAX)) {
                float alpha = (M[r] == -FLT_MAX) ? 0.f : __expf(M[r] - m_new);
                l[r] *= alpha;
#pragma unroll
                for (int dp = 0; dp < 16; ++dp) {
                    o[dp][2 * r + 0] *= alpha;
                    o[dp][2 * r + 1] *= alpha;
                }
                M[r] = m_new;
            }
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int r = c >> 1;
                float sv = s[nt][c];
                float pv = (sv > -FLT_MAX) ? __expf(sv - M[r]) : 0.f;
                // Round P to BF16 before summing `l`? Keep exact `pv` sum in `l` (or `lf_rbf(pv)` so sum(P) == 1!).
                s[nt][c] = pv;
                p_sum[r] += pv;
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 1);
            p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 2);
            l[r] += p_sum[r];
        }

#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t pa[4] = {
                ink2_pack_bf16x2(s[2 * kk][0], s[2 * kk][1]),
                ink2_pack_bf16x2(s[2 * kk][2], s[2 * kk][3]),
                ink2_pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                ink2_pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
            };
#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t b[4];
                ink2_ldsm4_vt(b, s_v[cur], 16 * kk, 16 * dp);
                ink2_mma_bf16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                ink2_mma_bf16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
            }
        }
        if (!use_async_kv && ti + 1 < n_tiles) {
            __syncthreads();
            stage_kv((ti + 1) & 1, k0 + INK2_FA_KT);
        } else {
            // Note: s_rp4 was read above before P*V; sync before next iteration overwrites s_rp4!
            __syncthreads();
        }
    }

    // 4. Per-token sink + sigmoid gate epilogue
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qi = (r == 0) ? qa : qb;
        if (qi < seg_len && l[r] > 0.f) {
            float lse = M[r] + logf(l[r]);
            int q_out_i = seg_off + qi;
            float sink = lf_bf(a.sink_raw[(int64_t)q_out_i * a.n_heads + head]);
            float sink_sig = 1.f / (1.f + expf(-(lse - sink)));
            float inv_l = sink_sig / l[r];
            const bf16_t* g_row = a.gate_raw + ((int64_t)q_out_i * a.n_heads + head) * 128;
            bf16_t* y_row = a.out + ((int64_t)q_out_i * a.n_heads + head) * 128;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int d = 8 * nt + 2 * t;
                uint32_t gu = *(const uint32_t*)(g_row + d);
                const bf16_t* gp = (const bf16_t*)&gu;
                float g0 = 1.f / (1.f + expf(-lf_bf(gp[0])));
                float g1 = 1.f / (1.f + expf(-lf_bf(gp[1])));
                *(uint32_t*)(y_row + d) = ink2_pack_bf16x2(
                    o[nt][2 * r + 0] * g0 * inv_l,
                    o[nt][2 * r + 1] * g1 * inv_l
                );
            }
        }
    }
    lf_pdl_launch();
}

// 12-warp `3:1` GQA SM120 FP8 Tensor-Core (`QMMA.SF.16832`) Global FlashAttention-2 (`grid = [ceil(tokens/64), n_kv_heads, 1], block = [384, 1, 1]`):
// Quantizes queries once to MXFP8, streams `16x` `FP8` K & `32x` `FP8` V tiles via double-buffered `cp.async.cg`,
// and runs both `S = Q K^T` (`sfb = 0x7B` = 1/16) and shuffle-free `O += P V` (`sfa = 0x77` = 1/256, `sfb = 0x7A` = 1/32) on `m16n8k32` FP8 Tensor Cores.
extern "C" __global__ __launch_bounds__(384) void ink2_gqa_prefill_fp8_tc(const __grid_constant__ Ink2GqaArgs a) {
    const bool fast_pf = ((a._pad & 0x40000) != 0);
    int bx = (int)blockIdx.x;
    int by = (int)blockIdx.y;
    if (fast_pf) {
        int lin = by * (int)gridDim.x + bx;
        if (gridDim.y == 4) {
            by = lin & 3;
            bx = (int)gridDim.x - 1 - (lin >> 2);
        } else if (gridDim.y == 8) {
            by = lin & 7;
            bx = (int)gridDim.x - 1 - (lin >> 3);
        } else {
            int ny = (int)gridDim.y;
            by = lin % ny;
            bx = (int)gridDim.x - 1 - (lin / ny);
        }
    }
    int kh = by;
    int q_tile0 = bx * 64;
    int group = a.n_heads / a.n_kv_heads;
    if (q_tile0 >= a.tokens || kh >= a.n_kv_heads || group != 3 || a.head_dim != 128 || a.d_rel > 16 || a.cache_is_ring != 2) return;

    __shared__ __align__(128) uint8_t s_k[2][64][144];
    __shared__ __align__(128) uint8_t s_v[2][64][128];
    __shared__ __align__(128) uint8_t s_vt[128][72];
    __shared__ __align__(16) uint4 s_rp4[128][2];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int q_sub = wid / 3;
    int qh = wid % 3;
    int head = kh * 3 + qh;
    int kv_dim = a.n_kv_heads * 128;
    int base_pos = a.pos_ptr ? a.pos_ptr[0] : a.start_pos;

    int qa = q_tile0 + q_sub * 16 + g;
    int qb = qa + 8;

    uint32_t qf_fp8[4][4];
    uint32_t q_sfa[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int d0 = ks * 32 + 4 * t;
        int d1 = d0 + 16;
        float qa_v[8] = {0.f}, qb_v[8] = {0.f};
        float amax_a = 0.f, amax_b = 0.f;
        if (qa < a.tokens) {
            const bf16_t* qr = a.q_clipped + ((int64_t)qa * a.n_heads + head) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qa_v[j] = lf_bf(qr[d0 + j]);
                qa_v[4 + j] = lf_bf(qr[d1 + j]);
                amax_a = fmaxf(amax_a, fmaxf(fabsf(qa_v[j]), fabsf(qa_v[4 + j])));
            }
        }
        if (qb < a.tokens) {
            const bf16_t* qr = a.q_clipped + ((int64_t)qb * a.n_heads + head) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qb_v[j] = lf_bf(qr[d0 + j]);
                qb_v[4 + j] = lf_bf(qr[d1 + j]);
                amax_b = fmaxf(amax_b, fmaxf(fabsf(qb_v[j]), fabsf(qb_v[4 + j])));
            }
        }
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
        amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
        amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));

        uint8_t ue_a = 0, ue_b = 0;
        float inv_a = 0.f, inv_b = 0.f;
        if (amax_a > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(amax_a / 448.f, FLT_MIN));
            ue_a = lf_e8m0_from_pow2(p2);
            inv_a = 1.f / p2;
        }
        if (amax_b > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(amax_b / 448.f, FLT_MIN));
            ue_b = lf_e8m0_from_pow2(p2);
            inv_b = 1.f / p2;
        }
        qf_fp8[ks][0] = ink2_pack_e4m3x4(qa_v[0] * inv_a, qa_v[1] * inv_a, qa_v[2] * inv_a, qa_v[3] * inv_a);
        qf_fp8[ks][1] = ink2_pack_e4m3x4(qb_v[0] * inv_b, qb_v[1] * inv_b, qb_v[2] * inv_b, qb_v[3] * inv_b);
        qf_fp8[ks][2] = ink2_pack_e4m3x4(qa_v[4] * inv_a, qa_v[5] * inv_a, qa_v[6] * inv_a, qa_v[7] * inv_a);
        qf_fp8[ks][3] = ink2_pack_e4m3x4(qb_v[4] * inv_b, qb_v[5] * inv_b, qb_v[6] * inv_b, qb_v[7] * inv_b);
        q_sfa[ks] = (lane & 1) ? (uint32_t)ue_b : (uint32_t)ue_a;
    }

    auto load_rq = [&](int qi, uint4 (&dst)[2]) {
        if (qi >= a.tokens) return;
        const bf16_t* rr = a.r_clipped + ((int64_t)qi * a.n_heads + head) * a.d_rel;
        if (a.d_rel == 16) {
            dst[0] = __ldg((const uint4*)rr);
            dst[1] = __ldg((const uint4*)rr + 1);
        } else {
            uint32_t w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                if (d < a.d_rel) w[d >> 1] |= (uint32_t)(*(const uint16_t*)(rr + d)) << (16 * (d & 1));
            }
            dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
            dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
        }
    };

    int q_max_tok = min(a.tokens - 1, q_tile0 + 63);
    int q_pos_min = base_pos + q_tile0;
    int q_pos_max = base_pos + q_max_tok;
    int k_lo = a.is_local ? max(0, q_pos_min + 1 - a.sliding_window) : 0;
    int k_hi = q_pos_max;
    int n_tiles = (k_hi - k_lo) / 64 + 1;
    float sm_scale = rsqrtf(128.f);

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto stage_kv = [&](int st, int k0) {
        for (int i = tid; i < 512; i += 384) {
            int kr = i >> 3;
            int c16 = (i & 7) * 16;
            int kp = k0 + kr;
            const uint8_t* gk = (const uint8_t*)a.k_cache + (int64_t)kp * kv_dim + kh * 128 + c16;
            const uint8_t* gv = (const uint8_t*)a.v_cache + (int64_t)kp * kv_dim + kh * 128 + c16;
#if LF_ARCH >= 800
            uint32_t sk_a = (uint32_t)__cvta_generic_to_shared(&s_k[st][kr][c16]);
            uint32_t sv_a = (uint32_t)__cvta_generic_to_shared(&s_v[st][kr][c16]);
            if (kp <= k_hi) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sk_a), "l"(gk));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sv_a), "l"(gv));
            } else {
                *(uint4*)&s_k[st][kr][c16] = make_uint4(0, 0, 0, 0);
                *(uint4*)&s_v[st][kr][c16] = make_uint4(0, 0, 0, 0);
            }
#else
            if (kp <= k_hi) {
                *(uint4*)&s_k[st][kr][c16] = __ldg((const uint4*)gk);
                *(uint4*)&s_v[st][kr][c16] = __ldg((const uint4*)gv);
            } else {
                *(uint4*)&s_k[st][kr][c16] = make_uint4(0, 0, 0, 0);
                *(uint4*)&s_v[st][kr][c16] = make_uint4(0, 0, 0, 0);
            }
#endif
        }
#if LF_ARCH >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

    stage_kv(0, k_lo);
    for (int ti = 0; ti < n_tiles; ++ti) {
        int cur = ti & 1;
        int k0 = k_lo + ti * 64;
        if (ti + 1 < n_tiles) {
            stage_kv((ti + 1) & 1, k_lo + (ti + 1) * 64);
        }

        int d_base = max(0, q_pos_min - (k0 + 63));
        int d_end = min(a.rel_extent, q_pos_max - k0 + 1);
        int d_span = max(0, d_end - d_base);
        if (d_span > 0) {
            if (a.d_rel == 16) {
                const uint4* rp_t4 = (const uint4*)(a.rel_proj + 16 * a.rel_extent);
                for (int di = tid; di < d_span; di += 384) {
                    int col = d_base + di;
                    s_rp4[di][0] = __ldg(rp_t4 + col * 2);
                    s_rp4[di][1] = __ldg(rp_t4 + col * 2 + 1);
                }
            } else {
                for (int di = tid; di < d_span; di += 384) {
                    uint32_t w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        if (d < a.d_rel) {
                            uint16_t bits = *(const uint16_t*)(a.rel_proj + (int64_t)d * a.rel_extent + (d_base + di));
                            w[d >> 1] |= (uint32_t)bits << (16 * (d & 1));
                        }
                    }
                    s_rp4[di][0] = make_uint4(w[0], w[1], w[2], w[3]);
                    s_rp4[di][1] = make_uint4(w[4], w[5], w[6], w[7]);
                }
            }
        }
#if LF_ARCH >= 800
        if (ti + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
#endif
        __syncthreads();

        // Bank-conflict-free 4x4 __byte_perm V -> V^T transpose across 64 keys (512 4x4 blocks)
        for (int idx = tid; idx < 512; idx += 384) {
            int dim4 = (idx & 31) * 4;
            int grp4 = (idx >> 5) * 4;
            int k0_p = (grp4 & 48) + 2 * ((grp4 >> 2) & 3);
            uint32_t v0 = *(const uint32_t*)&s_v[cur][k0_p][dim4];
            uint32_t v1 = *(const uint32_t*)&s_v[cur][k0_p + 1][dim4];
            uint32_t v2 = *(const uint32_t*)&s_v[cur][k0_p + 8][dim4];
            uint32_t v3 = *(const uint32_t*)&s_v[cur][k0_p + 9][dim4];
            uint32_t t01_lo = __byte_perm(v0, v1, 0x5140u);
            uint32_t t01_hi = __byte_perm(v0, v1, 0x7362u);
            uint32_t t23_lo = __byte_perm(v2, v3, 0x5140u);
            uint32_t t23_hi = __byte_perm(v2, v3, 0x7362u);
            *(uint32_t*)&s_vt[dim4 + 0][grp4] = __byte_perm(t01_lo, t23_lo, 0x5410u);
            *(uint32_t*)&s_vt[dim4 + 1][grp4] = __byte_perm(t01_lo, t23_lo, 0x7632u);
            *(uint32_t*)&s_vt[dim4 + 2][grp4] = __byte_perm(t01_hi, t23_hi, 0x5410u);
            *(uint32_t*)&s_vt[dim4 + 3][grp4] = __byte_perm(t01_hi, t23_hi, 0x7632u);
        }

        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        }
#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
        for (int ks = 0; ks < 4; ++ks) {
            int k_off = ks * 32;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int kr = nt * 8 + g;
                uint32_t kb[2] = {
                    *(const uint32_t*)&s_k[cur][kr][k_off + 4 * t],
                    *(const uint32_t*)&s_k[cur][kr][k_off + 16 + 4 * t],
                };
                ink2_mma_mxfp8_m16n8k32(s[nt], qf_fp8[ks], kb, q_sfa[ks], 0x7B7B7B7Bu);
            }
        }
        __syncthreads();

        float m_tile[2] = {-FLT_MAX, -FLT_MAX};
        bool fast_far = (!a.is_local) && (qa < a.tokens) && (qb < a.tokens) && (k0 + 63 <= q_pos_min - a.rel_extent);
        if (fast_far) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float val = s[nt][c] * sm_scale;
                    s[nt][c] = val;
                    m_tile[c >> 1] = fmaxf(m_tile[c >> 1], val);
                }
            }
        } else {
            uint4 r_qa[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
            uint4 r_qb[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
            if (d_span > 0) {
                load_rq(qa, r_qa);
                load_rq(qb, r_qb);
            }
#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kp = k0 + 8 * nt + 2 * t + (c & 1);
                    int r = c >> 1;
                    int qi = (r == 0) ? qa : qb;
                    int q_pos = base_pos + qi;
                    bool valid = (qi < a.tokens) && (kp <= q_pos) && (!a.is_local || (q_pos - kp < a.sliding_window));
                    if (!valid) {
                        s[nt][c] = -FLT_MAX;
                    } else {
                        int dist = q_pos - kp;
                        float rb = 0.f;
                        if (dist < a.rel_extent) {
                            int di = dist - d_base;
                            uint4 rp[2] = {s_rp4[di][0], s_rp4[di][1]};
                            rb = ink2_dot16_rp(r == 0 ? r_qa : r_qb, rp, a.d_rel);
                        }
                        float val = s[nt][c] * sm_scale + rb;
                        s[nt][c] = val;
                        m_tile[r] = fmaxf(m_tile[r], val);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
        }

        float p_sum[2] = {0.f, 0.f};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m_new = fmaxf(M[r], m_tile[r]);
            if (m_new > -FLT_MAX) {
                float alpha = (M[r] == -FLT_MAX) ? 0.f : __expf(M[r] - m_new);
                l[r] *= alpha;
#pragma unroll
                for (int dp = 0; dp < 16; ++dp) {
                    o[dp][2 * r + 0] *= alpha;
                    o[dp][2 * r + 1] *= alpha;
                }
                M[r] = m_new;
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int r = c >> 1;
                float sv = s[nt][c];
                float pv = (sv > -FLT_MAX) ? __expf(sv - M[r]) : 0.f;
                s[nt][c] = pv * 256.f;
                p_sum[r] += pv;
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 1);
            p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 2);
            l[r] += p_sum[r];
        }

        {
            uint32_t pa0[4] = {
                ink2_pack_e4m3x4(s[0][0], s[0][1], s[1][0], s[1][1]),
                ink2_pack_e4m3x4(s[0][2], s[0][3], s[1][2], s[1][3]),
                ink2_pack_e4m3x4(s[2][0], s[2][1], s[3][0], s[3][1]),
                ink2_pack_e4m3x4(s[2][2], s[2][3], s[3][2], s[3][3]),
            };
#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int dp = 0; dp < 16; ++dp) {
                int dim = dp * 8 + g;
                uint32_t vb0[2] = {
                    *(const uint32_t*)&s_vt[dim][4 * t],
                    *(const uint32_t*)&s_vt[dim][16 + 4 * t],
                };
                ink2_mma_mxfp8_m16n8k32(o[dp], pa0, vb0, 0x77777777u, 0x7A7A7A7Au);
            }
        }
        {
            uint32_t pa1[4] = {
                ink2_pack_e4m3x4(s[4][0], s[4][1], s[5][0], s[5][1]),
                ink2_pack_e4m3x4(s[4][2], s[4][3], s[5][2], s[5][3]),
                ink2_pack_e4m3x4(s[6][0], s[6][1], s[7][0], s[7][1]),
                ink2_pack_e4m3x4(s[6][2], s[6][3], s[7][2], s[7][3]),
            };
#if LF_ARCH == 1210
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int dp = 0; dp < 16; ++dp) {
                int dim = dp * 8 + g;
                uint32_t vb1[2] = {
                    *(const uint32_t*)&s_vt[dim][32 + 4 * t],
                    *(const uint32_t*)&s_vt[dim][48 + 4 * t],
                };
                ink2_mma_mxfp8_m16n8k32(o[dp], pa1, vb1, 0x77777777u, 0x7A7A7A7Au);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qi = (r == 0) ? qa : qb;
        if (qi < a.tokens && l[r] > 0.f) {
            float lse = M[r] + logf(l[r]);
            float sink = lf_bf(a.sink_raw[(int64_t)qi * a.n_heads + head]);
            float sink_sig = 1.f / (1.f + expf(-(lse - sink)));
            float inv_l = sink_sig / l[r];
            const bf16_t* g_row = a.gate_raw + ((int64_t)qi * a.n_heads + head) * 128;
            bf16_t* y_row = a.out + ((int64_t)qi * a.n_heads + head) * 128;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int d = 8 * nt + 2 * t;
                uint32_t gu = *(const uint32_t*)(g_row + d);
                const bf16_t* gp = (const bf16_t*)&gu;
                float g0 = 1.f / (1.f + expf(-lf_bf(gp[0])));
                float g1 = 1.f / (1.f + expf(-lf_bf(gp[1])));
                *(uint32_t*)(y_row + d) = ink2_pack_bf16x2(
                    o[nt][2 * r + 0] * g0 * inv_l,
                    o[nt][2 * r + 1] * g1 * inv_l
                );
            }
        }
    }
}

// GQA-3 grouped Split-KV decode/verify attention (`grid = [tokens, n_kv_heads, num_splits], block = [256, 1, 1]`):
// Loads each K/V vector ONCE and reuses it across all G=3 query heads in registers.
// Supports both single-slot (`a._pad >> 16 == 0`) and multi-slot `batch_slots` (`sub_bs = a._pad >> 16 > 0`),
// where `a.pos_ptr` points to `i32[B]` and `a.k_cache`/`a.v_cache` point to `const bf16_t* const[B]`.
LF_KERNEL(ink2_gqa_decode_g3_splitk, Ink2GqaArgs) {
    lf_pdl_wait();
    int tok = blockIdx.x;
    int kh = blockIdx.y;
    int split = blockIdx.z;
    int num_splits = max(1, a._pad & 0xFFFF);
    int sub_bs = (a._pad & 0x20000) ? 0 : (a._pad >> 16);
    int group = a.n_heads / a.n_kv_heads;
    if (tok >= a.tokens || kh >= a.n_kv_heads || split >= num_splits || group != 3 || a.head_dim != 128 || a.d_rel > 32 || a.rel_extent > 1024) {
        lf_pdl_launch();
        return;
    }

    int qh0 = 3 * kh;
    int kv_dim = a.n_kv_heads * 128;
    int base_pos;
    int q_pos;
    const bf16_t* k_cache_ptr;
    const bf16_t* v_cache_ptr;
    if (sub_bs > 0) {
        int b_idx = tok / sub_bs;
        int local_t = tok % sub_bs;
        base_pos = a.pos_ptr[b_idx];
        q_pos = base_pos + local_t;
        k_cache_ptr = ((const bf16_t* const*)a.k_cache)[b_idx];
        v_cache_ptr = ((const bf16_t* const*)a.v_cache)[b_idx];
    } else {
        base_pos = a.pos_ptr ? a.pos_ptr[0] : a.start_pos;
        q_pos = base_pos + tok;
        k_cache_ptr = a.k_cache;
        v_cache_ptr = a.v_cache;
    }
    int k_min = a.is_local ? max(0, q_pos + 1 - a.sliding_window) : 0;
    int total_k = q_pos - k_min + 1;
    int chunk = (total_k + num_splits - 1) / num_splits;
    int s_lo = k_min + split * chunk;
    int s_hi = min(q_pos + 1, s_lo + chunk);

    if (s_lo >= s_hi) {
        if (num_splits > 1 && threadIdx.x < 3) {
            int g_i = threadIdx.x;
            float* dst = ((float*)a.k_conv) + (((int64_t)tok * a.n_heads + (qh0 + g_i)) * num_splits + split) * 130;
            dst[0] = -FLT_MAX;
            dst[1] = 0.f;
        }
        lf_pdl_launch();
        return;
    }

    __shared__ float s_r[3][32];
    __shared__ float s_rel[3][1024];
    __shared__ float s_wm[3][8];
    __shared__ float s_wl[3][8];
    __shared__ float s_wa[3][8][128];

    if (threadIdx.x < 3 * a.d_rel) {
        int gi = threadIdx.x / a.d_rel;
        int di = threadIdx.x % a.d_rel;
        s_r[gi][di] = lf_bf(a.r_clipped[((int64_t)tok * a.n_heads + qh0 + gi) * a.d_rel + di]);
    }
    __syncthreads();

    int d_lo = max(0, q_pos - (s_hi - 1));
    int d_hi = min(a.rel_extent - 1, q_pos - s_lo);
    for (int dist = d_lo + (int)threadIdx.x; dist <= d_hi; dist += (int)blockDim.x) {
        float ar0 = 0.f, ar1 = 0.f, ar2 = 0.f;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            if (d < a.d_rel) {
                float rp = lf_bf(__ldg(a.rel_proj + (int64_t)d * a.rel_extent + dist));
                ar0 = fmaf(s_r[0][d], rp, ar0);
                ar1 = fmaf(s_r[1][d], rp, ar1);
                ar2 = fmaf(s_r[2][d], rp, ar2);
            }
        }
        s_rel[0][dist] = lf_rbf(ar0);
        s_rel[1][dist] = lf_rbf(ar1);
        s_rel[2][dist] = lf_rbf(ar2);
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    int d4 = lane * 4;

    float qv[3][4];
#pragma unroll
    for (int gi = 0; gi < 3; ++gi) {
        uint2 qu = *(const uint2*)(a.q_clipped + ((int64_t)tok * a.n_heads + qh0 + gi) * 128 + d4);
        const bf16_t* qp = (const bf16_t*)&qu;
        qv[gi][0] = lf_bf(qp[0]);
        qv[gi][1] = lf_bf(qp[1]);
        qv[gi][2] = lf_bf(qp[2]);
        qv[gi][3] = lf_bf(qp[3]);
    }

    float sm_scale = rsqrtf(128.f);
    float mw[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    float lw[3] = {0.f, 0.f, 0.f};
    float aw[3][4] = {{0.f}};

#pragma unroll 4
    for (int kp = s_lo + wid; kp < s_hi; kp += nwarps) {
        int slot = ((a.cache_is_ring & 1) != 0) ? (kp % a.cache_cap) : kp;
        int64_t kv_off = (int64_t)slot * kv_dim + kh * 128 + d4;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if ((a.cache_is_ring & 2) != 0) {
            float kf[4], vf[4];
            ink2_load_fp8x4_f32(k_cache_ptr, kv_off, INK2_KV_K_INV, kf);
            ink2_load_fp8x4_f32(v_cache_ptr, kv_off, INK2_KV_V_INV, vf);
            k0 = kf[0]; k1 = kf[1]; k2 = kf[2]; k3 = kf[3];
            v0 = vf[0]; v1 = vf[1]; v2 = vf[2]; v3 = vf[3];
        } else {
            uint2 ku = __ldg((const uint2*)(k_cache_ptr + kv_off));
            uint2 vu = __ldg((const uint2*)(v_cache_ptr + kv_off));
            const bf16_t* kb = (const bf16_t*)&ku;
            const bf16_t* vb = (const bf16_t*)&vu;
            k0 = lf_bf(kb[0]); k1 = lf_bf(kb[1]); k2 = lf_bf(kb[2]); k3 = lf_bf(kb[3]);
            v0 = lf_bf(vb[0]); v1 = lf_bf(vb[1]); v2 = lf_bf(vb[2]); v3 = lf_bf(vb[3]);
        }
        int dist = q_pos - kp;

#pragma unroll
        for (int gi = 0; gi < 3; ++gi) {
            float dot = lf_warp_sum(qv[gi][0] * k0 + qv[gi][1] * k1 + qv[gi][2] * k2 + qv[gi][3] * k3);
            float rb = (dist < a.rel_extent) ? s_rel[gi][dist] : 0.f;
            float sc = dot * sm_scale + rb;
            float mn = fmaxf(mw[gi], sc);
            float alpha = (mw[gi] == -FLT_MAX) ? 0.f : expf(mw[gi] - mn);
            float beta = expf(sc - mn);
            lw[gi] = lw[gi] * alpha + beta;
            mw[gi] = mn;
            aw[gi][0] = aw[gi][0] * alpha + beta * v0;
            aw[gi][1] = aw[gi][1] * alpha + beta * v1;
            aw[gi][2] = aw[gi][2] * alpha + beta * v2;
            aw[gi][3] = aw[gi][3] * alpha + beta * v3;
        }
    }

#pragma unroll
    for (int gi = 0; gi < 3; ++gi) {
        if (lane == 0) {
            s_wm[gi][wid] = mw[gi];
            s_wl[gi][wid] = lw[gi];
        }
        s_wa[gi][wid][d4 + 0] = aw[gi][0];
        s_wa[gi][wid][d4 + 1] = aw[gi][1];
        s_wa[gi][wid][d4 + 2] = aw[gi][2];
        s_wa[gi][wid][d4 + 3] = aw[gi][3];
    }
    __syncthreads();

    if (wid < 3) {
        int gi = wid;
        int head = qh0 + gi;
        float m_tot = -FLT_MAX;
        for (int w = 0; w < nwarps; ++w) {
            if (s_wl[gi][w] > 0.f) m_tot = fmaxf(m_tot, s_wm[gi][w]);
        }
        float l_tot = 0.f;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
        for (int w = 0; w < nwarps; ++w) {
            if (s_wl[gi][w] > 0.f) {
                float sc = expf(s_wm[gi][w] - m_tot);
                l_tot += s_wl[gi][w] * sc;
                o0 += s_wa[gi][w][d4 + 0] * sc;
                o1 += s_wa[gi][w][d4 + 1] * sc;
                o2 += s_wa[gi][w][d4 + 2] * sc;
                o3 += s_wa[gi][w][d4 + 3] * sc;
            }
        }

        if (num_splits == 1) {
            float lse = m_tot + logf(l_tot);
            float sink = lf_bf(a.sink_raw[(int64_t)tok * a.n_heads + head]);
            float sink_sig = 1.f / (1.f + expf(-(lse - sink)));
            float inv_l = sink_sig / l_tot;
            const bf16_t* g_in = a.gate_raw + ((int64_t)tok * a.n_heads + head) * 128 + d4;
            bf16_t* y_out = a.out + ((int64_t)tok * a.n_heads + head) * 128 + d4;
            float vals[4] = {o0, o1, o2, o3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float g_sig = 1.f / (1.f + expf(-lf_bf(g_in[j])));
                y_out[j] = lf_tobf(vals[j] * g_sig * inv_l);
            }
        } else {
            float* dst = ((float*)a.k_conv) + (((int64_t)tok * a.n_heads + head) * num_splits + split) * 130;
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
    lf_pdl_launch();
}

// Slot-shared multi-query FP32 SIMT Split-KV Decode/Verify Attention (`grid = [num_b, n_kv_heads, num_splits], block = [256, 1, 1]`):
// All 8 warps cooperatively stage 32-key KV tiles into shared memory ONCE per slot (`8x` less HBM traffic than per-row
// `ink2_gqa_decode_g3_splitk` and `24x` KV sharing across `sub_bs <= 8` verify tokens * `3` GQA heads), while warp `wid`
// (`wid < sub_bs`) accumulates its own token's 3 GQA heads in native FP32 SIMT registers with zero cross-warp reduction!
LF_KERNEL(ink2_gqa_verify_g3_splitk, Ink2GqaArgs) {
    int sub_bs = (a._pad >> 16) & 0xFFFF;
    bool batched = (sub_bs > 0);
    if (!batched) sub_bs = a.tokens;
    int num_splits = max(1, a._pad & 0xFFFF);
    int b_slot = blockIdx.x;
    int kh = blockIdx.y;
    int split = blockIdx.z;
    int num_b = batched ? (a.tokens / max(1, sub_bs)) : 1;
    if (b_slot >= num_b || kh >= a.n_kv_heads || split >= num_splits || sub_bs <= 0 || sub_bs > 8 || a.head_dim != 128 || a.n_heads != a.n_kv_heads * 3 || a.d_rel > 32) {
        return;
    }

    int row_base = b_slot * sub_bs;
    int qh0 = kh * 3;
    int kv_dim = a.n_kv_heads * 128;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d4 = lane * 4;

    int base_pos = batched ? a.pos_ptr[b_slot] : (a.pos_ptr ? a.pos_ptr[0] : a.start_pos);
    const bf16_t* k_cache_ptr = batched ? ((const bf16_t* const*)a.k_cache)[b_slot] : a.k_cache;
    const bf16_t* v_cache_ptr = batched ? ((const bf16_t* const*)a.v_cache)[b_slot] : a.v_cache;

    int q_pos_min = base_pos;
    int q_pos_max = base_pos + sub_bs - 1;
    int k_lo = a.is_local ? max(0, q_pos_min + 1 - a.sliding_window) : 0;
    int k_hi = q_pos_max;
    int total_k = k_hi - k_lo + 1;
    int num_tiles = (total_k + 31) >> 5;
    int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    int t_lo = split * tiles_per_split;
    int t_hi = min(num_tiles, t_lo + tiles_per_split);

    if (t_lo >= t_hi) {
        if (num_splits > 1 && wid < sub_bs && lane < 3) {
            int tok = row_base + wid;
            int head = qh0 + lane;
            float* dst = ((float*)a.k_conv) + (((int64_t)tok * a.n_heads + head) * num_splits + split) * 130;
            dst[0] = -FLT_MAX;
            dst[1] = 0.f;
        }
        return;
    }

    __shared__ uint2 s_k[32][32];
    __shared__ uint2 s_v[32][32];
    __shared__ float s_r[8][3][32];
    __shared__ float s_rel[8][3][40];

    int total_r = sub_bs * 3 * a.d_rel;
    for (int idx = threadIdx.x; idx < total_r; idx += 256) {
        int qt = idx / (3 * a.d_rel);
        int rem = idx % (3 * a.d_rel);
        int gi = rem / a.d_rel;
        int di = rem % a.d_rel;
        s_r[qt][gi][di] = lf_bf(a.r_clipped[((int64_t)(row_base + qt) * a.n_heads + qh0 + gi) * a.d_rel + di]);
    }

    float qv[3][4] = {{0.f}};
    if (wid < sub_bs) {
        int tok = row_base + wid;
#pragma unroll
        for (int gi = 0; gi < 3; ++gi) {
            uint2 qu = *(const uint2*)(a.q_clipped + ((int64_t)tok * a.n_heads + qh0 + gi) * 128 + d4);
            const bf16_t* qp = (const bf16_t*)&qu;
            qv[gi][0] = lf_bf(qp[0]);
            qv[gi][1] = lf_bf(qp[1]);
            qv[gi][2] = lf_bf(qp[2]);
            qv[gi][3] = lf_bf(qp[3]);
        }
    }
    __syncthreads();

    float sm_scale = rsqrtf(128.f);
    float mw[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    float lw[3] = {0.f, 0.f, 0.f};
    float aw[3][4] = {{0.f}};

    for (int ti = t_lo; ti < t_hi; ++ti) {
        int k0 = k_lo + (ti << 5);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int kr = wid + (r << 3);
            int kp = k0 + kr;
            if (kp <= k_hi) {
                int cslot = a.cache_is_ring ? (kp % a.cache_cap) : kp;
                int64_t off = (int64_t)cslot * kv_dim + kh * 128 + d4;
                s_k[kr][lane] = __ldg((const uint2*)(k_cache_ptr + off));
                s_v[kr][lane] = __ldg((const uint2*)(v_cache_ptr + off));
            }
        }

        int d_base = max(0, q_pos_min - (k0 + 31));
        int d_hi = min(a.rel_extent - 1, q_pos_max - k0);
        bool has_rel = (d_base <= d_hi);
        if (has_rel) {
            int d_cnt = d_hi - d_base + 1;
            int total_rel = sub_bs * d_cnt;
            for (int idx = threadIdx.x; idx < total_rel; idx += 256) {
                int qt = idx / d_cnt;
                int di = idx % d_cnt;
                int dist = d_base + di;
                float ar0 = 0.f, ar1 = 0.f, ar2 = 0.f;
                for (int d = 0; d < a.d_rel; ++d) {
                    float rp = lf_bf(__ldg(a.rel_proj + (int64_t)d * a.rel_extent + dist));
                    ar0 = fmaf(s_r[qt][0][d], rp, ar0);
                    ar1 = fmaf(s_r[qt][1][d], rp, ar1);
                    ar2 = fmaf(s_r[qt][2][d], rp, ar2);
                }
                s_rel[qt][0][di] = lf_rbf(ar0);
                s_rel[qt][1][di] = lf_rbf(ar1);
                s_rel[qt][2][di] = lf_rbf(ar2);
            }
        }
        __syncthreads();

        if (wid < sub_bs) {
            int q_pos = base_pos + wid;
            int kr_lo = a.is_local ? max(0, (q_pos + 1 - a.sliding_window) - k0) : 0;
            int kr_hi = min(32, q_pos - k0 + 1);
            for (int kr = kr_lo; kr < kr_hi; ++kr) {
                uint2 ku = s_k[kr][lane];
                uint2 vu = s_v[kr][lane];
                const bf16_t* kb = (const bf16_t*)&ku;
                const bf16_t* vb = (const bf16_t*)&vu;
                float k0f = lf_bf(kb[0]), k1f = lf_bf(kb[1]), k2f = lf_bf(kb[2]), k3f = lf_bf(kb[3]);
                float v0f = lf_bf(vb[0]), v1f = lf_bf(vb[1]), v2f = lf_bf(vb[2]), v3f = lf_bf(vb[3]);
                int dist = q_pos - (k0 + kr);
#pragma unroll
                for (int gi = 0; gi < 3; ++gi) {
                    float dot = lf_warp_sum(qv[gi][0] * k0f + qv[gi][1] * k1f + qv[gi][2] * k2f + qv[gi][3] * k3f);
                    float rb = (has_rel && dist < a.rel_extent) ? s_rel[wid][gi][dist - d_base] : 0.f;
                    float sc = dot * sm_scale + rb;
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

    if (wid < sub_bs) {
        int tok = row_base + wid;
#pragma unroll
        for (int gi = 0; gi < 3; ++gi) {
            int head = qh0 + gi;
            if (num_splits == 1) {
                float l_tot = lw[gi];
                float lse = (l_tot > 0.f) ? (mw[gi] + logf(l_tot)) : -FLT_MAX;
                float sink = lf_bf(a.sink_raw[(int64_t)tok * a.n_heads + head]);
                float sink_sig = 1.f / (1.f + expf(-(lse - sink)));
                float inv_l = (l_tot > 0.f) ? (sink_sig / l_tot) : 0.f;
                const bf16_t* g_in = a.gate_raw + ((int64_t)tok * a.n_heads + head) * 128 + d4;
                bf16_t* y_out = a.out + ((int64_t)tok * a.n_heads + head) * 128 + d4;
                float vals[4] = {aw[gi][0], aw[gi][1], aw[gi][2], aw[gi][3]};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float g_sig = 1.f / (1.f + expf(-lf_bf(g_in[j])));
                    y_out[j] = lf_tobf(vals[j] * g_sig * inv_l);
                }
            } else {
                float* dst = ((float*)a.k_conv) + (((int64_t)tok * a.n_heads + head) * num_splits + split) * 130;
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

// Merge `num_splits = a._pad` Split-KV partials and apply sink + sigmoid gate (`grid = [tokens, n_heads, 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_gqa_splitk_reduce, Ink2GqaArgs) {
    int tok = blockIdx.x;
    int head = blockIdx.y;
    int d = threadIdx.x;
    int num_splits = a._pad & 0xFFFF;
    lf_pdl_wait();
    if (tok >= a.tokens || head >= a.n_heads || d >= 128 || num_splits <= 1) {
        lf_pdl_launch();
        return;
    }

    int eff_splits = num_splits;
    bool simt_g3 = ((a._pad & 0x20000) != 0);
    bool mslot_m1 = ((a._pad & 0x10000) != 0);
    bool per_row = (a._pad & 0x40000) != 0;
    if (!simt_g3 && (mslot_m1 || a.tokens <= 24)) {
        int base_pos = mslot_m1
            ? a.pos_ptr[tok]
            : (a.pos_ptr ? a.pos_ptr[0] : a.start_pos) + (per_row ? tok : 0);
        int k_lo = a.is_local ? max(0, base_pos + 1 - a.sliding_window) : 0;
        int split_k_cap = mslot_m1 ? (base_pos + 1 - k_lo) : (base_pos + 24 - k_lo);
        int split_num_tiles = (split_k_cap + INK2_FA_KT - 1) / INK2_FA_KT;
        int tiles_per_split = max(2, (split_num_tiles + num_splits - 1) / num_splits);
        eff_splits = min(num_splits, max(1, (split_num_tiles + tiles_per_split - 1) / tiles_per_split));
        if (eff_splits <= 1) {
            lf_pdl_launch();
            return;
        }
    }

    const float* base = ((const float*)a.k_conv) + ((int64_t)tok * a.n_heads + head) * num_splits * 130;
    float m_tot = -FLT_MAX;
    for (int s = 0; s < eff_splits; ++s) {
        float l_s = base[s * 130 + 1];
        if (l_s > 0.f) m_tot = fmaxf(m_tot, base[s * 130 + 0]);
    }
    float l_tot = 0.f;
    float o_acc = 0.f;
    for (int s = 0; s < eff_splits; ++s) {
        float l_s = base[s * 130 + 1];
        if (l_s > 0.f) {
            float sc = expf(base[s * 130 + 0] - m_tot);
            l_tot += l_s * sc;
            o_acc += base[s * 130 + 2 + d] * sc;
        }
    }
    float lse = m_tot + logf(l_tot);
    float sink = lf_bf(a.sink_raw[(int64_t)tok * a.n_heads + head]);
    float sink_sig = 1.f / (1.f + expf(-(lse - sink)));
    float g_sig = 1.f / (1.f + expf(-lf_bf(a.gate_raw[((int64_t)tok * a.n_heads + head) * 128 + d])));
    a.out[((int64_t)tok * a.n_heads + head) * 128 + d] = lf_tobf((o_acc / l_tot) * g_sig * sink_sig);
    lf_pdl_launch();
}

// Tensor-Core Split-KV Decode/Verify Attention (`grid = [n_kv_heads, num_splits, 1], block = [128, 1, 1]`):
// Packs all `tokens * group` (`<= 64`, e.g. `8 * 3 = 24`) query vectors for KV head `kh` into one CTA,
// reading each `32`-key KV tile ONCE from GDDR7/L2 and evaluating all 24 queries on `mma.m16n8k16` Tensor Cores!
// Writes `(M, l, o[128])` (`130` floats) into `(float*)a.k_conv` for `ink2_gqa_splitk_reduce` (or directly to `a.out` when `num_splits == 1`).
extern "C" __global__ __launch_bounds__(192, 1) void ink2_gqa_verify_tc_splitk(const __grid_constant__ Ink2GqaArgs a) {
    int kh = blockIdx.x;
    int split = blockIdx.y;
    int b_slot = blockIdx.z;
    bool per_row = (a._pad & 0x40000) != 0;
    int num_batches = per_row ? 1 : max(1, (int)gridDim.z);
    int num_splits = max(1, a._pad & 0xFFFF);
    int group = a.n_heads / a.n_kv_heads;
    int sub_tokens = per_row ? 1 : a.tokens / num_batches;
    int row_base = b_slot * sub_tokens;
    int total_q = sub_tokens * group;
    lf_pdl_wait();
    if (kh >= a.n_kv_heads || split >= num_splits || sub_tokens <= 0 || total_q > 96 || a.head_dim != 128 || a.d_rel > 16) {
        lf_pdl_launch();
        return;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int kv_dim = a.n_kv_heads * 128;
    bool mslot_m1 = ((a._pad & 0x10000) != 0);
    bool mslot_cache = mslot_m1 || num_batches > 1;
    int base_pos = mslot_cache
        ? a.pos_ptr[b_slot]
        : (a.pos_ptr ? a.pos_ptr[0] : a.start_pos) + (per_row ? row_base : 0);
    const bf16_t* k_cache_ptr = mslot_cache ? ((const bf16_t* const*)a.k_cache)[b_slot] : a.k_cache;
    const bf16_t* v_cache_ptr = mslot_cache ? ((const bf16_t* const*)a.v_cache)[b_slot] : a.v_cache;

    int q_pos_min = base_pos;
    int q_pos_max = base_pos + sub_tokens - 1;
    int k_lo = a.is_local ? max(0, q_pos_min + 1 - a.sliding_window) : 0;
    int k_hi = q_pos_max;
    int total_k = k_hi - k_lo + 1;
    int num_tiles = (total_k + INK2_FA_KT - 1) / INK2_FA_KT;
    int split_k_cap = mslot_m1
        ? (base_pos + sub_tokens - k_lo)
        : ((num_batches == 1 && sub_tokens <= 24) ? (base_pos + 24 - k_lo) : total_k);
    int split_num_tiles = (split_k_cap + INK2_FA_KT - 1) / INK2_FA_KT;
    bool dyn_splits = (sub_tokens <= 24);
    int tiles_per_split = dyn_splits
        ? max(2, (split_num_tiles + num_splits - 1) / num_splits)
        : ((split_num_tiles + num_splits - 1) / num_splits);
    int eff_splits = dyn_splits
        ? min(num_splits, max(1, (split_num_tiles + tiles_per_split - 1) / tiles_per_split))
        : num_splits;
    if (split >= eff_splits) {
        if (a.v_conv == nullptr) lf_pdl_launch();
        return;
    }
    int t_lo = split * tiles_per_split;
    int t_hi = min(num_tiles, t_lo + tiles_per_split);

    __shared__ __align__(16) uint16_t s_e4m3_lut[256];
    if ((a.cache_is_ring & 2) != 0) {
        for (int li = (int)threadIdx.x; li < 256; li += (int)blockDim.x) {
            s_e4m3_lut[li] = (uint16_t)(lf_e4m3x2_to_bf16x2_u32((uint16_t)li) & 0xffffu);
        }
        __syncthreads();
    }

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;

    __shared__ __align__(128) bf16_t s_k[2][INK2_FA_KT][INK2_FA_LD];
    __shared__ __align__(128) bf16_t s_v[2][INK2_FA_KT][INK2_FA_LD];
    __shared__ __align__(16) uint4 s_rp4[128][2];

    float sm_scale = rsqrtf(128.f);
    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    if (t_lo < t_hi) {
        const bool is_ring = ((a.cache_is_ring & 1) != 0);
        const bool kv_fp8 = ((a.cache_is_ring & 2) != 0);
        uint8_t (*s_k_raw)[128] = (uint8_t (*)[128])&s_k[1][0][0];
        uint8_t (*s_v_raw)[128] = (uint8_t (*)[128])&s_v[1][0][0];
#if LF_ARCH >= 800
        const bool fast_global = ((a._pad & 0x200000) != 0);
        const bool async_fp8 = kv_fp8 && fast_global;
        const bool async_swa = !kv_fp8 && ((a._pad & 0x80000) != 0);
#else
        const bool fast_global = false;
        const bool async_fp8 = false;
        const bool async_swa = false;
#endif
        const bool use_fast_far = fast_global || ((a._pad & 0x80000) != 0);
        const bool va = (q_idx_a < total_q);
        const bool vb = (q_idx_b < total_q);
        const int q_pos_a = base_pos + (q_idx_a / group);
        const int q_pos_b = base_pos + (q_idx_b / group);

        auto issue_fp8_tile = [&](int ti_fetch) {
#if LF_ARCH >= 800
            int k_base = k_lo + ti_fetch * INK2_FA_KT;
            const uint8_t* gk_base = (const uint8_t*)k_cache_ptr;
            const uint8_t* gv_base = (const uint8_t*)v_cache_ptr;
            for (int j = (int)threadIdx.x; j < 256; j += (int)blockDim.x) {
                int kr = j >> 3;
                int c16 = (j & 7) * 16;
                int kp = k_base + kr;
                int kp_safe = min(kp, k_hi);
                int slot = (is_ring && kp_safe >= a.cache_cap) ? (kp_safe % a.cache_cap) : kp_safe;
                int64_t off = (int64_t)slot * kv_dim + kh * 128 + c16;
                uint32_t sk_a = lf_smem_u32(&s_k_raw[kr][c16]);
                uint32_t sv_a = lf_smem_u32(&s_v_raw[kr][c16]);
                if (kp <= k_hi) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sk_a), "l"(gk_base + off) : "memory");
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sv_a), "l"(gv_base + off) : "memory");
                } else {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(sk_a), "l"(gk_base + off) : "memory");
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(sv_a), "l"(gv_base + off) : "memory");
                }
            }
            lf_cp_async_commit();
#else
            (void)ti_fetch;
#endif
        };

        auto issue_bf16_tile = [&](int st, int ti_fetch) {
#if LF_ARCH >= 800
            int k_base = k_lo + ti_fetch * INK2_FA_KT;
            for (int i = (int)threadIdx.x; i < INK2_FA_KT * 16; i += (int)blockDim.x) {
                int kr = i >> 4;
                int c8 = (i & 15) * 8;
                int kp = k_base + kr;
                int kp_safe = min(kp, k_hi);
                int slot = (is_ring && kp_safe >= a.cache_cap) ? (kp_safe % a.cache_cap) : kp_safe;
                int64_t off = (int64_t)slot * kv_dim + kh * 128 + c8;
                uint32_t sk_a = lf_smem_u32(&s_k[st][kr][c8]);
                uint32_t sv_a = lf_smem_u32(&s_v[st][kr][c8]);
                if (kp <= k_hi) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sk_a), "l"(k_cache_ptr + off) : "memory");
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sv_a), "l"(v_cache_ptr + off) : "memory");
                } else {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(sk_a), "l"(k_cache_ptr + off) : "memory");
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" :: "r"(sv_a), "l"(v_cache_ptr + off) : "memory");
                }
            }
            lf_cp_async_commit();
#else
            (void)st;
            (void)ti_fetch;
#endif
        };

        if (async_fp8) {
            issue_fp8_tile(t_lo);
        } else if (async_swa) {
            issue_bf16_tile(0, t_lo);
        }

        uint32_t qf[8][4];
        auto ldq = [&](int qi, int d) -> uint32_t {
            if (qi >= total_q) return 0u;
            int tok_i = row_base + (qi / group);
            int head_i = kh * group + (qi % group);
            return *(const uint32_t*)(a.q_clipped + ((int64_t)tok_i * a.n_heads + head_i) * 128 + d);
        };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qf[ks][0] = ldq(q_idx_a, 16 * ks + 2 * t);
            qf[ks][1] = ldq(q_idx_b, 16 * ks + 2 * t);
            qf[ks][2] = ldq(q_idx_a, 16 * ks + 2 * t + 8);
            qf[ks][3] = ldq(q_idx_b, 16 * ks + 2 * t + 8);
        }

        auto load_rq = [&](int qi, uint4 (&dst)[2]) {
            if (qi >= total_q) return;
            int tok_i = row_base + (qi / group);
            int head_i = kh * group + (qi % group);
            const bf16_t* rr = a.r_clipped + ((int64_t)tok_i * a.n_heads + head_i) * a.d_rel;
            if (a.d_rel == 16) {
                dst[0] = __ldg((const uint4*)rr);
                dst[1] = __ldg((const uint4*)rr + 1);
            } else {
                uint32_t w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    if (d < a.d_rel) w[d >> 1] |= (uint32_t)(*(const uint16_t*)(rr + d)) << (16 * (d & 1));
                }
                dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
                dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
            }
        };

        for (int ti = t_lo; ti < t_hi; ++ti) {
            int step = ti - t_lo;
            int cur = async_swa ? (step & 1) : 0;
            int k0 = k_lo + ti * INK2_FA_KT;
            int d_base = max(0, q_pos_min - (k0 + INK2_FA_KT - 1));
            int d_end = min(a.rel_extent, q_pos_max - k0 + 1);
            int d_span = max(0, d_end - d_base);

            if (async_swa) {
                if (ti + 1 < t_hi) {
                    issue_bf16_tile((step + 1) & 1, ti + 1);
                }
            } else if (async_fp8) {
#if LF_ARCH >= 800
                lf_cp_async_wait<0>();
                __syncthreads();
                for (int j = (int)threadIdx.x; j < 256; j += (int)blockDim.x) {
                    int kr = j >> 3;
                    int c16 = (j & 7) * 16;
                    uint4 raw_k = *(const uint4*)&s_k_raw[kr][c16];
                    uint4 raw_v = *(const uint4*)&s_v_raw[kr][c16];
                    *(uint4*)&s_k[0][kr][c16] = ink2_unpack_fp8x8_to_bf16(make_uint2(raw_k.x, raw_k.y), INK2_KV_K_INV, s_e4m3_lut);
                    *(uint4*)&s_k[0][kr][c16 + 8] = ink2_unpack_fp8x8_to_bf16(make_uint2(raw_k.z, raw_k.w), INK2_KV_K_INV, s_e4m3_lut);
                    *(uint4*)&s_v[0][kr][c16] = ink2_unpack_fp8x8_to_bf16(make_uint2(raw_v.x, raw_v.y), INK2_KV_V_INV, s_e4m3_lut);
                    *(uint4*)&s_v[0][kr][c16 + 8] = ink2_unpack_fp8x8_to_bf16(make_uint2(raw_v.z, raw_v.w), INK2_KV_V_INV, s_e4m3_lut);
                }
#endif
            } else
#if LF_ARCH >= 800
            if (!kv_fp8) {
                issue_bf16_tile(0, ti);
            } else
#endif
            {
                for (int i = (int)threadIdx.x; i < INK2_FA_KT * 16; i += (int)blockDim.x) {
                    int kr = i >> 4;
                    int c8 = (i & 15) * 8;
                    int kp = k0 + kr;
                    if (kp <= k_hi) {
                        if (kv_fp8) {
                            int slot = (is_ring && kp >= a.cache_cap) ? (kp % a.cache_cap) : kp;
                            int64_t off = (int64_t)slot * kv_dim + kh * 128 + c8;
                            *(uint4*)&s_k[0][kr][c8] = ink2_load_fp8x8_to_bf16(k_cache_ptr, off, INK2_KV_K_INV, s_e4m3_lut);
                            *(uint4*)&s_v[0][kr][c8] = ink2_load_fp8x8_to_bf16(v_cache_ptr, off, INK2_KV_V_INV, s_e4m3_lut);
                        } else {
                            int slot = (is_ring && kp >= a.cache_cap) ? (kp % a.cache_cap) : kp;
                            int64_t off = (int64_t)slot * kv_dim + kh * 128 + c8;
                            *(uint4*)&s_k[0][kr][c8] = __ldg((const uint4*)(k_cache_ptr + off));
                            *(uint4*)&s_v[0][kr][c8] = __ldg((const uint4*)(v_cache_ptr + off));
                        }
                    } else {
                        *(uint4*)&s_k[0][kr][c8] = make_uint4(0, 0, 0, 0);
                        *(uint4*)&s_v[0][kr][c8] = make_uint4(0, 0, 0, 0);
                    }
                }
            }

            if (d_span > 0) {
                if (a.d_rel == 16) {
                    const uint4* rp_t4 = (const uint4*)(a.rel_proj + 16 * a.rel_extent);
                    for (int di = (int)threadIdx.x; di < d_span; di += (int)blockDim.x) {
                        int col = d_base + di;
                        s_rp4[di][0] = __ldg(rp_t4 + col * 2);
                        s_rp4[di][1] = __ldg(rp_t4 + col * 2 + 1);
                    }
                } else {
                    for (int di = (int)threadIdx.x; di < d_span; di += (int)blockDim.x) {
                        uint32_t w[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            if (d < a.d_rel) {
                                uint16_t bits = *(const uint16_t*)(a.rel_proj + (int64_t)d * a.rel_extent + (d_base + di));
                                w[d >> 1] |= (uint32_t)bits << (16 * (d & 1));
                            }
                        }
                        s_rp4[di][0] = make_uint4(w[0], w[1], w[2], w[3]);
                        s_rp4[di][1] = make_uint4(w[4], w[5], w[6], w[7]);
                    }
                }
            }
#if LF_ARCH >= 800
            if (async_swa) {
                if (ti + 1 < t_hi) {
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    lf_cp_async_wait<0>();
                }
            } else if (!kv_fp8) {
                lf_cp_async_wait<0>();
            }
#endif
            __syncthreads();
            if (async_fp8 && ti + 1 < t_hi) {
                issue_fp8_tile(ti + 1);
            }

            if (wid * 16 < total_q) {
                float s[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
                }
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                    for (int np = 0; np < 2; ++np) {
                        uint32_t b[4];
                        ink2_ldsm4_k(b, s_k[cur], 16 * np, 16 * ks);
                        ink2_mma_bf16_m16n8k16(s[2 * np], qf[ks], b[0], b[1]);
                        ink2_mma_bf16_m16n8k16(s[2 * np + 1], qf[ks], b[2], b[3]);
                    }
                }

                float m_tile[2] = {-FLT_MAX, -FLT_MAX};
                const bool fast_far = use_fast_far
                    && (d_span == 0)
                    && (k0 + 31 <= q_pos_min)
                    && (!a.is_local || (q_pos_max - k0 < a.sliding_window));
                if (fast_far) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            int r = c >> 1;
                            bool vq = (r == 0) ? va : vb;
                            float val = vq ? (s[nt][c] * sm_scale) : -FLT_MAX;
                            s[nt][c] = val;
                            if (vq) m_tile[r] = fmaxf(m_tile[r], val);
                        }
                    }
                } else {
                    uint4 r_qa[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
                    uint4 r_qb[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
                    if (d_span > 0) {
                        load_rq(q_idx_a, r_qa);
                        load_rq(q_idx_b, r_qb);
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            int kp = k0 + 8 * nt + 2 * t + (c & 1);
                            int r = c >> 1;
                            bool vq = (r == 0) ? va : vb;
                            int q_pos = (r == 0) ? q_pos_a : q_pos_b;
                            bool valid = vq && (kp <= q_pos) && (!a.is_local || (q_pos - kp < a.sliding_window));
                            if (!valid) {
                                s[nt][c] = -FLT_MAX;
                            } else {
                                int dist = q_pos - kp;
                                float rb = 0.f;
                                if (dist < a.rel_extent) {
                                    int di = dist - d_base;
                                    uint4 rp[2] = {s_rp4[di][0], s_rp4[di][1]};
                                    rb = ink2_dot16_rp(r == 0 ? r_qa : r_qb, rp, a.d_rel);
                                }
                                float val = s[nt][c] * sm_scale + rb;
                                s[nt][c] = val;
                                m_tile[r] = fmaxf(m_tile[r], val);
                            }
                        }
                    }
                }

#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
                    m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
                }

                float p_sum[2] = {0.f, 0.f};
                const bool skip_unit = ((a._pad & 0x100000) != 0);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float m_new = fmaxf(M[r], m_tile[r]);
                    if (skip_unit ? (m_new > M[r]) : (m_new > -FLT_MAX)) {
                        float alpha = (M[r] == -FLT_MAX) ? 0.f : expf(M[r] - m_new);
                        l[r] *= alpha;
#pragma unroll
                        for (int dp = 0; dp < 16; ++dp) {
                            o[dp][2 * r + 0] *= alpha;
                            o[dp][2 * r + 1] *= alpha;
                        }
                        M[r] = m_new;
                    }
                }

#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int r = c >> 1;
                        float sv = s[nt][c];
                        float pv = (sv > -FLT_MAX) ? expf(sv - M[r]) : 0.f;
                        s[nt][c] = pv;
                        p_sum[r] += pv;
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 1);
                    p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 2);
                    l[r] += p_sum[r];
                }

#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t pa[4] = {
                        ink2_pack_bf16x2(s[2 * kk][0], s[2 * kk][1]),
                        ink2_pack_bf16x2(s[2 * kk][2], s[2 * kk][3]),
                        ink2_pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                        ink2_pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                    };
#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        uint32_t b[4];
                        ink2_ldsm4_vt(b, s_v[cur], 16 * kk, 16 * dp);
                        ink2_mma_bf16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                        ink2_mma_bf16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qi = (r == 0) ? q_idx_a : q_idx_b;
        if (qi < total_q) {
            int tok_i = row_base + (qi / group);
            int head_i = kh * group + (qi % group);
            if (eff_splits == 1) {
                bf16_t* y_row = a.out + ((int64_t)tok_i * a.n_heads + head_i) * 128;
                if (l[r] > 0.f) {
                    float lse = M[r] + logf(l[r]);
                    float sink = lf_bf(a.sink_raw[(int64_t)tok_i * a.n_heads + head_i]);
                    float sink_sig = 1.f / (1.f + expf(-(lse - sink)));
                    float inv_l = sink_sig / l[r];
                    const bf16_t* g_row = a.gate_raw + ((int64_t)tok_i * a.n_heads + head_i) * 128;
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int d = 8 * nt + 2 * t;
                        uint32_t gu = *(const uint32_t*)(g_row + d);
                        const bf16_t* gp = (const bf16_t*)&gu;
                        float g0 = 1.f / (1.f + expf(-lf_bf(gp[0])));
                        float g1 = 1.f / (1.f + expf(-lf_bf(gp[1])));
                        *(uint32_t*)(y_row + d) = ink2_pack_bf16x2(
                            o[nt][2 * r + 0] * g0 * inv_l,
                            o[nt][2 * r + 1] * g1 * inv_l
                        );
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int d = 8 * nt + 2 * t;
                        *(uint32_t*)(y_row + d) = 0u;
                    }
                }
            } else {
                float* dst = ((float*)a.k_conv) + (((int64_t)tok_i * a.n_heads + head_i) * num_splits + split) * 130;
                if (t == 0) {
                    dst[0] = M[r];
                    dst[1] = l[r];
                }
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    int d = 8 * nt + 2 * t;
                    dst[2 + d + 0] = o[nt][2 * r + 0];
                    dst[2 + d + 1] = o[nt][2 * r + 1];
                }
            }
        }
    }

    // Optional inline Split-K combine when `a.v_conv != nullptr` (`uint32_t ctrs[b_cnt * n_kv_heads]`):
    if (eff_splits > 1 && a.v_conv != nullptr) {
        __shared__ int s_is_last;
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            uint32_t* ctrs = (uint32_t*)a.v_conv;
            int ctr_idx = b_slot * a.n_kv_heads + kh;
            uint32_t prev;
#if LF_ARCH >= 700
            asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(ctrs + ctr_idx) : "memory");
#else
            prev = atomicAdd(ctrs + ctr_idx, 1u);
#endif
            if (prev + 1u == (uint32_t)eff_splits) {
                atomicExch(ctrs + ctr_idx, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (s_is_last) {
            __threadfence();
            lf_pdl_launch();
            const int n_warps = max(1, (int)(blockDim.x >> 5));
            const int d4 = lane * 4;
            for (int qi = wid; qi < total_q; qi += n_warps) {
                int tok_i = row_base + (qi / group);
                int head_i = kh * group + (qi % group);
                const volatile float* pbase = ((const volatile float*)a.k_conv)
                    + ((int64_t)tok_i * a.n_heads + head_i) * num_splits * 130;
                float m_tot = -FLT_MAX;
                for (int sp = 0; sp < eff_splits; ++sp) {
                    float ls = pbase[sp * 130 + 1];
                    if (ls > 0.f) m_tot = fmaxf(m_tot, pbase[sp * 130 + 0]);
                }
                float l_tot = 0.f;
                float o4[4] = {0.f, 0.f, 0.f, 0.f};
                for (int sp = 0; sp < eff_splits; ++sp) {
                    float ls = pbase[sp * 130 + 1];
                    if (ls > 0.f) {
                        float sc = expf(pbase[sp * 130 + 0] - m_tot);
                        l_tot += ls * sc;
                        o4[0] = fmaf(pbase[sp * 130 + 2 + d4 + 0], sc, o4[0]);
                        o4[1] = fmaf(pbase[sp * 130 + 2 + d4 + 1], sc, o4[1]);
                        o4[2] = fmaf(pbase[sp * 130 + 2 + d4 + 2], sc, o4[2]);
                        o4[3] = fmaf(pbase[sp * 130 + 2 + d4 + 3], sc, o4[3]);
                    }
                }
                bf16_t* dst_row = a.out + ((int64_t)tok_i * a.n_heads + head_i) * 128 + d4;
                if (l_tot > 0.f) {
                    float lse = m_tot + logf(l_tot);
                    float sink = lf_bf(__ldg(a.sink_raw + (int64_t)tok_i * a.n_heads + head_i));
                    float inv_l = (1.f / (1.f + expf(-(lse - sink)))) / l_tot;
                    uint2 gu = __ldg((const uint2*)(a.gate_raw + ((int64_t)tok_i * a.n_heads + head_i) * 128 + d4));
                    const bf16_t* gp = (const bf16_t*)&gu;
                    uint2 out_u;
                    bf16_t* yp = (bf16_t*)&out_u;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float g_sig = 1.f / (1.f + expf(-lf_bf(gp[j])));
                        yp[j] = lf_tobf(o4[j] * g_sig * inv_l);
                    }
                    *(uint2*)dst_row = out_u;
                } else {
                    *(uint2*)dst_row = make_uint2(0u, 0u);
                }
            }
        }
        return;
    }
    lf_pdl_launch();
}
