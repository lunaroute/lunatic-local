// Qwen4 (`sm_120a`) Qwen Sparse Attention (QSA) + Lightning k-pool Indexer kernels:
//   - `q4_qsa_prep_append`: splits packed `[Q|gate (16*512) | K (2*256) | V (2*256) | idx_Q (4*128) | idx_K (128)]`,
//     applies per-head RMSNorm + NEOX partial RoPE (`rotary_dim = 64`, `theta = 1e7`),
//     appends K/V to FP8 E4M3 (with per-head FP16 scale) or BF16 cache,
//     and updates `idx_k_tail` + pooled `idx_k_pool` (FP8 E4M3) whenever `(pos + 1) % kpool == 0`!
//   - `q4_qsa_indexer_score` + `q4_qsa_indexer_topk`: scores all visible compressed pools (`ReLU(q·k) / sqrt(128)`)
//     and selects top `512` pools (`2048` tokens) + incomplete tail when `n_pool_vis > 512` (skips instantly when <= 512!).
//   - `q4_qsa_attend_splitk` + `q4_qsa_splitk_reduce`: Split-K sparse/dense GQA attention (`16` Q heads, `2` KV heads,
//     `hd = 256`, FP8 or BF16 KV cache) + fused `* sigmoid(gate)` output!
#include "qwen4_common.cuh"

// 1. QSA Prep + KV Cache Append + Indexer Pool Update:
//    Packed layout per token (`qsa_pack_cols = nh*2*hd + nkv*hd + nkv*hd + idx_nh*idx_hd + idx_hd` = `9856`):
//      - `[0 .. nh*2*hd)`: interleaved `[q_h (hd) | gate_h (hd)]` for `h = 0..nh-1`
//      - `[nh*2*hd .. nh*2*hd + nkv*hd)`: K
//      - `[+nkv*hd .. +2*nkv*hd)`: V
//      - `[+idx_nh*idx_hd)`: idx_Q (`4 * 128`)
//      - `[+idx_hd)`: idx_K_raw (`128`)
//    grid = [nh + nkv + idx_nh + 1, M, 1] = [23, M, 1], block = [256, 1, 1].
LF_KERNEL(q4_qsa_prep_append, Q4QsaPrepArgs) {
    lf_pdl_wait();
    int blk = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int nh = a.nh;       // 16
    int nkv = a.nkv;     // 2
    int hd = a.hd;       // 256
    int inh = a.idx_nh;  // 4
    int ihd = a.idx_hd;  // 128
    int rdim = a.rotary_dim; // 64
    int rhalf = rdim >> 1;   // 32

    int pos = a.batched
        ? a.d_pos[m]
        : ((a.d_pos ? a.d_pos[0] : a.start_pos) + m);

    int q_tot = nh * 2 * hd;
    int kv_tot = nkv * hd;
    int iq_tot = inh * ihd;
    int pack_cols = q_tot + 2 * kv_tot + iq_tot + ihd;
    const bf16_t* row = a.qkv_idx + (int64_t)m * pack_cols;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];

    // A) Q heads + gate copy
    if (blk < nh) {
        int h = blk;
        const bf16_t* q_src = row + h * 2 * hd;
        const bf16_t* g_src = q_src + hd;
        bf16_t* q_dst = a.q_out + ((int64_t)m * nh + h) * hd;
        bf16_t* g_dst = a.gate_out + ((int64_t)m * nh + h) * hd;

        float v = (tid < hd) ? lf_bf(q_src[tid]) : 0.f;
        if (tid < hd) g_dst[tid] = g_src[tid];
        float ss = lf_block_sum<8>(v * v, s_red);
        float rrms = rsqrtf(ss / (float)hd + a.eps);
        if (tid < hd) {
            s_buf[tid] = v * rrms * __ldg(a.q_norm + tid);
        }
        __syncthreads();
        if (tid < rhalf) {
            float ang = (float)pos * q4_rope_theta(tid, rdim, a.rope_theta);
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + rhalf];
            q_dst[tid] = lf_tobf(fmaf(x0, c, -x1 * s));
            q_dst[tid + rhalf] = lf_tobf(fmaf(x0, s, x1 * c));
        } else if (tid >= rdim && tid < hd) {
            q_dst[tid] = lf_tobf(s_buf[tid]);
        }
        lf_pdl_launch();
        return;
    }

    // Resolve per-slot KV pointers if batched
    void* k_cache = a.k_cache;
    void* v_cache = a.v_cache;
    __half* kv_scales = a.kv_scales;
    float* idx_k_tail = a.idx_k_tail;
    void* hot_k = a.hot_k;
    void* hot_v = a.hot_v;
    __half* hot_scales = a.hot_scales;
    if (a.batched) {
        const uint64_t* sb = a.slot_kv_base + (int64_t)m * 8;
        k_cache = (void*)sb[0];
        v_cache = (void*)sb[1];
        kv_scales = (__half*)sb[2];
        idx_k_tail = (float*)sb[3];
        hot_k = (void*)sb[5];
        hot_v = (void*)sb[6];
        hot_scales = (__half*)sb[7];
    }

    // B) K & V heads -> QK norm + RoPE(K) + append to KV cache (FP8 or BF16)
    if (blk < nh + nkv) {
        int kh = blk - nh;
        const bf16_t* k_src = row + q_tot + kh * hd;
        const bf16_t* v_src = row + q_tot + kv_tot + kh * hd;

        float kv = (tid < hd) ? lf_bf(k_src[tid]) : 0.f;
        float ss = lf_block_sum<8>(kv * kv, s_red);
        float rrms = rsqrtf(ss / (float)hd + a.eps);
        if (tid < hd) {
            s_buf[tid] = kv * rrms * __ldg(a.k_norm + tid);
        }
        __syncthreads();

        float k_fin = 0.f;
        if (tid < rhalf) {
            float ang = (float)pos * q4_rope_theta(tid, rdim, a.rope_theta);
            float c, s;
            __sincosf(ang, &s, &c);
            k_fin = fmaf(s_buf[tid], c, -s_buf[tid + rhalf] * s);
        } else if (tid < rdim) {
            int j = tid - rhalf;
            float ang = (float)pos * q4_rope_theta(j, rdim, a.rope_theta);
            float c, s;
            __sincosf(ang, &s, &c);
            k_fin = fmaf(s_buf[j], s, s_buf[tid] * c);
        } else if (tid < hd) {
            k_fin = s_buf[tid];
        }
        float v_fin = (tid < hd) ? lf_bf(v_src[tid]) : 0.f;

        if (a.kv_fp8) {
            float km = lf_warp_max(fabsf(k_fin));
            float vm = lf_warp_max(fabsf(v_fin));
            int wid = tid >> 5;
            if ((tid & 31) == 0) s_red[wid] = km;
            __syncthreads();
            float k_amax = 0.f;
            for (int w = 0; w < 8; ++w) k_amax = fmaxf(k_amax, s_red[w]);
            __syncthreads();
            if ((tid & 31) == 0) s_red[wid] = vm;
            __syncthreads();
            float v_amax = 0.f;
            for (int w = 0; w < 8; ++w) v_amax = fmaxf(v_amax, s_red[w]);

            float k_sc = fmaxf(k_amax / 448.f, 1e-6f);
            float v_sc = fmaxf(v_amax / 448.f, 1e-6f);
            bool has_hot = (hot_k != nullptr && a.hot_cap > 0);
            int hpos = has_hot ? (pos & (a.hot_cap - 1)) : 0;
            if (tid < hd) {
                uint8_t kq = q4_e4m3_from_f32_sat(k_fin / k_sc);
                uint8_t vq = q4_e4m3_from_f32_sat(v_fin / v_sc);
                uint8_t* kd_p = ((uint8_t*)k_cache) + ((int64_t)pos * nkv + kh) * hd;
                uint8_t* vd_p = ((uint8_t*)v_cache) + ((int64_t)pos * nkv + kh) * hd;
                kd_p[tid] = kq;
                vd_p[tid] = vq;
                if (has_hot) {
                    (((uint8_t*)hot_k) + ((int64_t)hpos * nkv + kh) * hd)[tid] = kq;
                    (((uint8_t*)hot_v) + ((int64_t)hpos * nkv + kh) * hd)[tid] = vq;
                }
            }
            if (tid == 0) {
                __half ksh = __float2half_rn(k_sc);
                __half vsh = __float2half_rn(v_sc);
                kv_scales[(int64_t)pos * (2 * nkv) + kh] = ksh;
                kv_scales[(int64_t)pos * (2 * nkv) + nkv + kh] = vsh;
                if (has_hot && hot_scales != nullptr) {
                    hot_scales[(int64_t)hpos * (2 * nkv) + kh] = ksh;
                    hot_scales[(int64_t)hpos * (2 * nkv) + nkv + kh] = vsh;
                }
            }
        } else if (tid < hd) {
            bf16_t kb = lf_tobf(k_fin);
            bf16_t vb = lf_tobf(v_fin);
            bf16_t* kd_p = ((bf16_t*)k_cache) + ((int64_t)pos * nkv + kh) * hd;
            bf16_t* vd_p = ((bf16_t*)v_cache) + ((int64_t)pos * nkv + kh) * hd;
            kd_p[tid] = kb;
            vd_p[tid] = vb;
            if (hot_k != nullptr && a.hot_cap > 0) {
                int hpos = pos & (a.hot_cap - 1);
                (((bf16_t*)hot_k) + ((int64_t)hpos * nkv + kh) * hd)[tid] = kb;
                (((bf16_t*)hot_v) + ((int64_t)hpos * nkv + kh) * hd)[tid] = vb;
            }
        }
        lf_pdl_launch();
        return;
    }

    // C) Indexer Q heads (`idx_nh = 4`, `idx_hd = 128`)
    if (blk < nh + nkv + inh) {
        int ih = blk - (nh + nkv);
        if (tid < ihd) {
            const bf16_t* iq_src = row + q_tot + 2 * kv_tot + ih * ihd;
            float v = lf_bf(iq_src[tid]);
            float ss = lf_warp_sum(v * v);
            int wid = tid >> 5;
            if ((tid & 31) == 0) s_red[wid] = ss;
        }
        __syncthreads();
        if (tid < ihd) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            float rrms = rsqrtf(tot / (float)ihd + a.eps);
            const bf16_t* iq_src = row + q_tot + 2 * kv_tot + ih * ihd;
            s_buf[tid] = lf_bf(iq_src[tid]) * rrms * __ldg(a.idx_q_norm + tid);
        }
        __syncthreads();
        bf16_t* iq_dst = a.idx_q_out + ((int64_t)m * inh + ih) * ihd;
        if (tid < rhalf) {
            float ang = (float)pos * q4_rope_theta(tid, rdim, a.rope_theta);
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_buf[tid];
            float x1 = s_buf[tid + rhalf];
            iq_dst[tid] = lf_tobf(fmaf(x0, c, -x1 * s));
            iq_dst[tid + rhalf] = lf_tobf(fmaf(x0, s, x1 * c));
        } else if (tid >= rdim && tid < ihd) {
            iq_dst[tid] = lf_tobf(s_buf[tid]);
        }
        lf_pdl_launch();
        return;
    }

    // D) Indexer K raw write into tail buffer (note: pool completion runs in `q4_qsa_pool_update` after prep
    //    so multi-token chunks `M > 1` never race across tokens in the same 4-token pool!).
    //    The ring modulus must exceed the rows one launch appends for a slot plus `kpool - 1`;
    //    batched keeps `tail_cap` as `max_pools` for the pool->pscale offset, so the host passes the
    //    ring row count in `start_pos` (batched never reads it as a position).
    if (tid < ihd) {
        const bf16_t* ik_src = row + q_tot + 2 * kv_tot + iq_tot;
        int slot_t = pos % a.tail_cap;
        idx_k_tail[(int64_t)slot_t * ihd + tid] = lf_bf(ik_src[tid]);
    }
    lf_pdl_launch();
}

// 2. QSA Indexer Pool Update (runs right after `q4_qsa_prep_append`, zero cross-token races!):
//    For each token `m in 0..M`, if `(pos + 1) % kpool == 0`, averages the `kpool` raw keys in `idx_k_tail`,
//    applies RMSNorm(`idx_k_norm`) + NEOX partial RoPE at `first_pos = pos - (kpool - 1)`,
//    and writes FP8 E4M3 + FP16 scale into `idx_k_pool[pos / kpool]`.
//    grid = [M, 1, 1], block = [128, 1, 1].
LF_KERNEL(q4_qsa_pool_update, Q4QsaPrepArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.x;
    if (m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int pos = a.batched
        ? a.d_pos[m]
        : ((a.d_pos ? a.d_pos[0] : a.start_pos) + m);
    int kp = a.kpool;
    if (((pos + 1) % kp) != 0) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int ihd = a.idx_hd; // 128
    int rdim = a.rotary_dim;
    int rhalf = rdim >> 1;
    if (tid >= ihd) {
        lf_pdl_launch();
        return;
    }

    const float* idx_k_tail = a.idx_k_tail;
    uint8_t* idx_k_pool = a.idx_k_pool;
    __half* idx_k_pscale = a.idx_k_pscale;
    if (a.batched) {
        const uint64_t* sb = a.slot_kv_base + (int64_t)m * 8;
        idx_k_tail = (const float*)sb[3];
        idx_k_pool = (uint8_t*)sb[4];
        auto scale_offset = (uint8_t*)a.idx_k_pscale - a.idx_k_pool;
        idx_k_pscale = (__half*)(idx_k_pool + scale_offset);
    }

    int first_pos = pos - (kp - 1);
    float mean = 0.f;
    for (int j = 0; j < kp; ++j) {
        int s = (first_pos + j) % a.tail_cap;
        mean += idx_k_tail[(int64_t)s * ihd + tid];
    }
    mean *= (1.f / (float)kp);

    __shared__ float s_buf[128];
    __shared__ float s_red[4];
    float ss = lf_block_sum<4>(mean * mean, s_red);
    float rrms = rsqrtf(ss / (float)ihd + a.eps);
    s_buf[tid] = mean * rrms * __ldg(a.idx_k_norm + tid);
    __syncthreads();

    float k_fin = s_buf[tid];
    if (tid < rhalf) {
        float ang = (float)first_pos * q4_rope_theta(tid, rdim, a.rope_theta);
        float c, s;
        __sincosf(ang, &s, &c);
        k_fin = fmaf(s_buf[tid], c, -s_buf[tid + rhalf] * s);
    } else if (tid < rdim) {
        int j = tid - rhalf;
        float ang = (float)first_pos * q4_rope_theta(j, rdim, a.rope_theta);
        float c, s;
        __sincosf(ang, &s, &c);
        k_fin = fmaf(s_buf[j], s, s_buf[tid] * c);
    }

    float lm = lf_warp_max(fabsf(k_fin));
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_red[wid] = lm;
    __syncthreads();
    float amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    float sc = fmaxf(amax / 448.f, 1e-6f);
    int pool_idx = pos / kp;
    idx_k_pool[(int64_t)pool_idx * ihd + tid] = q4_e4m3_from_f32_sat(k_fin / sc);
    if (tid == 0) {
        idx_k_pscale[pool_idx] = __float2half_rn(sc);
    }
    lf_pdl_launch();
}

template <int HEAD_STRIDE>
LF_DEV float q4_qsa_pool_score(const float* q, uint32_t k4, float scale) {
    const uint32_t lo = q4_e4m3x2_to_f16x2((uint16_t)k4);
    const uint32_t hi = q4_e4m3x2_to_f16x2((uint16_t)(k4 >> 16));
    const __half* x = (const __half*)&lo;
    const __half* y = (const __half*)&hi;
    const float k0 = __half2float(x[0]) * scale, k1 = __half2float(x[1]) * scale;
    const float k2 = __half2float(y[0]) * scale, k3 = __half2float(y[1]) * scale;
    float total = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* v = q + h * HEAD_STRIDE;
        const float d = fmaf(v[0], k0, fmaf(v[1], k1, fmaf(v[2], k2, v[3] * k3)));
        total += fmaxf(lf_warp_sum(d), 0.f) * 0.0883883476f;
    }
    return total;
}

// 3. QSA Indexer Pool Scoring (only active when `n_pool_vis > top_pools`; returns immediately otherwise!):
//    Each warp scores 1 pool `p` against all `4` indexer Q heads (`ReLU(dot) / sqrt(128)`).
//    grid = [ceil(max_pools_vis / 8), M, 1], block = [256, 1, 1].
LF_KERNEL(q4_qsa_indexer_score, Q4QsaAttendArgs) {
    __shared__ float s_iq[4 * 128];
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int pos = a.batched ? a.d_pos[m] : ((a.d_pos ? a.d_pos[0] : a.start_pos) + m);
    int n_pool_vis = (pos + 1) / a.kpool;
    if (n_pool_vis <= a.top_pools) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            a.sel_counts[m] = -1; // dense causal 0..=pos!
        }
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const bf16_t* iq_m = a.idx_q_in + (int64_t)m * (a.idx_nh * a.idx_hd);
    for (int i = tid; i < 4 * 128; i += 256) {
        s_iq[i] = lf_bf(iq_m[i]);
    }
    __syncthreads();

    const uint8_t* pool_ptr = a.idx_k_pool;
    const __half* psc_ptr = a.idx_k_pscale;
    if (a.batched) {
        const uint64_t* sb = a.slot_kv_base + (int64_t)m * 8;
        pool_ptr = (const uint8_t*)sb[4];
        psc_ptr = (const __half*)(pool_ptr + (int64_t)a.scores_stride * a.idx_hd);
    }

    int p = (int)blockIdx.x * 8 + wid;
    if (p < n_pool_vis) {
        uint32_t k4 = __ldg((const uint32_t*)(pool_ptr + (int64_t)p * 128 + lane * 4));
        float psc = __half2float(__ldg(psc_ptr + p));
        float total = q4_qsa_pool_score<128>(s_iq + lane * 4, k4, psc);
        if (lane == 0) {
            a.pool_scores[(int64_t)m * a.scores_stride + p] = total;
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(q4_qsa_indexer_score_decode, Q4QsaAttendArgs) {
    lf_pdl_wait();
    const int m = blockIdx.y;
    const int pos = (a.d_pos ? a.d_pos[0] : a.start_pos) + m;
    const int n = (pos + 1) / 4;
    const int first = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n <= a.top_pools || first >= n) {
        if (n <= a.top_pools && blockIdx.x == 0 && threadIdx.x == 0) a.sel_counts[m] = -1;
        lf_pdl_launch();
        return;
    }
    const int lane = threadIdx.x & 31;
    float q[4 * 4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint2 raw = __ldg((const uint2*)(a.idx_q_in + (m * 4 + h) * 128 + lane * 4));
#pragma unroll
        for (int j = 0; j < 4; ++j) q[h * 4 + j] = lf_bf(((const bf16_t*)&raw)[j]);
    }
    for (int p = first; p < n; p += gridDim.x * 8) {
        const uint32_t k4 = __ldg((const uint32_t*)(a.idx_k_pool + (int64_t)p * 128 + lane * 4));
        const float total = q4_qsa_pool_score<4>(q, k4, __half2float(__ldg(a.idx_k_pscale + p)));
        if (lane == 0) a.pool_scores[(int64_t)m * a.scores_stride + p] = total;
    }
    lf_pdl_launch();
}

// 4. QSA Indexer Top-512 Selection via fast 1-CTA radix/histogram threshold + exact emit:
//    Finds the 512th largest score in `pool_scores[m, 0..n_pool_vis]` using a 2-pass 256-bin
//    IEEE-754 monotone float histogram (O(n_pool_vis / 256) in < 10 us even at 256K pools = 1M ctx!).
//    Emits all `top_pools * kpool` selected positions + incomplete tail into `sel_indices[m]`
//    and writes total count to `sel_counts[m]`.
//    grid = [M, 1, 1], block = [256, 1, 1].
LF_KERNEL(q4_qsa_indexer_topk, Q4QsaAttendArgs) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_woff[8];
    __shared__ uint32_t s_eq_cnt[8];
    __shared__ uint32_t s_eq_off[8];
    __shared__ uint32_t s_lo_key;
    __shared__ uint32_t s_eq_rem;

    lf_pdl_wait();
    int m = (int)blockIdx.x;
    if (m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int pos = a.batched ? a.d_pos[m] : ((a.d_pos ? a.d_pos[0] : a.start_pos) + m);
    int n_pool_vis = (pos + 1) / a.kpool;
    if (n_pool_vis <= a.top_pools) {
        if (threadIdx.x == 0) a.sel_counts[m] = -1;
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x;
    const float* sc = a.pool_scores + (int64_t)m * a.scores_stride;
    int target_k = a.top_pools; // 512

    // 4-byte radix descent from MSB (shift=24) to LSB (shift=0) on monotone float key
    // (descending order: larger key = higher score)
    uint32_t prefix_key = 0u;
    int rem_k = target_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int p = tid; p < n_pool_vis; p += 256) {
            uint32_t key = lf_f32_mono_key(sc[p]);
            if ((key & mask) == prefix_key) {
                uint32_t bin = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();
        // Reverse prefix sum (bin 255 down to 0) in thread 0 (256 iterations = ~0.3 us)
        if (tid == 0) {
            uint32_t run = 0u;
            uint32_t chosen_bin = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (run + c >= (uint32_t)rem_k) {
                    chosen_bin = (uint32_t)b;
                    s_eq_rem = (uint32_t)rem_k - run;
                    break;
                }
                run += c;
            }
            s_lo_key = prefix_key | (chosen_bin << shift);
        }
        __syncthreads();
        prefix_key = s_lo_key;
        rem_k = (int)s_eq_rem;
    }

    uint32_t thresh_key = prefix_key;
    uint32_t rem_eq = (uint32_t)rem_k;
    int32_t* dst = a.sel_indices + (int64_t)m * a.sel_stride;
    int kp = a.kpool;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t lane_mask = (1u << lane) - 1u;

    // Single deterministic ascending pass (lowest pool index wins ties, strictly sorted ascending!)
    uint32_t wr = 0u;
    uint32_t eq_seen = 0u;
    for (int base = 0; base < n_pool_vis && (int)wr < target_k; base += 256) {
        int p = base + tid;
        bool in_p = (p < n_pool_vis);
        uint32_t key = in_p ? lf_f32_mono_key(sc[p]) : 0u;
        bool is_gt = in_p && (key > thresh_key);
        bool is_eq = in_p && (key == thresh_key);

        uint32_t eq_m = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) s_eq_cnt[wid] = __popc(eq_m);
        __syncthreads();
        if (wid == 0) {
            uint32_t c = (lane < 8) ? s_eq_cnt[lane] : 0u;
            uint32_t s = c;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xffffffffu, s, off);
                if (lane >= off) s += prev;
            }
            if (lane < 8) s_eq_off[lane] = s - c;
        }
        __syncthreads();
        uint32_t eq_rank = eq_seen + s_eq_off[wid] + (uint32_t)__popc(eq_m & lane_mask);
        uint32_t chunk_eq = s_eq_off[7] + s_eq_cnt[7];
        bool take = is_gt || (is_eq && eq_rank < rem_eq);

        uint32_t tk_m = __ballot_sync(0xffffffffu, take);
        if (lane == 0) s_wcnt[wid] = __popc(tk_m);
        __syncthreads();
        if (wid == 0) {
            uint32_t c = (lane < 8) ? s_wcnt[lane] : 0u;
            uint32_t s = c;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t prev = __shfl_up_sync(0xffffffffu, s, off);
                if (lane >= off) s += prev;
            }
            if (lane < 8) s_woff[lane] = s - c;
        }
        __syncthreads();
        if (take) {
            uint32_t idx = wr + s_woff[wid] + (uint32_t)__popc(tk_m & lane_mask);
            if ((int)idx < target_k) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < kp) dst[(int)idx * kp + j] = p * kp + j;
                }
            }
        }
        wr += s_woff[7] + s_wcnt[7];
        eq_seen += chunk_eq;
        __syncthreads();
    }

    // Pass C: append incomplete tail tokens `[n_pool_vis * kpool ..= pos]`
    if (tid == 0) {
        int n_sel = min((int)wr, target_k) * kp;
        for (int t = n_pool_vis * kp; t <= pos; ++t) {
            dst[n_sel++] = t;
        }
        a.sel_counts[m] = n_sel;
    }
    lf_pdl_launch();
}

LF_KERNEL(q4_qsa_indexer_topk_decode, Q4QsaAttendArgs) {
    __shared__ unsigned hist[256], pivot, remaining, finished;
    __shared__ uint2 counts[8];
    lf_pdl_wait();
    const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pos = (a.d_pos ? a.d_pos[0] : a.start_pos) + m;
    const int n = (pos + 1) / 4;
    if (n <= a.top_pools) {
        if (tid == 0) a.sel_counts[m] = -1;
        lf_pdl_launch();
        return;
    }

    constexpr unsigned all = 0xffffffffu;
    const float* scores = a.pool_scores + (int64_t)m * a.scores_stride;
    const unsigned target = a.top_pools;
    unsigned rank = target, prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int p = tid; p < n; p += 256) {
            unsigned key = lf_f32_mono_key(scores[p]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();

        unsigned bin = hist[255 - tid], through = bin;
#pragma unroll
        for (int off = 1; off < 32; off *= 2) {
            unsigned prev = __shfl_up_sync(all, through, off);
            if (lane >= off) through += prev;
        }
        if (lane == 31) counts[warp].x = through;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 7; ++w) if (w < warp) through += counts[w].x;
        if (through - bin < rank && rank <= through) {
            pivot = prefix | ((255u - tid) << shift);
            remaining = rank - (through - bin);
            finished = through == rank;
        }
        __syncthreads();
        prefix = pivot;
        rank = remaining;
        mask |= 255u << shift;
        if (finished) break;
    }

    constexpr int strips = 8;
    const unsigned bit = 1u << lane, before = bit - 1;
    int* dst = a.sel_indices + (int64_t)m * a.sel_stride;
    unsigned greater = 0, equal = 0;
    for (int base = 0; base < n && greater + min(equal, rank) < target; base += 256 * strips) {
        const int start = base + warp * 32 * strips;
        unsigned above[strips], tied[strips], ng = 0, ne = 0;
#pragma unroll
        for (int i = 0; i < strips; ++i) {
            int p = start + i * 32 + lane;
            unsigned key = p < n ? lf_f32_mono_key(scores[p]) : 0u;
            above[i] = __ballot_sync(all, p < n && key > prefix);
            tied[i] = __ballot_sync(all, p < n && key == prefix);
            ng += __popc(above[i]);
            ne += __popc(tied[i]);
        }
        if (lane == 0) counts[warp] = make_uint2(ng, ne);
        __syncthreads();

        unsigned g = greater, e = equal;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint2 c = counts[w];
            if (w < warp) { g += c.x; e += c.y; }
            greater += c.x;
            equal += c.y;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < strips; ++i) {
            unsigned tie_rank = e + __popc(tied[i] & before);
            unsigned index = g + __popc(above[i] & before) + min(tie_rank, rank);
            if ((above[i] & bit) || ((tied[i] & bit) && tie_rank < rank)) {
                int first = (start + i * 32 + lane) * 4;
                reinterpret_cast<int4*>(dst)[index] = make_int4(first, first + 1, first + 2, first + 3);
            }
            g += __popc(above[i]);
            e += __popc(tied[i]);
        }
    }
    if (tid == 0) {
        int len = target * 4;
        for (int t = n * 4; t <= pos; ++t) dst[len++] = t;
        a.sel_counts[m] = len;
    }
    lf_pdl_launch();
}

// 5. QSA Split-K Attention (supports both dense causal when `sel_counts[m] < 0` and sparse top-2048 when `>= 0`!):
//    One CTA per `(kv_head, split, m)`!
//    `blockDim.x = 256` (8 warps = 8 Q heads per KV head, exact `16 / 2 = 8` GQA group!).
//    Each warp holds 1 Q head (`hd = 256`, 8 floats/lane) in registers and streams K/V keys in `split`!
//    grid = [nkv * num_splits, M, 1], block = [256, 1, 1].
LF_KERNEL(q4_qsa_attend_splitk, Q4QsaAttendArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7 -> Q head offset inside KV group!
    int lane = tid & 31;  // 0..31 -> 8 dims/lane = 256!

    int nkv = a.nkv; // 2
    int nh = a.nh;   // 16
    int gqa = nh / nkv; // 8
    int hd = a.hd;   // 256
    int n_sp = a.num_splits;
    int kh = (int)blockIdx.x / n_sp;
    int sp = (int)blockIdx.x % n_sp;
    if (kh >= nkv) {
        lf_pdl_launch();
        return;
    }
    int qh = kh * gqa + wid;
    const bool active_q = (wid < gqa && qh < nh);

    int pos = a.batched ? a.d_pos[m] : ((a.d_pos ? a.d_pos[0] : a.start_pos) + m);
    int scnt = a.sel_counts ? a.sel_counts[m] : -1;
    bool is_sparse = (scnt >= 0);
    int total_keys = is_sparse ? scnt : (pos + 1);

    int chunk = (total_keys + n_sp - 1) / n_sp;
    int k_beg = sp * chunk;
    int k_end = min(total_keys, k_beg + chunk);

    float* lse_dst = active_q ? (a.split_lse + (((int64_t)m * nh + qh) * n_sp + sp) * 2) : nullptr;
    float* acc_dst = active_q ? (a.split_acc + (((int64_t)m * nh + qh) * n_sp + sp) * hd) : nullptr;

    if (k_beg >= k_end) {
        if (active_q) {
            if (lane == 0) {
                lse_dst[0] = -FLT_MAX;
                lse_dst[1] = 0.f;
            }
            for (int u = 0; u < 8; ++u) acc_dst[lane * 8 + u] = 0.f;
        }
        lf_pdl_launch();
        return;
    }

    const void* k_cache = a.k_cache;
    const void* v_cache = a.v_cache;
    const __half* kv_scales = a.kv_scales;
    const void* hot_k = a.hot_k;
    const void* hot_v = a.hot_v;
    const __half* hot_scales = a.hot_scales;
    if (a.batched) {
        const uint64_t* sb = a.slot_kv_base + (int64_t)m * 8;
        k_cache = (const void*)sb[0];
        v_cache = (const void*)sb[1];
        kv_scales = (const __half*)sb[2];
        hot_k = (const void*)sb[5];
        hot_v = (const void*)sb[6];
        hot_scales = (const __half*)sb[7];
    }
    const int hot_mask = a.hot_cap - 1;
    // 32-token guard band prevents any rejected adaptive DFlash2 verify block (`W <= 32`) from aliasing hot slots.
    const int hot_floor = (hot_k != nullptr && a.hot_cap > 32) ? max(0, (pos + 32) - a.hot_cap) : 0x7fffffff;

    // Load Q[m, qh, lane*8 .. lane*8+7] * (1/sqrt(256)) into registers
    const float q_scale = rsqrtf((float)hd);
    float qr[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (active_q) {
        uint4 qu = __ldg((const uint4*)(a.q_in + ((int64_t)m * nh + qh) * hd + lane * 8));
        const bf16_t* qb = (const bf16_t*)&qu;
#pragma unroll
        for (int j = 0; j < 8; ++j) qr[j] = lf_bf(qb[j]) * q_scale;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float row_max = -FLT_MAX;
    float row_sum = 0.f;

    const int32_t* sel_m = is_sparse ? (a.sel_indices + (int64_t)m * a.sel_stride) : nullptr;
    const uint8_t* k_u8 = (const uint8_t*)k_cache;
    const uint8_t* v_u8 = (const uint8_t*)v_cache;
    const bf16_t* k_bf = (const bf16_t*)k_cache;
    const bf16_t* v_bf = (const bf16_t*)v_cache;

    // 8-warp cooperative K/V staging (`16` keys at a time): all 8 Q heads share 1 KV head,
    // cutting global K/V loads by 8X! (`8 KiB` FP8 or `16 KiB` BF16 smem -> 4-6 CTAs/SM!)
    __shared__ __align__(16) uint8_t s_k8[16][256];
    __shared__ __align__(16) uint8_t s_v8[16][256];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];

    if (a.kv_fp8) {
        for (int idx0 = k_beg; idx0 < k_end; idx0 += 16) {
            int cnt = min(16, k_end - idx0);
            // 256 threads load `cnt * 256` bytes = `cnt` bytes/thread? Even faster: 16 bytes/thread (uint4)!
            // 16 keys * 256 bytes = 4096 bytes = 256 uint4s -> EXACT 1 uint4 per thread!
            int r = tid >> 4;       // 0..15 (key index in tile)
            int c16 = (tid & 15) * 16;
            if (r < cnt) {
                int kv_pos = is_sparse ? sel_m[idx0 + r] : (idx0 + r);
                bool in_hot = kv_pos >= hot_floor;
                int p_eff = in_hot ? (kv_pos & hot_mask) : kv_pos;
                int64_t off = ((int64_t)p_eff * nkv + kh) * hd + c16;
                const uint8_t* kp_base = in_hot ? (const uint8_t*)hot_k : k_u8;
                const uint8_t* vp_base = in_hot ? (const uint8_t*)hot_v : v_u8;
                *(uint4*)&s_k8[r][c16] = __ldg((const uint4*)(kp_base + off));
                *(uint4*)&s_v8[r][c16] = __ldg((const uint4*)(vp_base + off));
                if ((tid & 15) == 0) {
                    const __half* sp_base = in_hot ? hot_scales : kv_scales;
                    s_ksc[r] = __half2float(__ldg(sp_base + (int64_t)p_eff * (2 * nkv) + kh));
                    s_vsc[r] = __half2float(__ldg(sp_base + (int64_t)p_eff * (2 * nkv) + nkv + kh));
                }
            }
            __syncthreads();

            for (int r_i = 0; r_i < cnt; ++r_i) {
                uint2 ku = *(const uint2*)&s_k8[r_i][lane * 8];
                uint2 vu = *(const uint2*)&s_v8[r_i][lane * 8];
                float ksc = s_ksc[r_i];
                float vsc = s_vsc[r_i];
                const uint16_t* kp = (const uint16_t*)&ku;
                const uint16_t* vp = (const uint16_t*)&vu;
                float dot = 0.f;
                float vr[8];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t hk = q4_e4m3x2_to_f16x2(kp[p]);
                    uint32_t hv = q4_e4m3x2_to_f16x2(vp[p]);
                    const __half* hkp = (const __half*)&hk;
                    const __half* hvp = (const __half*)&hv;
                    dot = fmaf(qr[2 * p + 0], __half2float(hkp[0]), dot);
                    dot = fmaf(qr[2 * p + 1], __half2float(hkp[1]), dot);
                    vr[2 * p + 0] = __half2float(hvp[0]) * vsc;
                    vr[2 * p + 1] = __half2float(hvp[1]) * vsc;
                }
                dot = lf_warp_sum(dot) * ksc;
                float new_max = fmaxf(row_max, dot);
                float alpha = (row_max > -1e30f) ? expf(row_max - new_max) : 0.f;
                float w = expf(dot - new_max);
                row_sum = fmaf(row_sum, alpha, w);
                row_max = new_max;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j] = fmaf(acc[j], alpha, w * vr[j]);
                }
            }
            __syncthreads();
        }
    } else {
        for (int idx = k_beg; idx < k_end; ++idx) {
            int kv_pos = is_sparse ? sel_m[idx] : idx;
            bool in_hot = kv_pos >= hot_floor;
            int p_eff = in_hot ? (kv_pos & hot_mask) : kv_pos;
            int64_t off = ((int64_t)p_eff * nkv + kh) * hd + lane * 8;
            const bf16_t* kp_base = in_hot ? (const bf16_t*)hot_k : k_bf;
            const bf16_t* vp_base = in_hot ? (const bf16_t*)hot_v : v_bf;
            uint4 ku = __ldg((const uint4*)(kp_base + off));
            uint4 vu = __ldg((const uint4*)(vp_base + off));
            const bf16_t* kb = (const bf16_t*)&ku;
            const bf16_t* vb = (const bf16_t*)&vu;
            float dot = 0.f;
            float vr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(qr[j], lf_bf(kb[j]), dot);
                vr[j] = lf_bf(vb[j]);
            }
            dot = lf_warp_sum(dot);
            float new_max = fmaxf(row_max, dot);
            float alpha = (row_max > -1e30f) ? expf(row_max - new_max) : 0.f;
            float w = expf(dot - new_max);
            row_sum = fmaf(row_sum, alpha, w);
            row_max = new_max;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = fmaf(acc[j], alpha, w * vr[j]);
            }
        }
    }

    if (active_q) {
        if (n_sp == 1) {
            // Direct fused epilogue (zero split-k reduce launch when `num_splits == 1`!)
            float inv_s = (row_sum > 0.f) ? (1.f / row_sum) : 0.f;
            uint4 gu = __ldg((const uint4*)(a.gate_in + ((int64_t)m * nh + qh) * hd + lane * 8));
            const bf16_t* gb = (const bf16_t*)&gu;
            uint4 out_u;
            bf16_t* ob = (bf16_t*)&out_u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ob[j] = lf_tobf((acc[j] * inv_s) * lf_sigmoid(lf_bf(gb[j])));
            }
            ((uint4*)(a.out_bf16 + ((int64_t)m * nh + qh) * hd))[lane] = out_u;
        } else {
            if (lane == 0) {
                lse_dst[0] = row_max;
                lse_dst[1] = row_sum;
            }
            float4 a0 = make_float4(acc[0], acc[1], acc[2], acc[3]);
            float4 a1 = make_float4(acc[4], acc[5], acc[6], acc[7]);
            ((float4*)acc_dst)[lane * 2 + 0] = a0;
            ((float4*)acc_dst)[lane * 2 + 1] = a1;
        }
    }
    lf_pdl_launch();
}

// 6. QSA Split-K Reduce + Fused `* sigmoid(gate)` -> `out_bf16 [M, nh * hd]`.
//    grid = [nh, M, 1], block = [256, 1, 1] (exact 1 thread per head dim!).
LF_KERNEL(q4_qsa_splitk_reduce, Q4QsaAttendArgs) {
    lf_pdl_wait();
    int qh = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    if (qh >= a.nh || m >= a.m || d >= a.hd) {
        lf_pdl_launch();
        return;
    }
    int n_sp = a.num_splits;
    const float* lse_base = a.split_lse + ((int64_t)m * a.nh + qh) * n_sp * 2;
    const float* acc_base = a.split_acc + ((int64_t)m * a.nh + qh) * n_sp * a.hd;

    float g_max = -FLT_MAX;
    for (int s = 0; s < n_sp; ++s) {
        float sm = lse_base[s * 2 + 0];
        if (sm > g_max) g_max = sm;
    }
    float g_sum = 0.f;
    float g_acc = 0.f;
    for (int s = 0; s < n_sp; ++s) {
        float sm = lse_base[s * 2 + 0];
        float ss = lse_base[s * 2 + 1];
        if (ss > 0.f) {
            float w = expf(sm - g_max);
            g_sum = fmaf(ss, w, g_sum);
            g_acc = fmaf(acc_base[(int64_t)s * a.hd + d], w, g_acc);
        }
    }
    float val = (g_sum > 0.f) ? (g_acc / g_sum) : 0.f;
    float g = lf_bf(a.gate_in[((int64_t)m * a.nh + qh) * a.hd + d]);
    a.out_bf16[((int64_t)m * a.nh + qh) * a.hd + d] = lf_tobf(val * lf_sigmoid(g));
    lf_pdl_launch();
}

// 7. Tiled Tensor-Core FlashAttention-2 Prefill (`q4_qsa_prefill_fa2`) for dense causal QSA (`start_pos + m <= 2048`):
//    - `Br = 32` Q rows, `Bc = 32` K/V rows, `hd = 256`, `blockDim.x = 128` (4 warps: 2 Q-row halves x 2 D-halves?
//      Even simpler: 4 warps, each warp owns `16` Q rows (`Br = 64`? Let's use `Br = 32`, `2` warps = `16` Q rows each,
//      `2` D-halves of `128` each -> `4` warps = `128` threads!
//      Wait: in `P @ V`, warp `(qw, dw)` needs full `S[16][32]` (summed across both D-halves!).
//      Even cleaner: `4` warps each own `8`? No, MMA `m16n8k16` has `M = 16`, so `2` warps (`qw in {0,1}`) own `16` Q rows
//      and `4` warps = `Br = 64` (`4` independent warps, each owning `16` Q rows and computing full `hd = 256` in two `128`-dim
//      V passes or `32` `m16n8` tiles -> NO cross-warp sync needed for `S`!).
//    - Let's check registers for 1 warp owning `16` Q rows, `Bc = 32`, `hd = 256`:
//      `s_k[32][256]` BF16 = 16 KiB, `s_v[32][256]` BF16 = 16 KiB -> 32 KiB total smem!
//      Store `acc` in `s_acc[4][16][256]`? That's 64 KiB -> too big! Instead use `2` warps (`Br = 32`), `s_acc[2][16][256]` = 32 KiB,
//      total smem = 64 KiB -> 1 CTA/SM? Better: `acc[32][4]` = 128 floats fits in registers (`128` regs, `block = 128` -> 2 CTAs/SM = 256 threads/SM,
//      100% Tensor Core throughput!).
//    - grid = [nh (16), ceil(M / 64), 1], block = [128, 1, 1] (`4` warps, `Br = 64`, `Bc = 32`, `32 KiB` smem, `0` cross-warp S sync!).
LF_DEV void q4_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_KERNEL(q4_qsa_prefill_fa2, Q4QsaAttendArgs) {
    __shared__ __align__(16) bf16_t s_k[32][264];
    __shared__ __align__(16) bf16_t s_v[32][264];
    __shared__ __align__(16) bf16_t s_p[4][16][32];

    lf_pdl_wait();
    int qh = (int)blockIdx.x;
    int q_tile = (int)blockIdx.y * 64;
    if (qh >= a.nh || q_tile >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3 -> 16 Q rows each!
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t = lane & 3;     // 0..3
    int nh = a.nh;
    int nkv = a.nkv;
    int kh = qh / (nh / nkv);
    int hd = 256;
    int q_base = q_tile + wid * 16;
    int max_kv = a.start_pos + min(a.m, q_tile + 64);
    const float q_scale = 0.0625f; // 1 / sqrt(256)

    // Online softmax state for rows `q_base + g` (r0) and `q_base + 8 + g` (r1)
    float m0 = -FLT_MAX, l0 = 0.f;
    float m1 = -FLT_MAX, l1 = 0.f;
    // Output accumulators: `32` N-tiles (`32 * 8 = 256`), 4 floats each -> `acc[32][4]`
    float acc[32][4];
#pragma unroll
    for (int ni = 0; ni < 32; ++ni) {
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;
    }

    const uint8_t* k_u8 = (const uint8_t*)a.k_cache;
    const uint8_t* v_u8 = (const uint8_t*)a.v_cache;
    const bf16_t* k_bf = (const bf16_t*)a.k_cache;
    const bf16_t* v_bf = (const bf16_t*)a.v_cache;

    for (int kv0 = 0; kv0 < max_kv; kv0 += 32) {
        int kv_len = min(32, max_kv - kv0);
        // Load `kv_len x 256` K and V into `s_k` and `s_v` (128 threads x 64 elems = 8192 elems!)
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int r = idx >> 5;       // 0..31
            int c8 = (idx & 31) * 8;
            if (r < kv_len) {
                int kv_pos = kv0 + r;
                int64_t off = ((int64_t)kv_pos * nkv + kh) * hd + c8;
                if (a.kv_fp8) {
                    uint2 ku = __ldg((const uint2*)(k_u8 + off));
                    uint2 vu = __ldg((const uint2*)(v_u8 + off));
                    float ksc = __half2float(__ldg(a.kv_scales + (int64_t)kv_pos * (2 * nkv) + kh));
                    float vsc = __half2float(__ldg(a.kv_scales + (int64_t)kv_pos * (2 * nkv) + nkv + kh));
                    const uint16_t* kp = (const uint16_t*)&ku;
                    const uint16_t* vp = (const uint16_t*)&vu;
                    uint4 ko, vo;
                    bf16_t* kob = (bf16_t*)&ko;
                    bf16_t* vob = (bf16_t*)&vo;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        uint32_t hk = q4_e4m3x2_to_f16x2(kp[p]);
                        uint32_t hv = q4_e4m3x2_to_f16x2(vp[p]);
                        const __half* hkp = (const __half*)&hk;
                        const __half* hvp = (const __half*)&hv;
                        kob[2 * p + 0] = lf_tobf(__half2float(hkp[0]) * ksc);
                        kob[2 * p + 1] = lf_tobf(__half2float(hkp[1]) * ksc);
                        vob[2 * p + 0] = lf_tobf(__half2float(hvp[0]) * vsc);
                        vob[2 * p + 1] = lf_tobf(__half2float(hvp[1]) * vsc);
                    }
                    *(uint4*)&s_k[r][c8] = ko;
                    *(uint4*)&s_v[r][c8] = vo;
                } else {
                    *(uint4*)&s_k[r][c8] = __ldg((const uint4*)(k_bf + off));
                    *(uint4*)&s_v[r][c8] = __ldg((const uint4*)(v_bf + off));
                }
            } else {
                *(uint4*)&s_k[r][c8] = make_uint4(0, 0, 0, 0);
                *(uint4*)&s_v[r][c8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Compute `S[16][32] = Q[16][256] @ K[32][256]^T` via 4 N-tiles of `m16n8k16`!
        float s_tile[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) s_tile[ni][0] = s_tile[ni][1] = s_tile[ni][2] = s_tile[ni][3] = 0.f;

        int r0 = q_base + g;
        int r1 = q_base + 8 + g;
        const bf16_t* qp0 = (r0 < a.m) ? (a.q_in + ((int64_t)r0 * nh + qh) * hd) : nullptr;
        const bf16_t* qp1 = (r1 < a.m) ? (a.q_in + ((int64_t)r1 * nh + qh) * hd) : nullptr;

        for (int ks = 0; ks < 16; ++ks) {
            int k_off = ks * 16;
            uint32_t qa[4] = {
                qp0 ? __ldg((const uint32_t*)(qp0 + k_off + 2 * t)) : 0u,
                qp1 ? __ldg((const uint32_t*)(qp1 + k_off + 2 * t)) : 0u,
                qp0 ? __ldg((const uint32_t*)(qp0 + k_off + 8 + 2 * t)) : 0u,
                qp1 ? __ldg((const uint32_t*)(qp1 + k_off + 8 + 2 * t)) : 0u,
            };
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kr = ni * 8 + g;
                uint32_t kb0 = *(const uint32_t*)&s_k[kr][k_off + 2 * t];
                uint32_t kb1 = *(const uint32_t*)&s_k[kr][k_off + 8 + 2 * t];
                q4_mma_bf16_m16n8k16(s_tile[ni], qa, kb0, kb1);
            }
        }

        // Apply `q_scale` + causal mask + online softmax over `Bc = 32` keys!
        int qpos0 = a.start_pos + r0;
        int qpos1 = a.start_pos + r1;
        float row_m0 = -FLT_MAX, row_m1 = -FLT_MAX;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = kv0 + ni * 8 + 2 * t;
            int c1 = c0 + 1;
            s_tile[ni][0] = (c0 <= qpos0 && c0 < max_kv) ? (s_tile[ni][0] * q_scale) : -FLT_MAX;
            s_tile[ni][1] = (c1 <= qpos0 && c1 < max_kv) ? (s_tile[ni][1] * q_scale) : -FLT_MAX;
            s_tile[ni][2] = (c0 <= qpos1 && c0 < max_kv) ? (s_tile[ni][2] * q_scale) : -FLT_MAX;
            s_tile[ni][3] = (c1 <= qpos1 && c1 < max_kv) ? (s_tile[ni][3] * q_scale) : -FLT_MAX;
            row_m0 = fmaxf(row_m0, fmaxf(s_tile[ni][0], s_tile[ni][1]));
            row_m1 = fmaxf(row_m1, fmaxf(s_tile[ni][2], s_tile[ni][3]));
        }
        // Reduce max across the 4 lanes `t in 0..3` sharing row `g`!
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 1));
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 2));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 1));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 2));

        float nm0 = fmaxf(m0, row_m0);
        float nm1 = fmaxf(m1, row_m1);
        float al0 = (m0 > -1e30f && nm0 > -1e30f) ? expf(m0 - nm0) : 0.f;
        float al1 = (m1 > -1e30f && nm1 > -1e30f) ? expf(m1 - nm1) : 0.f;

        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float p00 = (s_tile[ni][0] > -1e30f) ? expf(s_tile[ni][0] - nm0) : 0.f;
            float p01 = (s_tile[ni][1] > -1e30f) ? expf(s_tile[ni][1] - nm0) : 0.f;
            float p10 = (s_tile[ni][2] > -1e30f) ? expf(s_tile[ni][2] - nm1) : 0.f;
            float p11 = (s_tile[ni][3] > -1e30f) ? expf(s_tile[ni][3] - nm1) : 0.f;
            sum0 += p00 + p01;
            sum1 += p10 + p11;
            s_p[wid][g][ni * 8 + 2 * t + 0] = lf_tobf(p00);
            s_p[wid][g][ni * 8 + 2 * t + 1] = lf_tobf(p01);
            s_p[wid][8 + g][ni * 8 + 2 * t + 0] = lf_tobf(p10);
            s_p[wid][8 + g][ni * 8 + 2 * t + 1] = lf_tobf(p11);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

        l0 = fmaf(l0, al0, sum0);
        l1 = fmaf(l1, al1, sum1);
        m0 = nm0;
        m1 = nm1;

#pragma unroll
        for (int ni = 0; ni < 32; ++ni) {
            acc[ni][0] *= al0;
            acc[ni][1] *= al0;
            acc[ni][2] *= al1;
            acc[ni][3] *= al1;
        }
        __syncwarp();

        // Accumulate `acc[16][256] += P[16][32] @ V[32][256]` via 2 K-steps x 32 N-tiles of `m16n8k16`!
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k_off = ks * 16;
            uint32_t pa[4] = {
                *(const uint32_t*)&s_p[wid][g][k_off + 2 * t],
                *(const uint32_t*)&s_p[wid][8 + g][k_off + 2 * t],
                *(const uint32_t*)&s_p[wid][g][k_off + 8 + 2 * t],
                *(const uint32_t*)&s_p[wid][8 + g][k_off + 8 + 2 * t],
            };
#pragma unroll
            for (int ni = 0; ni < 32; ++ni) {
                int vc = ni * 8 + g;
                // Pack V[k_off + 2*t, vc] and V[k_off + 2*t + 1, vc] (column-major B operand!)
                uint32_t vb0, vb1;
                bf16_t* bp0 = (bf16_t*)&vb0;
                bf16_t* bp1 = (bf16_t*)&vb1;
                bp0[0] = s_v[k_off + 2 * t + 0][vc];
                bp0[1] = s_v[k_off + 2 * t + 1][vc];
                bp1[0] = s_v[k_off + 8 + 2 * t + 0][vc];
                bp1[1] = s_v[k_off + 8 + 2 * t + 1][vc];
                q4_mma_bf16_m16n8k16(acc[ni], pa, vb0, vb1);
            }
        }
        __syncthreads();
    }

    // Write final normalized + `* sigmoid(gate)` output!
    float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    int r0 = q_base + g;
    int r1 = q_base + 8 + g;
    if (r0 < a.m) {
        bf16_t* dst0 = a.out_bf16 + ((int64_t)r0 * nh + qh) * hd;
        const bf16_t* gp0 = a.gate_in + ((int64_t)r0 * nh + qh) * hd;
#pragma unroll
        for (int ni = 0; ni < 32; ++ni) {
            int c0 = ni * 8 + 2 * t;
            int c1 = c0 + 1;
            dst0[c0] = lf_tobf((acc[ni][0] * inv0) * lf_sigmoid(lf_bf(gp0[c0])));
            dst0[c1] = lf_tobf((acc[ni][1] * inv0) * lf_sigmoid(lf_bf(gp0[c1])));
        }
    }
    if (r1 < a.m) {
        bf16_t* dst1 = a.out_bf16 + ((int64_t)r1 * nh + qh) * hd;
        const bf16_t* gp1 = a.gate_in + ((int64_t)r1 * nh + qh) * hd;
#pragma unroll
        for (int ni = 0; ni < 32; ++ni) {
            int c0 = ni * 8 + 2 * t;
            int c1 = c0 + 1;
            dst1[c0] = lf_tobf((acc[ni][2] * inv1) * lf_sigmoid(lf_bf(gp1[c0])));
            dst1[c1] = lf_tobf((acc[ni][3] * inv1) * lf_sigmoid(lf_bf(gp1[c1])));
        }
    }
    lf_pdl_launch();
}

// 8. Tensor-Core GQA-8 Split-K Sparse/Dense QSA Attention (`q4_qsa_attend_tc_splitk`):
//    Uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` where `N = 8` IS the 8 Q heads per KV head!
//    100% exact per-token `sel_indices[m]` for BOTH sparse prefill (`M = 64`) and long-context decode (`64K-1M`)!
//    grid = [nkv * num_splits, M, 1], block = [128, 1, 1] (`4` warps, `38 KiB` smem -> 2 CTAs/SM!).
LF_DEV void q4_qsa_mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_KERNEL(q4_qsa_attend_tc_splitk, Q4QsaAttendArgs) {
    __shared__ __align__(16) __half s_q[8][256];     //  4,096 B
    __shared__ __align__(16) __half s_k[32][264];    // 16,896 B (+8 half pad -> zero bank conflicts!)
    __shared__ __align__(16) __half s_v[32][264];    // 16,896 B (+8 half pad -> zero bank conflicts!)
    __shared__ __align__(16) float  s_sc[8][32];     //  1,024 B: [q_loc][k_loc]
    __shared__ __align__(16) __half s_p[8][32];      //    512 B: [q_loc][k_loc]
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_al[8];
    __shared__ float s_rmax[8];
    __shared__ float s_rsum[8];

    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m || !a.kv_fp8 || a.hd != 256 || (a.nh / a.nkv) != 8) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t = lane & 3;     // 0..3

    int nkv = a.nkv;
    int nh = a.nh;
    int hd = 256;
    int n_sp = a.num_splits;
    int kh = (int)blockIdx.x / n_sp;
    int sp = (int)blockIdx.x % n_sp;
    int qh0 = kh * 8;

    int pos = a.batched ? a.d_pos[m] : ((a.d_pos ? a.d_pos[0] : a.start_pos) + m);
    int scnt = a.sel_counts ? a.sel_counts[m] : -1;
    bool is_sparse = (scnt >= 0);
    int total_keys = is_sparse ? scnt : (pos + 1);
    int chunk = (total_keys + n_sp - 1) / n_sp;
    int k_beg = sp * chunk;
    int k_end = min(total_keys, k_beg + chunk);

    if (k_beg >= k_end) {
        if (tid < 8) {
            float* lse_dst = a.split_lse + (((int64_t)m * nh + qh0 + tid) * n_sp + sp) * 2;
            lse_dst[0] = -FLT_MAX;
            lse_dst[1] = 0.f;
        }
        for (int q = 0; q < 8; ++q) {
            float* acc_dst = a.split_acc + (((int64_t)m * nh + qh0 + q) * n_sp + sp) * hd;
            acc_dst[tid] = 0.f;
            acc_dst[128 + tid] = 0.f;
        }
        lf_pdl_launch();
        return;
    }

    const void* k_cache = a.k_cache;
    const void* v_cache = a.v_cache;
    const __half* kv_scales = a.kv_scales;
    const void* hot_k = a.hot_k;
    const void* hot_v = a.hot_v;
    const __half* hot_scales = a.hot_scales;
    if (a.batched) {
        const uint64_t* sb = a.slot_kv_base + (int64_t)m * 8;
        k_cache = (const void*)sb[0];
        v_cache = (const void*)sb[1];
        kv_scales = (const __half*)sb[2];
        hot_k = (const void*)sb[5];
        hot_v = (const void*)sb[6];
        hot_scales = (const __half*)sb[7];
    }
    const int hot_mask = a.hot_cap - 1;
    const int hot_floor = (hot_k != nullptr && a.hot_cap > 32) ? max(0, (pos + 32) - a.hot_cap) : 0x7fffffff;

    // Load all 8 Q heads `[8, 256]` (scaled by `1/16`) into `s_q` (F16)
    const bf16_t* q_base = a.q_in + ((int64_t)m * nh + qh0) * hd;
    for (int idx = tid; idx < 8 * 32; idx += 128) {
        int q = idx >> 5;
        int c8 = (idx & 31) * 8;
        uint4 qu = __ldg((const uint4*)(q_base + (int64_t)q * hd + c8));
        const bf16_t* qb = (const bf16_t*)&qu;
        __half2* hp = (__half2*)&s_q[q][c8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hp[j] = __floats2half2_rn(lf_bf(qb[2 * j]) * 0.0625f, lf_bf(qb[2 * j + 1]) * 0.0625f);
        }
    }
    if (tid < 8) {
        s_rmax[tid] = -FLT_MAX;
        s_rsum[tid] = 0.f;
    }
    __syncthreads();

    // Each warp `wid` owns `64` output dims (`d_off = wid * 64`, `4` M-tiles of `16` dims x `8` Q heads!)
    // Wait: `mma.m16n8k16` has `M = 16` (V dims), `N = 8` (8 Q heads!), `K = 16` (keys)!
    // So `V^T [64, 32] @ P^T [32, 8] = O^T [64, 8]` -> 4 M-tiles x 2 K-steps = ONLY 8 MMAs per warp!
    float acc[4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.f;

    const int32_t* sel_m = is_sparse ? (a.sel_indices + (int64_t)m * a.sel_stride) : nullptr;
    const uint8_t* k_u8 = (const uint8_t*)k_cache;
    const uint8_t* v_u8 = (const uint8_t*)v_cache;

    for (int idx0 = k_beg; idx0 < k_end; idx0 += 32) {
        int cnt = min(32, k_end - idx0);
        // Load per-key scalar scales ONCE (32 threads) instead of inside the 256-dim loop!
        if (tid < 32) {
            if (tid < cnt) {
                int kv_pos = is_sparse ? sel_m[idx0 + tid] : (idx0 + tid);
                bool in_hot = kv_pos >= hot_floor;
                int p_eff = in_hot ? (kv_pos & hot_mask) : kv_pos;
                const __half* sp_base = in_hot ? hot_scales : kv_scales;
                s_ksc[tid] = __half2float(__ldg(sp_base + (int64_t)p_eff * (2 * nkv) + kh));
                s_vsc[tid] = __half2float(__ldg(sp_base + (int64_t)p_eff * (2 * nkv) + nkv + kh));
            } else {
                s_ksc[tid] = 0.f;
                s_vsc[tid] = 0.f;
            }
        }
        // Load `cnt x 256` FP8 K & V -> raw F16 `s_k` & `s_v` via 16-byte `uint4` loads + hardware `cvt.rn.f16x2.e4m3x2`!
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            int r = idx >> 4;
            int c16 = (idx & 15) * 16;
            if (r < cnt) {
                int kv_pos = is_sparse ? sel_m[idx0 + r] : (idx0 + r);
                bool in_hot = kv_pos >= hot_floor;
                int p_eff = in_hot ? (kv_pos & hot_mask) : kv_pos;
                int64_t off = ((int64_t)p_eff * nkv + kh) * hd + c16;
                const uint8_t* kp_base = in_hot ? (const uint8_t*)hot_k : k_u8;
                const uint8_t* vp_base = in_hot ? (const uint8_t*)hot_v : v_u8;
                uint4 ku = __ldg((const uint4*)(kp_base + off));
                uint4 vu = __ldg((const uint4*)(vp_base + off));
                const uint16_t* kp = (const uint16_t*)&ku;
                const uint16_t* vp = (const uint16_t*)&vu;
                uint4 kh0 = make_uint4(
                    q4_e4m3x2_to_f16x2(kp[0]), q4_e4m3x2_to_f16x2(kp[1]),
                    q4_e4m3x2_to_f16x2(kp[2]), q4_e4m3x2_to_f16x2(kp[3]));
                uint4 kh1 = make_uint4(
                    q4_e4m3x2_to_f16x2(kp[4]), q4_e4m3x2_to_f16x2(kp[5]),
                    q4_e4m3x2_to_f16x2(kp[6]), q4_e4m3x2_to_f16x2(kp[7]));
                uint4 vh0 = make_uint4(
                    q4_e4m3x2_to_f16x2(vp[0]), q4_e4m3x2_to_f16x2(vp[1]),
                    q4_e4m3x2_to_f16x2(vp[2]), q4_e4m3x2_to_f16x2(vp[3]));
                uint4 vh1 = make_uint4(
                    q4_e4m3x2_to_f16x2(vp[4]), q4_e4m3x2_to_f16x2(vp[5]),
                    q4_e4m3x2_to_f16x2(vp[6]), q4_e4m3x2_to_f16x2(vp[7]));
                *(uint4*)&s_k[r][c16]     = kh0;
                *(uint4*)&s_k[r][c16 + 8] = kh1;
                *(uint4*)&s_v[r][c16]     = vh0;
                *(uint4*)&s_v[r][c16 + 8] = vh1;
            } else {
                *(uint4*)&s_k[r][c16]     = make_uint4(0, 0, 0, 0);
                *(uint4*)&s_k[r][c16 + 8] = make_uint4(0, 0, 0, 0);
                *(uint4*)&s_v[r][c16]     = make_uint4(0, 0, 0, 0);
                *(uint4*)&s_v[r][c16 + 8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 1. Compute `S[32, 8] = K[32, 256] @ Q[8, 256]^T` using ALL 4 warps (2 key-halves x 2 K-halves = 2X TC throughput!)
        {
            int k_base = (wid & 1) * 16;
            int ks_beg = (wid >> 1) * 8;
            float sd[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ks = ks_beg; ks < ks_beg + 8; ++ks) {
                int k_off = ks * 16;
                uint32_t ka[4] = {
                    *(const uint32_t*)&s_k[k_base + g][k_off + 2 * t],
                    *(const uint32_t*)&s_k[k_base + 8 + g][k_off + 2 * t],
                    *(const uint32_t*)&s_k[k_base + g][k_off + 8 + 2 * t],
                    *(const uint32_t*)&s_k[k_base + 8 + g][k_off + 8 + 2 * t],
                };
                uint32_t qb0 = *(const uint32_t*)&s_q[g][k_off + 2 * t];
                uint32_t qb1 = *(const uint32_t*)&s_q[g][k_off + 8 + 2 * t];
                q4_qsa_mma_f16(sd, ka, qb0, qb1);
            }
            if (wid < 2) {
                s_sc[2 * t + 0][k_base + g]     = sd[0];
                s_sc[2 * t + 1][k_base + g]     = sd[1];
                s_sc[2 * t + 0][k_base + 8 + g] = sd[2];
                s_sc[2 * t + 1][k_base + 8 + g] = sd[3];
            }
            __syncthreads();
            if (wid >= 2) {
                float ks0 = s_ksc[k_base + g];
                float ks1 = s_ksc[k_base + 8 + g];
                s_sc[2 * t + 0][k_base + g]     = (k_base + g < cnt)     ? ((s_sc[2 * t + 0][k_base + g]     + sd[0]) * ks0) : -FLT_MAX;
                s_sc[2 * t + 1][k_base + g]     = (k_base + g < cnt)     ? ((s_sc[2 * t + 1][k_base + g]     + sd[1]) * ks0) : -FLT_MAX;
                s_sc[2 * t + 0][k_base + 8 + g] = (k_base + 8 + g < cnt) ? ((s_sc[2 * t + 0][k_base + 8 + g] + sd[2]) * ks1) : -FLT_MAX;
                s_sc[2 * t + 1][k_base + 8 + g] = (k_base + 8 + g < cnt) ? ((s_sc[2 * t + 1][k_base + 8 + g] + sd[3]) * ks1) : -FLT_MAX;
            }
        }
        __syncthreads();

        // 2. Online softmax over `cnt` keys for all 8 Q heads (4 warps x 2 heads each, 32 lanes = 32 keys!)
        float vsc_lane = s_vsc[lane];
        for (int sub = 0; sub < 2; ++sub) {
            int q = wid * 2 + sub;
            float v = s_sc[q][lane];
            float tile_m = lf_warp_max(v);
            float old_m = s_rmax[q];
            float new_m = fmaxf(old_m, tile_m);
            float al = (old_m > -1e30f && new_m > -1e30f) ? expf(old_m - new_m) : 0.f;
            float w = (lane < cnt) ? expf(v - new_m) : 0.f;
            float w_sum = lf_warp_sum(w);
            s_p[q][lane] = __float2half_rn(w * vsc_lane);
            if (lane == 0) {
                s_al[q] = al;
                s_rsum[q] = fmaf(s_rsum[q], al, w_sum);
                s_rmax[q] = new_m;
            }
        }
        __syncthreads();

        // 3. Rescale `acc` by `s_al[2*t]` / `s_al[2*t+1]` and accumulate `O^T[64, 8] += V^T[64, 32] @ P^T[32, 8]`!
        float al0 = s_al[2 * t + 0];
        float al1 = s_al[2 * t + 1];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            acc[mi][0] *= al0;
            acc[mi][1] *= al1;
            acc[mi][2] *= al0;
            acc[mi][3] *= al1;
        }
        int d_base = wid * 64;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k_off = ks * 16;
            uint32_t pb0 = *(const uint32_t*)&s_p[g][k_off + 2 * t];
            uint32_t pb1 = *(const uint32_t*)&s_p[g][k_off + 8 + 2 * t];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int d0 = d_base + mi * 16 + g;
                int d1 = d0 + 8;
                uint32_t va[4];
                __half* p0 = (__half*)&va[0]; p0[0] = s_v[k_off + 2 * t][d0];     p0[1] = s_v[k_off + 2 * t + 1][d0];
                __half* p1 = (__half*)&va[1]; p1[0] = s_v[k_off + 2 * t][d1];     p1[1] = s_v[k_off + 2 * t + 1][d1];
                __half* p2 = (__half*)&va[2]; p2[0] = s_v[k_off + 8 + 2 * t][d0]; p2[1] = s_v[k_off + 8 + 2 * t + 1][d0];
                __half* p3 = (__half*)&va[3]; p3[0] = s_v[k_off + 8 + 2 * t][d1]; p3[1] = s_v[k_off + 8 + 2 * t + 1][d1];
                q4_qsa_mma_f16(acc[mi], va, pb0, pb1);
            }
        }
        __syncthreads();
    }

    // Write `split_lse` and `split_acc` (or fused `* sigmoid(gate)` directly if `n_sp == 1`)!
    int d_base = wid * 64;
    if (n_sp == 1) {
        float inv0 = (s_rsum[2 * t + 0] > 0.f) ? (1.f / s_rsum[2 * t + 0]) : 0.f;
        float inv1 = (s_rsum[2 * t + 1] > 0.f) ? (1.f / s_rsum[2 * t + 1]) : 0.f;
        int q0 = qh0 + 2 * t + 0;
        int q1 = qh0 + 2 * t + 1;
        bf16_t* o0 = a.out_bf16 + ((int64_t)m * nh + q0) * hd;
        bf16_t* o1 = a.out_bf16 + ((int64_t)m * nh + q1) * hd;
        const bf16_t* g0 = a.gate_in + ((int64_t)m * nh + q0) * hd;
        const bf16_t* g1 = a.gate_in + ((int64_t)m * nh + q1) * hd;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int d0 = d_base + mi * 16 + g;
            int d1 = d0 + 8;
            o0[d0] = lf_tobf((acc[mi][0] * inv0) * lf_sigmoid(lf_bf(g0[d0])));
            o1[d0] = lf_tobf((acc[mi][1] * inv1) * lf_sigmoid(lf_bf(g1[d0])));
            o0[d1] = lf_tobf((acc[mi][2] * inv0) * lf_sigmoid(lf_bf(g0[d1])));
            o1[d1] = lf_tobf((acc[mi][3] * inv1) * lf_sigmoid(lf_bf(g1[d1])));
        }
    } else {
        if (tid < 8) {
            float* lse_dst = a.split_lse + (((int64_t)m * nh + qh0 + tid) * n_sp + sp) * 2;
            lse_dst[0] = s_rmax[tid];
            lse_dst[1] = s_rsum[tid];
        }
        int q0 = qh0 + 2 * t + 0;
        int q1 = qh0 + 2 * t + 1;
        float* a0 = a.split_acc + (((int64_t)m * nh + q0) * n_sp + sp) * hd;
        float* a1 = a.split_acc + (((int64_t)m * nh + q1) * n_sp + sp) * hd;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int d0 = d_base + mi * 16 + g;
            int d1 = d0 + 8;
            a0[d0] = acc[mi][0];
            a1[d0] = acc[mi][1];
            a0[d1] = acc[mi][2];
            a1[d1] = acc[mi][3];
        }
    }
    lf_pdl_launch();
}
