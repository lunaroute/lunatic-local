// Inkling 2 static (`1/sqrt(5)`) & dynamic (`1/3`) ShortConvolution + speculative commit.
#include "inkling2_common.cuh"

LF_KERNEL(ink2_sconv_fwd, Ink2SconvArgs) {
    int t = blockIdx.x;
    lf_pdl_wait();
    if (t >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    int hist = a.kernel - 1;
    int head_dim = a.n_heads > 0 ? (a.dim / a.n_heads) : a.dim;
    float scale = a.is_dynamic
        ? rsqrtf((float)(2 * a.kernel + 1))
        : rsqrtf((float)(a.kernel + 1));

    for (int c = threadIdx.x; c < a.dim; c += blockDim.x) {
        float cur = lf_bf(a.x[(int64_t)t * a.dim + c]);
        float acc = 0.f;
        if (a.is_dynamic) {
            int head = c / head_dim;
            for (int lag = 0; lag < a.kernel; ++lag) {
                float val = (t >= lag)
                    ? lf_bf(a.x[(int64_t)(t - lag) * a.dim + c])
                    : lf_bf(a.cache[(int64_t)(hist + t - lag) * a.dim + c]);
                float w = lf_bf(a.weight[(int64_t)lag * a.dim + c])
                    + lf_bf(a.dyn_w[((int64_t)t * a.n_heads + head) * a.kernel + lag]);
                acc = fmaf(val, w, acc);
            }
        } else {
            for (int tap = 0; tap < a.kernel; ++tap) {
                int lag = a.kernel - 1 - tap;
                float val = (t >= lag)
                    ? lf_bf(a.x[(int64_t)(t - lag) * a.dim + c])
                    : lf_bf(a.cache[(int64_t)(hist + t - lag) * a.dim + c]);
                float w = lf_bf(a.weight[(int64_t)c * a.kernel + tap]);
                acc = fmaf(val, w, acc);
            }
        }
        acc = (acc + cur) * scale;
        a.out[(int64_t)t * a.dim + c] = lf_tobf(acc);
    }
    lf_pdl_launch();
}

// Single-visit prefill ShortConv commit: `a._pad` optionally carries `in_stride` (`> 0 ? a._pad : a.dim`,
// e.g. `kv_dim + dyn_cols` on packed global `[wk ; k_sconv_proj]` outputs; distinct from
// `ink2_sconv_commit_batched` below, where `a._pad` encodes `(kv_dim << 16) | count` over contiguous saves).
LF_KERNEL(ink2_sconv_commit, Ink2SconvCommitArgs) {
    lf_pdl_wait();
    if (a.accepted <= 0) {
        lf_pdl_launch();
        return;
    }
    int hist = a.kernel - 1;
    int in_stride = (a._pad > 0) ? a._pad : a.dim;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < a.dim; c += gridDim.x * blockDim.x) {
        bf16_t tmp[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < hist) {
                int global_off = a.accepted + s;
                tmp[s] = (global_off < hist)
                    ? a.cache[(int64_t)global_off * a.dim + c]
                    : a.verify_x[(int64_t)(global_off - hist) * in_stride + c];
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < hist) {
                a.cache[(int64_t)s * a.dim + c] = tmp[s];
            }
        }
    }
    lf_pdl_launch();
}

// Batched speculative sconv commit (`grid = [ceil(max_dim/256), count, 1], block = [256, 1, 1]`).
// `a.verify_x` points to `uint64_t ptr_pairs[count * 2]` (`[verify_ptr, cache_ptr]`),
// `a._pad = (kv_dim << 16) | count`.
// When `a.cache != nullptr`, `a.cache` points to `const int32_t accepted_per_slot[num_slots]` and
// `a.accepted` holds `sconv_per_slot` (`4 * num_visits`), allowing all co-scheduled slots to commit
// in a single launch.
LF_KERNEL(ink2_sconv_commit_batched, Ink2SconvCommitArgs) {
    int count = a._pad & 0xFFFF;
    int kv_dim = (a._pad >> 16) & 0xFFFF;
    int item = blockIdx.y;
    lf_pdl_wait();
    if (item >= count) {
        lf_pdl_launch();
        return;
    }
    int eff_acc = (a.cache != nullptr)
        ? ((const int32_t*)a.cache)[item / max(1, a.accepted)]
        : a.accepted;
    if (eff_acc <= 0) {
        lf_pdl_launch();
        return;
    }

    const uint64_t* pairs = (const uint64_t*)a.verify_x;
    const bf16_t* vx = (const bf16_t*)pairs[item * 2 + 0];
    bf16_t* cache = (bf16_t*)pairs[item * 2 + 1];
    int cur_dim = ((item & 3) < 2 && kv_dim > 0) ? kv_dim : a.dim;
    int hist = a.kernel - 1;

    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cur_dim; c += gridDim.x * blockDim.x) {
        bf16_t tmp[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < hist) {
                int global_off = eff_acc + s;
                tmp[s] = (global_off < hist)
                    ? cache[(int64_t)global_off * cur_dim + c]
                    : vx[(int64_t)(global_off - hist) * cur_dim + c];
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < hist) {
                cache[(int64_t)s * cur_dim + c] = tmp[s];
            }
        }
    }
    lf_pdl_launch();
}

// 2D SM-filling static ShortConvolution (`grid = [tokens, ceil(dim/256), 1], block = [256, 1, 1]`),
// with optional verify-input save (`save_x`) and optional residual/block finalize (`partial_out`).
LF_KERNEL(ink2_sconv_2d_fwd, Ink2Sconv2dArgs) {
    int t = blockIdx.x;
    int c = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    lf_pdl_wait();
    if (t >= a.tokens || c >= a.dim) {
        lf_pdl_launch();
        return;
    }

    int sub_bs = a.is_boundary >> 8;
    int is_bnd = a.is_boundary & 1;
    bool is_ragged = (a.is_boundary & 4) != 0;
    bool seg_mode = (a.is_boundary & 8) != 0;
    bool commit_m1 = !seg_mode && !is_ragged && (a.tokens == 1 || sub_bs == 1) && ((a.is_boundary & 2) != 0);
    int b_slot = (!seg_mode && !is_ragged && sub_bs > 0) ? (t / sub_bs) : 0;
    int local_t = seg_mode
        ? ((const int32_t*)a.save_x)[4 + t]
        : (is_ragged
            ? (t - ((const int32_t*)a.cache)[t])
            : ((sub_bs > 0) ? (t % sub_bs) : t));
    const bf16_t* cache_ptr = is_ragged
        ? nullptr
        : ((!seg_mode && sub_bs > 0) ? ((const bf16_t* const*)a.cache)[b_slot] : a.cache);

    int hist = a.kernel - 1;
    float scale = rsqrtf((float)(a.kernel + 1));
    int64_t idx = (int64_t)t * a.dim + c;
    bf16_t cur_bf = a.x[idx];
    if (!seg_mode && a.save_x) a.save_x[idx] = cur_bf;

    float acc = 0.f;
    for (int tap = 0; tap < a.kernel; ++tap) {
        int lag = a.kernel - 1 - tap;
        float val = (local_t >= lag)
            ? lf_bf(a.x[(int64_t)(t - lag) * a.dim + c])
            : (cache_ptr ? lf_bf(cache_ptr[(int64_t)(hist + local_t - lag) * a.dim + c]) : 0.f);
        float w = lf_bf(__ldg(a.weight + (int64_t)c * a.kernel + tap));
        acc = fmaf(val, w, acc);
    }
    if (commit_m1 && hist > 0 && cache_ptr) {
        bf16_t* cw = (bf16_t*)cache_ptr;
        for (int s = 0; s < hist - 1; ++s) {
            cw[(int64_t)s * a.dim + c] = cw[(int64_t)(s + 1) * a.dim + c];
        }
        cw[(int64_t)(hist - 1) * a.dim + c] = cur_bf;
    }
    bf16_t y_bf = lf_tobf((acc + lf_bf(cur_bf)) * scale);
    if (a.out) a.out[idx] = y_bf;

    if (a.partial_out) {
        float attn = lf_bf(a.attn_in[idx]);
        float mlp = lf_bf(y_bf);
        if (is_bnd) {
            if (a.save_block_out) a.save_block_out[idx] = a.partial_prev[idx];
            a.partial_out[idx] = lf_tobf(attn + mlp);
        } else {
            float p = lf_bf(a.partial_prev[idx]);
            a.partial_out[idx] = lf_tobf(lf_rbf(p + attn) + mlp);
        }
    }
    lf_pdl_launch();
}

// Fused `moe_combine_partials` + `sconv_2d_fwd` + residual finalize for arbitrary `tokens` (`decode`, `verify`, AND `prefill`!):
// (`grid = [ceil(dim / 16), ceil(tokens / 16), 1], block = [256, 1, 1]` = 16 token rows × 16 feature cols + 7-row halo).
// `a.x` points to `const float* partials[tokens * top_k, dim]`, `a.kernel = (top_k << 16) | sconv_kernel`.
LF_KERNEL(ink2_moe_combine_sconv_2d, Ink2Sconv2dArgs) {
    __shared__ bf16_t s_x[24][16]; // [0..8) halo + [8..24) 16 active rows

    int c_local = threadIdx.x & 15;
    int t_local = threadIdx.x >> 4; // 0..15
    int t_base = (int)blockIdx.y * 16;
    int t = t_base + t_local;
    int c = (int)blockIdx.x * 16 + c_local;
    int top_k = (a.kernel >> 16) & 0xFFFF;
    int ksz = a.kernel & 0xFFFF;
    int hist = ksz - 1;
    int is_bnd = a.is_boundary & 1;
    int sub_bs = a.is_boundary >> 8;
    bool is_ragged = (a.is_boundary & 4) != 0;
    bool seg_mode = (a.is_boundary & 8) != 0;
    bool commit_m1 = !seg_mode && !is_ragged && (a.tokens == 1 || sub_bs == 1) && ((a.is_boundary & 2) != 0);

    if (a.tokens > 0) {
        lf_pdl_wait();
    }

    float pre_attn = 0.f;
    bf16_t pre_prev_bf = (bf16_t)0;
    if (t < a.tokens && c < a.dim && a.partial_out) {
        int64_t idx = (int64_t)t * a.dim + c;
        pre_attn = lf_bf(a.attn_in[idx]);
        pre_prev_bf = a.partial_prev[idx];
    }

    const float* part = (const float*)a.x;
    if (c < a.dim) {
        if (t < a.tokens) {
            float sum = 0.f;
            for (int k = 0; k < top_k; ++k) {
                sum += part[((int64_t)t * top_k + k) * a.dim + c];
            }
            bf16_t cur_bf = lf_tobf(sum);
            s_x[8 + t_local][c_local] = cur_bf;
            if (!seg_mode && a.save_x && (is_ragged || a.tokens <= 32 || t + hist >= a.tokens)) {
                a.save_x[(int64_t)t * a.dim + c] = cur_bf;
            }
        }
        if (sub_bs != 1 && t_local < hist && t_base > 0) {
            int t_halo = t_base - hist + t_local;
            if (t_halo >= 0 && t_halo < a.tokens) {
                float hsum = 0.f;
                for (int k = 0; k < top_k; ++k) {
                    hsum += part[((int64_t)t_halo * top_k + k) * a.dim + c];
                }
                s_x[8 - hist + t_local][c_local] = lf_tobf(hsum);
            }
        }
    }
    __syncthreads();

    if (t < a.tokens && c < a.dim) {
        float scale = rsqrtf((float)(ksz + 1));
        int64_t idx = (int64_t)t * a.dim + c;
        bf16_t cur_bf = s_x[8 + t_local][c_local];
        int local_t = seg_mode
            ? ((const int32_t*)a.save_x)[4 + t]
            : (is_ragged
                ? (t - ((const int32_t*)a.cache)[t])
                : ((sub_bs > 0) ? (t % sub_bs) : t));
        bf16_t* cache_ptr = is_ragged
            ? nullptr
            : ((!seg_mode && sub_bs > 0) ? ((bf16_t* const*)a.cache)[t / sub_bs] : (bf16_t*)a.cache);

        float acc = 0.f;
        for (int tap = 0; tap < ksz; ++tap) {
            int lag = ksz - 1 - tap;
            float val = (local_t >= lag)
                ? lf_bf(s_x[8 + t_local - lag][c_local])
                : (cache_ptr ? lf_bf(cache_ptr[(int64_t)(hist + local_t - lag) * a.dim + c]) : 0.f);
            float w = lf_bf(__ldg(a.weight + (int64_t)c * ksz + tap));
            acc = fmaf(val, w, acc);
        }
        if (commit_m1 && hist > 0 && cache_ptr) {
            for (int s = 0; s < hist - 1; ++s) {
                cache_ptr[(int64_t)s * a.dim + c] = cache_ptr[(int64_t)(s + 1) * a.dim + c];
            }
            cache_ptr[(int64_t)(hist - 1) * a.dim + c] = cur_bf;
        }
        bf16_t y_bf = lf_tobf((acc + lf_bf(cur_bf)) * scale);
        if (a.out) a.out[idx] = y_bf;

        if (a.partial_out) {
            float mlp = lf_bf(y_bf);
            if (is_bnd) {
                if (a.save_block_out) a.save_block_out[idx] = pre_prev_bf;
                a.partial_out[idx] = lf_tobf(pre_attn + mlp);
            } else {
                float p = lf_bf(pre_prev_bf);
                a.partial_out[idx] = lf_tobf(lf_rbf(p + pre_attn) + mlp);
            }
        }
    }
    lf_pdl_launch();
}

// Commit ragged prefill ShortConv tails (`grid = [ceil(dim / 256), num_segs, 1], block = [256, 1, 1]`):
// `a.y` = `const bf16_t* verify_x [total_tokens, w_super]`, `a.x` = `bf16_t* const* dst_caches [rows]`,
// `a.z` = `const int32_t* seg_bounds [rows * 2]` (`[seg_start, seg_end]`), `a.rows = num_segs`, `a.width = dim`,
// `a.h_super = kernel`, `a.w_super = in_stride` (`0` -> `dim`).
LF_KERNEL(ink2_sconv_commit_ragged, Ink2VisElemArgs) {
    const int b = (int)blockIdx.y;
    const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    lf_pdl_wait();
    if (b >= a.rows || c >= a.width) {
        lf_pdl_launch();
        return;
    }
    bf16_t* const* dst_caches = (bf16_t* const*)a.x;
    const int32_t* bounds = (const int32_t*)a.z;
    const int seg_start = bounds[b * 2 + 0];
    const int seg_end   = bounds[b * 2 + 1];
    const int seg_len   = seg_end - seg_start;
    const int hist      = a.h_super - 1;
    const int in_stride = (a.w_super > 0) ? a.w_super : a.width;
    bf16_t* dst = dst_caches[b];
    for (int s = 0; s < hist; ++s) {
        int off_from_end = hist - s;
        bf16_t v = (seg_len >= off_from_end)
            ? a.y[(int64_t)(seg_end - off_from_end) * in_stride + c]
            : (bf16_t)0;
        dst[(int64_t)s * a.width + c] = v;
    }
    lf_pdl_launch();
}
