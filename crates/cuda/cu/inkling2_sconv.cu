// Inkling 2 static (`1/sqrt(5)`) & dynamic (`1/3`) ShortConvolution + speculative commit.
#include "inkling2_common.cuh"

LF_KERNEL(ink2_sconv_fwd, Ink2SconvArgs) {
    int t = blockIdx.x;
    if (t >= a.tokens) return;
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
}

// Single-visit prefill ShortConv commit: `a._pad` optionally carries `in_stride` (`> 0 ? a._pad : a.dim`,
// e.g. `kv_dim + dyn_cols` on packed global `[wk ; k_sconv_proj]` outputs; distinct from
// `ink2_sconv_commit_batched` below, where `a._pad` encodes `(kv_dim << 16) | count` over contiguous saves).
LF_KERNEL(ink2_sconv_commit, Ink2SconvCommitArgs) {
    if (a.accepted <= 0) return;
    int hist = a.kernel - 1;
    int in_stride = (a._pad > 0) ? a._pad : a.dim;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < a.dim; c += gridDim.x * blockDim.x) {
        bf16_t tmp[8];
        for (int s = 0; s < hist; ++s) {
            int global_off = a.accepted + s;
            tmp[s] = (global_off < hist)
                ? a.cache[(int64_t)global_off * a.dim + c]
                : a.verify_x[(int64_t)(global_off - hist) * in_stride + c];
        }
        for (int s = 0; s < hist; ++s) {
            a.cache[(int64_t)s * a.dim + c] = tmp[s];
        }
    }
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
    if (item >= count) return;
    int eff_acc = (a.cache != nullptr)
        ? ((const int32_t*)a.cache)[item / max(1, a.accepted)]
        : a.accepted;
    if (eff_acc <= 0) return;

    const uint64_t* pairs = (const uint64_t*)a.verify_x;
    const bf16_t* vx = (const bf16_t*)pairs[item * 2 + 0];
    bf16_t* cache = (bf16_t*)pairs[item * 2 + 1];
    int cur_dim = ((item & 3) < 2 && kv_dim > 0) ? kv_dim : a.dim;
    int hist = a.kernel - 1;

    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cur_dim; c += gridDim.x * blockDim.x) {
        bf16_t tmp[8];
        for (int s = 0; s < hist; ++s) {
            int global_off = eff_acc + s;
            tmp[s] = (global_off < hist)
                ? cache[(int64_t)global_off * cur_dim + c]
                : vx[(int64_t)(global_off - hist) * cur_dim + c];
        }
        for (int s = 0; s < hist; ++s) {
            cache[(int64_t)s * cur_dim + c] = tmp[s];
        }
    }
}

// 2D SM-filling static ShortConvolution (`grid = [tokens, ceil(dim/256), 1], block = [256, 1, 1]`),
// with optional verify-input save (`save_x`) and optional residual/block finalize (`partial_out`).
LF_KERNEL(ink2_sconv_2d_fwd, Ink2Sconv2dArgs) {
    int t = blockIdx.x;
    int c = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    if (t >= a.tokens || c >= a.dim) return;

    int sub_bs = a.is_boundary >> 8;
    int is_bnd = a.is_boundary & 1;
    int b_slot = (sub_bs > 0) ? (t / sub_bs) : 0;
    int local_t = (sub_bs > 0) ? (t % sub_bs) : t;
    const bf16_t* cache_ptr = (sub_bs > 0) ? ((const bf16_t* const*)a.cache)[b_slot] : a.cache;

    int hist = a.kernel - 1;
    float scale = rsqrtf((float)(a.kernel + 1));
    int64_t idx = (int64_t)t * a.dim + c;
    bf16_t cur_bf = a.x[idx];
    if (a.save_x) a.save_x[idx] = cur_bf;

    float acc = 0.f;
    for (int tap = 0; tap < a.kernel; ++tap) {
        int lag = a.kernel - 1 - tap;
        float val = (local_t >= lag)
            ? lf_bf(a.x[(int64_t)(t - lag) * a.dim + c])
            : lf_bf(cache_ptr[(int64_t)(hist + local_t - lag) * a.dim + c]);
        float w = lf_bf(__ldg(a.weight + (int64_t)c * a.kernel + tap));
        acc = fmaf(val, w, acc);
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
}

// Single-wave fused `moe_combine_partials` + `sconv_2d_fwd` + residual finalize for `tokens <= 16`
// (`grid = [ceil(dim / 16), 1, 1], block = [256, 1, 1]` = 16 token rows × 16 feature cols).
// `a.x` points to `const float* partials[tokens * top_k, dim]`, `a.kernel = (top_k << 16) | sconv_kernel`.
LF_KERNEL(ink2_moe_combine_sconv_2d, Ink2Sconv2dArgs) {
    __shared__ bf16_t s_x[16][16];

    int c_local = threadIdx.x & 15;
    int t = threadIdx.x >> 4; // 0..15
    int c = (int)blockIdx.x * 16 + c_local;
    int top_k = (a.kernel >> 16) & 0xFFFF;
    int ksz = a.kernel & 0xFFFF;
    int is_bnd = a.is_boundary & 1;

    lf_pdl_wait();

    if (t < a.tokens && c < a.dim) {
        const float* part = (const float*)a.x;
        float sum = 0.f;
        for (int k = 0; k < top_k; ++k) {
            sum += part[((int64_t)t * top_k + k) * a.dim + c];
        }
        bf16_t cur_bf = lf_tobf(sum);
        s_x[t][c_local] = cur_bf;
        if (a.save_x) a.save_x[(int64_t)t * a.dim + c] = cur_bf;
    }
    __syncthreads();

    if (t < a.tokens && c < a.dim) {
        int hist = ksz - 1;
        float scale = rsqrtf((float)(ksz + 1));
        int64_t idx = (int64_t)t * a.dim + c;
        bf16_t cur_bf = s_x[t][c_local];

        float acc = 0.f;
        for (int tap = 0; tap < ksz; ++tap) {
            int lag = ksz - 1 - tap;
            float val = (t >= lag)
                ? lf_bf(s_x[t - lag][c_local])
                : lf_bf(a.cache[(int64_t)(hist + t - lag) * a.dim + c]);
            float w = lf_bf(__ldg(a.weight + (int64_t)c * ksz + tap));
            acc = fmaf(val, w, acc);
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
    }
    lf_pdl_launch();
}
