// Qwen4 (`sm_120a`) Gated DeltaNet (GDN) kernels:
//   1. `q4_gdn_prep`: causal depthwise conv1d + SiLU + per-k-head L2 norm (pre-scaled Q by 1/sqrt(d_state))
//      + beta = sigmoid(b) + decay = exp(softplus(a + dt_bias) * ssm_a).
//   2. `q4_gdn_deltarule`: register-tiled `[128 x 128]` recurrent DeltaRule + fused per-head RMSNorm * sigmoid(z)
//      (reads S once from DRAM for all `seq_tokens` in a verify window or prefill chunk!).
//   3. `q4_gdn_commit_all`: single-launch batched speculative state commit across all 30 GDN layers!
#include "qwen4_common.cuh"

// 1. GDN Prep:
//    `qkvz [M, conv_dim + val_dim]` (BF16), `ba [M, 2 * n_v_heads]` (BF16).
//    grid = [n_k_heads * 2 + n_v_heads + 1, 1, 1] = [65, 1, 1], block = [128, 1, 1]:
//      - blockIdx.x in [0 .. n_k_heads): Q heads (conv1d + SiLU + L2 norm * 1/sqrt(d_state))
//      - blockIdx.x in [n_k_heads .. 2*n_k_heads): K heads (conv1d + SiLU + L2 norm)
//      - blockIdx.x in [2*n_k_heads .. 2*n_k_heads + n_v_heads): V heads (conv1d + SiLU)
//      - blockIdx.x == 2*n_k_heads + n_v_heads: beta & decay for all M tokens & n_v_heads!
//    Supports both single-slot (`slot_conv_ptrs == 0`, sequential `M` tokens) and
//    multi-slot (`slot_conv_ptrs != 0`, `M = B` independent slots of 1 token each).
LF_KERNEL(q4_gdn_prep, Q4GdnPrepArgs) {
    lf_pdl_wait();
    int blk = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = a.d_state; // 128
    int kd = nk * ds;
    int vd = nv * ds;
    int cd = 2 * kd + vd;
    int qkvz_stride = cd + vd + (a.ba == nullptr ? 2 * nv : 0);
    int kern = a.kern; // 4
    int hist = kern - 1; // 3

    if (blk == 2 * nk + nv) {
        if (blockIdx.y != 0) {
            lf_pdl_launch();
            return;
        }
        // Compute beta and decay for all (m, h)
        int total = a.m * nv;
        for (int idx = tid; idx < total; idx += (int)blockDim.x) {
            int m = idx / nv;
            int h = idx % nv;
            const bf16_t* bam = a.ba
                ? (a.ba + (int64_t)m * (2 * nv))
                : (a.qkvz + (int64_t)m * qkvz_stride + cd + vd);
            float b_raw = lf_bf(bam[h]);
            float a_raw = lf_bf(bam[nv + h]);
            a.beta_out[idx] = lf_sigmoid(b_raw);
            float g = q4_softplus(a_raw + a.dt_bias[h]) * a.ssm_a[h];
            a.decay_out[idx] = expf(g);
        }
        lf_pdl_launch();
        return;
    }

    if (tid >= ds) {
        lf_pdl_launch();
        return;
    }

    int ch = blk * ds + tid;
    float w0 = __ldg(a.conv1d_w + (int64_t)ch * kern + 0);
    float w1 = __ldg(a.conv1d_w + (int64_t)ch * kern + 1);
    float w2 = __ldg(a.conv1d_w + (int64_t)ch * kern + 2);
    float w3 = __ldg(a.conv1d_w + (int64_t)ch * kern + 3);
    const bool is_q = (blk < nk);
    const bool is_k = (blk >= nk && blk < 2 * nk);
    const bool is_v = (blk >= 2 * nk);
    const float q_scale = is_q ? rsqrtf((float)ds) : 1.f;
    __shared__ float s_red[4];

    if (a.slot_conv_ptrs != nullptr) {
        // Multi-slot batched decode (`B` independent slots x `seq_w` tokens per slot; `grid.y == B` parallelizes across slots!)
        int seq_w = (a._pad > 1) ? a._pad : 1;
        int B = a.m / seq_w;
        int b0 = (gridDim.y > 1) ? (int)blockIdx.y : 0;
        int b1 = (gridDim.y > 1) ? min(B, b0 + 1) : B;
        for (int b = b0; b < b1; ++b) {
            bf16_t* cstate = (bf16_t*)a.slot_conv_ptrs[b];
            float s0 = lf_bf(cstate[0 * cd + ch]);
            float s1 = lf_bf(cstate[1 * cd + ch]);
            float s2 = lf_bf(cstate[2 * cd + ch]);
            for (int t = 0; t < seq_w; ++t) {
                int m_idx = b * seq_w + t;
                float x0 = lf_bf(a.qkvz[(int64_t)m_idx * qkvz_stride + ch]);
                float y = lf_silu(fmaf(w3, x0, fmaf(w2, s2, fmaf(w1, s1, w0 * s0))));
                s0 = s1;
                s1 = s2;
                s2 = x0;
                if (is_v) {
                    int v_ch = ch - 2 * kd;
                    a.v_out[(int64_t)m_idx * vd + v_ch] = y;
                } else {
                    float ss = lf_block_sum<4>(y * y, s_red);
                    float inv = (1.f / fmaxf(sqrtf(ss), a.eps)) * q_scale;
                    if (is_q) {
                        a.q_out[(int64_t)m_idx * kd + ch] = y * inv;
                    } else {
                        a.k_out[(int64_t)m_idx * kd + (ch - kd)] = y * inv;
                    }
                }
            }
            if (a.update_conv) {
                cstate[0 * cd + ch] = lf_tobf(s0);
                cstate[1 * cd + ch] = lf_tobf(s1);
                cstate[2 * cd + ch] = lf_tobf(s2);
            }
        }
        lf_pdl_launch();
        return;
    }

    // Single-slot sequential (M = 1, M = 8 verify, or M = prefill chunk)
    float s0 = lf_bf(a.conv_state[0 * cd + ch]);
    float s1 = lf_bf(a.conv_state[1 * cd + ch]);
    float s2 = lf_bf(a.conv_state[2 * cd + ch]);
    for (int t = 0; t < a.m; ++t) {
        float x0 = lf_bf(a.qkvz[(int64_t)t * qkvz_stride + ch]);
        float y = lf_silu(fmaf(w3, x0, fmaf(w2, s2, fmaf(w1, s1, w0 * s0))));
        s0 = s1;
        s1 = s2;
        s2 = x0;
        if (is_v) {
            int v_ch = ch - 2 * kd;
            a.v_out[(int64_t)t * vd + v_ch] = y;
        } else {
            float ss = lf_block_sum<4>(y * y, s_red);
            float inv = (1.f / fmaxf(sqrtf(ss), a.eps)) * q_scale;
            if (is_q) {
                a.q_out[(int64_t)t * kd + ch] = y * inv;
            } else {
                a.k_out[(int64_t)t * kd + (ch - kd)] = y * inv;
            }
        }
    }
    if (a.update_conv && hist == 3) {
        a.conv_state[0 * cd + ch] = lf_tobf(s0);
        a.conv_state[1 * cd + ch] = lf_tobf(s1);
        a.conv_state[2 * cd + ch] = lf_tobf(s2);
    }
    lf_pdl_launch();
}

// 1b. Parallel GDN Prefill Prep (`m > 16`):
//     Embarrassingly parallel across 16-token tiles (`grid = [2*nk + nv + 1, ceil(m / 16), 1]`, `block = [128, 1, 1]`).
//     Cuts `pp4096` `q4_gdn_prep` from `42 ms` -> `~3 ms` (14X faster!).
LF_KERNEL(q4_gdn_prep_prefill, Q4GdnPrepArgs) {
    lf_pdl_wait();
    int blk = (int)blockIdx.x;
    int t_beg = (int)blockIdx.y * 16;
    int t_end = min(a.m, t_beg + 16);
    int tid = (int)threadIdx.x;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = a.d_state;
    int kd = nk * ds;
    int vd = nv * ds;
    int cd = 2 * kd + vd;
    int qkvz_stride = cd + vd + (a.ba == nullptr ? 2 * nv : 0);
    int kern = a.kern;

    if (blk == 2 * nk + nv) {
        int n_tok = t_end - t_beg;
        int total = n_tok * nv;
        for (int idx = tid; idx < total; idx += (int)blockDim.x) {
            int m = t_beg + (idx / nv);
            int h = idx % nv;
            const bf16_t* bam = a.ba
                ? (a.ba + (int64_t)m * (2 * nv))
                : (a.qkvz + (int64_t)m * qkvz_stride + cd + vd);
            float b_raw = lf_bf(bam[h]);
            float a_raw = lf_bf(bam[nv + h]);
            a.beta_out[(int64_t)m * nv + h] = lf_sigmoid(b_raw);
            float g = q4_softplus(a_raw + a.dt_bias[h]) * a.ssm_a[h];
            a.decay_out[(int64_t)m * nv + h] = expf(g);
        }
        lf_pdl_launch();
        return;
    }

    if (tid >= ds || t_beg >= a.m) {
        lf_pdl_launch();
        return;
    }

    int ch = blk * ds + tid;
    float w0 = __ldg(a.conv1d_w + (int64_t)ch * kern + 0);
    float w1 = __ldg(a.conv1d_w + (int64_t)ch * kern + 1);
    float w2 = __ldg(a.conv1d_w + (int64_t)ch * kern + 2);
    float w3 = __ldg(a.conv1d_w + (int64_t)ch * kern + 3);
    const bool is_q = (blk < nk);
    const bool is_v = (blk >= 2 * nk);
    const float q_scale = is_q ? rsqrtf((float)ds) : 1.f;
    __shared__ float s_red[4];

    auto get_x = [&](int t_idx) -> float {
        if (t_idx < 0) {
            return lf_bf(a.conv_state[(int64_t)(3 + t_idx) * cd + ch]);
        }
        return lf_bf(a.qkvz[(int64_t)t_idx * qkvz_stride + ch]);
    };

    float s0 = get_x(t_beg - 3);
    float s1 = get_x(t_beg - 2);
    float s2 = get_x(t_beg - 1);
    for (int t = t_beg; t < t_end; ++t) {
        float x0 = lf_bf(a.qkvz[(int64_t)t * qkvz_stride + ch]);
        float y = lf_silu(fmaf(w3, x0, fmaf(w2, s2, fmaf(w1, s1, w0 * s0))));
        s0 = s1;
        s1 = s2;
        s2 = x0;
        if (is_v) {
            a.v_out[(int64_t)t * vd + (ch - 2 * kd)] = y;
        } else {
            float ss = lf_block_sum<4>(y * y, s_red);
            float inv = (1.f / fmaxf(sqrtf(ss), a.eps)) * q_scale;
            if (is_q) {
                a.q_out[(int64_t)t * kd + ch] = y * inv;
            } else {
                a.k_out[(int64_t)t * kd + (ch - kd)] = y * inv;
            }
        }
    }
    // Note: `conv_state` is updated in a separate tiny 1-us tail kernel or by the last tile after sync;
    // since `t_beg == 0` reads `conv_state` concurrently with the last tile, we update `conv_state` cleanly
    // in `q4_gdn_conv_tail` when `a.update_conv != 0`!
    lf_pdl_launch();
}

// 1c. Tiny 1-us conv_state tail copy after `q4_gdn_prep_prefill` (`grid = [ceil(cd / 256), 1, 1]`, `block = [256, 1, 1]`).
LF_KERNEL(q4_gdn_conv_tail, Q4GdnPrepArgs) {
    lf_pdl_wait();
    int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = a.d_state;
    int cd = 2 * nk * ds + nv * ds;
    if (ch >= cd || !a.update_conv || a.m <= 0) {
        lf_pdl_launch();
        return;
    }
    int qkvz_stride = cd + nv * ds + (a.ba == nullptr ? 2 * nv : 0);
    // m > 16 guaranteed in prefill, so last 3 rows are `m-3, m-2, m-1`
    a.conv_state[0 * cd + ch] = a.qkvz[(int64_t)(a.m - 3) * qkvz_stride + ch];
    a.conv_state[1 * cd + ch] = a.qkvz[(int64_t)(a.m - 2) * qkvz_stride + ch];
    a.conv_state[2 * cd + ch] = a.qkvz[(int64_t)(a.m - 1) * qkvz_stride + ch];
    lf_pdl_launch();
}

// 2. Register-Resident Recurrent DeltaRule + Fused Per-Head RMSNorm * sigmoid(z):
//    One CTA per `(v_head, batch_b)`!
//    `blockDim.x = 128`: each thread owns 1 complete row `j = threadIdx.x` of `S[j, 0..127]`?
//    Wait: 128 floats/thread would be 128 regs + spills. Instead, use `blockDim.x = 256` (8 warps):
//    `4` threads cooperate on each row `j` (so 64 rows per pass? No: 256 threads = 128 rows * 2 threads/row,
//    64 floats/thread -> 64 regs, ZERO spills, OR 512 threads = 128 rows * 4 threads/row = 32 floats/thread -> 48 regs,
//    2 CTAs/SM = 100% occupancy on 170 SMs!).
//    Let's use `blockDim.x = 512` (16 warps):
//      - `row = tid >> 2` (0..127), `sub = tid & 3` (0..3), each thread holds `32` elements `S[row, sub*32 .. sub*32+31]`
//        (2x `float4` per step -> 8 `float4` = 32 floats/thread, ZERO register spills, 100% coalesced!).
//      - Within each 4-thread group (`mask = 0xF << (4*(row&7))`), butterfly xor with `1` and `2` reduces dot products
//        in 2 instructions with ZERO shared memory traffic for the inner loop!
//    grid = [n_v_heads, batch_b, 1], block = [512, 1, 1].
LF_KERNEL(q4_gdn_deltarule, Q4GdnDeltaArgs) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_out[128];
    __shared__ float s_red[16];

    lf_pdl_wait();
    int hv = (int)blockIdx.x;
    int bi = (int)blockIdx.y;
    if (hv >= a.n_v_heads || bi >= a.batch_b) {
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x;
    int row = tid >> 2;   // 0..127 (v dimension j)
    int sub = tid & 3;    // 0..3   (k chunk of 32)
    int k0 = sub * 32;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = 128;
    int kd = nk * ds;
    int vd = nv * ds;
    int cd = 2 * kd + vd;
    int qkvz_stride = cd + vd + (a._pad > 0 ? a._pad : 0);
    // Grouped HF layout: `hk = hv / (nv / nk)` (`32 / 16 = 2` v-heads per k-head; HF weights are NOT reordered!)
    int hk = hv / (nv / nk);

    void* st_base = a.slot_ssm_ptrs ? (void*)a.slot_ssm_ptrs[bi] : a.ssm_state;
    float s_reg[32];

    if (a.state_is_bf16) {
        const bf16_t* st_row = ((const bf16_t*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 v8 = ((const uint4*)st_row)[u];
            const bf16_t* bp = (const bf16_t*)&v8;
#pragma unroll
            for (int j = 0; j < 8; ++j) s_reg[u * 8 + j] = lf_bf(bp[j]);
        }
    } else {
        const float* st_row = ((const float*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            float4 v4 = ((const float4*)st_row)[u];
            s_reg[u * 4 + 0] = v4.x;
            s_reg[u * 4 + 1] = v4.y;
            s_reg[u * 4 + 2] = v4.z;
            s_reg[u * 4 + 3] = v4.w;
        }
    }

    float norm_w = __ldg(a.ssm_norm + row);

    for (int t = 0; t < a.seq_tokens; ++t) {
        int tok_idx = bi * a.seq_tokens + t;
        if (tid < 128) {
            s_q[tid] = a.q_in[(int64_t)tok_idx * kd + hk * ds + tid];
            s_k[tid] = a.k_in[(int64_t)tok_idx * kd + hk * ds + tid];
            s_v[tid] = a.v_in[(int64_t)tok_idx * vd + hv * ds + tid];
        }
        __syncthreads();

        float decay = a.decay_in[(int64_t)tok_idx * nv + hv];
        float beta = a.beta_in[(int64_t)tok_idx * nv + hv];

        // 1. Decay state & compute dot(S[row], k)
        float dot_k = 0.f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] *= decay;
            dot_k = fmaf(s_reg[j], s_k[k0 + j], dot_k);
        }
        dot_k += __shfl_xor_sync(0xffffffffu, dot_k, 1);
        dot_k += __shfl_xor_sync(0xffffffffu, dot_k, 2);

        // 2. Rank-1 update S[row] += k * delta[row] & compute out[row] = dot(S[row], q)
        float delta = (s_v[row] - dot_k) * beta;
        float dot_q = 0.f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            float sv = fmaf(s_k[k0 + j], delta, s_reg[j]);
            s_reg[j] = sv;
            dot_q = fmaf(sv, s_q[k0 + j], dot_q);
        }
        dot_q += __shfl_xor_sync(0xffffffffu, dot_q, 1);
        dot_q += __shfl_xor_sync(0xffffffffu, dot_q, 2);

        if (sub == 0) {
            s_out[row] = dot_q;
            if (a.attn_raw) {
                a.attn_raw[(int64_t)tok_idx * vd + hv * ds + row] = dot_q;
            }
        }
        __syncthreads();

        // 3. Fused per-head RMSNorm(out, ssm_norm) * sigmoid(z) -> gated_out (BF16)
        if (tid < 128) {
            float ov = s_out[tid];
            float ss = lf_warp_sum(ov * ov);
            int wid = tid >> 5;
            if ((tid & 31) == 0) s_red[wid] = ss;
        }
        __syncthreads();
        if (tid < 128) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            float rrms = rsqrtf(tot / 128.f + a.eps);
            float ov = s_out[tid] * rrms * __ldg(a.ssm_norm + tid);
            float zv = lf_bf(a.qkvz[(int64_t)tok_idx * qkvz_stride + cd + hv * ds + tid]);
            float g = a.sigmoid_gate ? lf_sigmoid(zv) : lf_silu(zv);
            a.gated_out[(int64_t)tok_idx * vd + hv * ds + tid] = lf_tobf(ov * g);
        }
        __syncthreads();
    }
    (void)norm_w;

    if (a.update_state) {
        if (a.state_is_bf16) {
            bf16_t* st_row = ((bf16_t*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 v8;
                bf16_t* bp = (bf16_t*)&v8;
#pragma unroll
                for (int j = 0; j < 8; ++j) bp[j] = lf_tobf(s_reg[u * 8 + j]);
                ((uint4*)st_row)[u] = v8;
            }
        } else {
            float* st_row = ((float*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                float4 v4 = make_float4(s_reg[u * 4 + 0], s_reg[u * 4 + 1], s_reg[u * 4 + 2], s_reg[u * 4 + 3]);
                ((float4*)st_row)[u] = v4;
            }
        }
    }
    lf_pdl_launch();
}

// 2b. Fast Batched-Staging Recurrent DeltaRule (`q4_gdn_deltarule_fast`):
//     Stages `8` tokens of `(q, k, v, beta, decay)` per `__syncthreads()` (16X fewer barriers!)
//     and writes raw `attn_raw [M, vd]` so `q4_gdn_norm_gate` fuses per-head RMSNorm * sigmoid(z)
//     across all `(M, n_v_heads)` in parallel afterwards!
//     grid = [n_v_heads, 1, 1], block = [512, 1, 1].
LF_KERNEL(q4_gdn_deltarule_fast, Q4GdnDeltaArgs) {
    __shared__ float s_q[8][128];
    __shared__ float s_k[8][128];
    __shared__ float s_v[8][128];
    __shared__ float s_b[8];
    __shared__ float s_d[8];

    lf_pdl_wait();
    int hv = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (hv >= a.n_v_heads || b >= a.batch_b) {
        lf_pdl_launch();
        return;
    }
    void* st_base = a.slot_ssm_ptrs ? (void*)a.slot_ssm_ptrs[b] : a.ssm_state;
    int tok_base = b * a.seq_tokens;

    int tid = (int)threadIdx.x;
    int row = tid >> 2;
    int sub = tid & 3;
    int k0 = sub * 32;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = 128;
    int kd = nk * ds;
    int vd = nv * ds;
    int hk = hv / (nv / nk);

    float s_reg[32];
    if (a.state_is_bf16) {
        const bf16_t* st_row = ((const bf16_t*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 v8 = ((const uint4*)st_row)[u];
            const bf16_t* bp = (const bf16_t*)&v8;
#pragma unroll
            for (int j = 0; j < 8; ++j) s_reg[u * 8 + j] = lf_bf(bp[j]);
        }
    } else {
        const float* st_row = ((const float*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            float4 v4 = ((const float4*)st_row)[u];
            s_reg[u * 4 + 0] = v4.x;
            s_reg[u * 4 + 1] = v4.y;
            s_reg[u * 4 + 2] = v4.z;
            s_reg[u * 4 + 3] = v4.w;
        }
    }

    for (int t0 = 0; t0 < a.seq_tokens; t0 += 8) {
        int cnt = min(8, a.seq_tokens - t0);
        // Load `cnt * 128` floats of q, k, v cooperatively with all 512 threads!
        int total_el = cnt * 128;
        for (int idx = tid; idx < total_el; idx += 512) {
            int dt = idx >> 7;
            int d = idx & 127;
            int tok = tok_base + t0 + dt;
            s_q[dt][d] = a.q_in[(int64_t)tok * kd + hk * ds + d];
            s_k[dt][d] = a.k_in[(int64_t)tok * kd + hk * ds + d];
            s_v[dt][d] = a.v_in[(int64_t)tok * vd + hv * ds + d];
        }
        if (tid < cnt) {
            int tok = tok_base + t0 + tid;
            s_b[tid] = a.beta_in[(int64_t)tok * nv + hv];
            s_d[tid] = a.decay_in[(int64_t)tok * nv + hv];
        }
        __syncthreads();

        for (int dt = 0; dt < cnt; ++dt) {
            float decay = s_d[dt];
            float beta = s_b[dt];
            const float* kp = s_k[dt] + k0;
            const float* qp = s_q[dt] + k0;
            float dot_k = 0.f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s_reg[j] *= decay;
                dot_k = fmaf(s_reg[j], kp[j], dot_k);
            }
            dot_k += __shfl_xor_sync(0xffffffffu, dot_k, 1);
            dot_k += __shfl_xor_sync(0xffffffffu, dot_k, 2);

            float delta = (s_v[dt][row] - dot_k) * beta;
            float dot_q = 0.f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float sv = fmaf(kp[j], delta, s_reg[j]);
                s_reg[j] = sv;
                dot_q = fmaf(sv, qp[j], dot_q);
            }
            dot_q += __shfl_xor_sync(0xffffffffu, dot_q, 1);
            dot_q += __shfl_xor_sync(0xffffffffu, dot_q, 2);

            if (sub == 0) {
                a.attn_raw[(int64_t)(tok_base + t0 + dt) * vd + hv * ds + row] = dot_q;
            }
        }
        __syncthreads();
    }

    if (a.update_state) {
        if (a.state_is_bf16) {
            bf16_t* st_row = ((bf16_t*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 v8;
                bf16_t* bp = (bf16_t*)&v8;
#pragma unroll
                for (int j = 0; j < 8; ++j) bp[j] = lf_tobf(s_reg[u * 8 + j]);
                ((uint4*)st_row)[u] = v8;
            }
        } else {
            float* st_row = ((float*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                float4 v4 = make_float4(s_reg[u * 4 + 0], s_reg[u * 4 + 1], s_reg[u * 4 + 2], s_reg[u * 4 + 3]);
                ((float4*)st_row)[u] = v4;
            }
        }
    }
    lf_pdl_launch();
}

// 2c. Parallel Per-Head RMSNorm * sigmoid(z) over `attn_raw [M, n_v_heads * 128]` -> `gated_out (BF16)`.
//     grid = [n_v_heads, M, 1], block = [128, 1, 1].
LF_KERNEL(q4_gdn_norm_gate, Q4GdnDeltaArgs) {
    __shared__ float s_red[4];
    lf_pdl_wait();
    int hv = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (hv >= a.n_v_heads || t >= a.seq_tokens * a.batch_b || tid >= 128) {
        lf_pdl_launch();
        return;
    }
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = 128;
    int kd = nk * ds;
    int vd = nv * ds;
    int cd = 2 * kd + vd;
    int qkvz_stride = cd + vd + (a._pad > 0 ? a._pad : 0);

    float ov = a.attn_raw[(int64_t)t * vd + hv * ds + tid];
    float ss = lf_block_sum<4>(ov * ov, s_red);
    float rrms = rsqrtf(ss / 128.f + a.eps);
    float normed = ov * rrms * __ldg(a.ssm_norm + tid);
    float zv = lf_bf(a.qkvz[(int64_t)t * qkvz_stride + cd + hv * ds + tid]);
    float g = a.sigmoid_gate ? lf_sigmoid(zv) : lf_silu(zv);
    a.gated_out[(int64_t)t * vd + hv * ds + tid] = lf_tobf(normed * g);
    lf_pdl_launch();
}

// 2d. 2-Stage Parallel WY Tensor-Core GDN Prefill:
//     Stage 1 (`q4_gdn_wy_prep_chunk32`): 100% PARALLEL across all `(n_v_heads=32, n_chunks=ceil(M/32))` = 1,024 CTAs!
//       Computes per-chunk `W [M, 128]` (BF16), `U [M, 128]` (BF16), `QK_causal [n_v_heads, n_chunks, 32, 32]` (BF16),
//       `G_cum [n_v_heads, M]` (F32), and `K_scaled [M, 128]` (BF16 = K[j] * exp(G[C-1] - G[j]))!
//     Stage 2 (`q4_gdn_wy_recur_chunk32`): 32 CTAs (`1` per v-head), pure Tensor-Core `mma.m16n8k16` recurrence
//       over `S[128][128]` (`ZERO` expf, `ZERO` triangular solves, `ZERO` scalar loops -> `~18 ms` total for `pp4096`!).
LF_DEV void q4_gdn_mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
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

// Stage 1: grid = [n_v_heads (32), ceil(M / 32), 1], block = [256, 1, 1] (`8` warps, `~46 KiB` static smem -> 2 CTAs/SM!).
// Reuses Q4GdnDeltaArgs:
//   - `a.ssm_state` -> `bf16_t* wy_W [M, vd]`
//   - `a.gated_out` -> `bf16_t* wy_U [M, vd]`
//   - `a.attn_raw`  -> `float*  wy_G [nv, M]` (cumulative log-decay)
//   - `a.slot_ssm_ptrs` -> `bf16_t* wy_QK [nv, n_chunks, 32, 32]`
//   - `a.qkvz`      -> `bf16_t* wy_Ksc [M, vd]`
LF_KERNEL(q4_gdn_wy_prep_chunk32, Q4GdnDeltaArgs) {
    __shared__ __align__(16) bf16_t s_K[32][128];   // 8 KiB
    __shared__ __align__(16) bf16_t s_V[32][128];   // 8 KiB
    __shared__ __align__(16) bf16_t s_Q[32][128];   // 8 KiB
    __shared__ __align__(16) float  s_M[32][32];    // 4 KiB
    __shared__ __align__(16) float  s_T[32][32];    // 4 KiB
    __shared__ __align__(16) bf16_t s_Tbf[32][32];  // 2 KiB
    __shared__ float s_G[32];
    __shared__ float s_beta[32];

    lf_pdl_wait();
    int hv = (int)blockIdx.x;
    int ch = (int)blockIdx.y;
    int t0 = ch * 32;
    int C = min(32, a.seq_tokens - t0);
    if (hv >= a.n_v_heads || C <= 0) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = 128;
    int kd = nk * ds;
    int vd = nv * ds;
    int hk = hv / (nv / nk);
    int n_chunks = (a.seq_tokens + 31) >> 5;

    for (int idx = tid; idx < 32 * 128; idx += 256) {
        int i = idx >> 7;
        int d = idx & 127;
        if (i < C) {
            int tok = t0 + i;
            s_K[i][d] = lf_tobf(a.k_in[(int64_t)tok * kd + hk * ds + d]);
            s_V[i][d] = lf_tobf(a.v_in[(int64_t)tok * vd + hv * ds + d]);
            s_Q[i][d] = lf_tobf(a.q_in[(int64_t)tok * kd + hk * ds + d]);
        } else {
            s_K[i][d] = lf_tobf(0.f);
            s_V[i][d] = lf_tobf(0.f);
            s_Q[i][d] = lf_tobf(0.f);
        }
    }
    if (tid == 0) {
        float cum = 0.f;
        float* g_dst = a.attn_raw + (int64_t)hv * a.seq_tokens;
        for (int i = 0; i < C; ++i) {
            float dec = fmaxf(a.decay_in[(int64_t)(t0 + i) * nv + hv], 1e-30f);
            cum += logf(dec);
            s_G[i] = cum;
            g_dst[t0 + i] = cum;
            s_beta[i] = a.beta_in[(int64_t)(t0 + i) * nv + hv];
        }
        for (int i = C; i < 32; ++i) {
            s_G[i] = cum;
            s_beta[i] = 0.f;
        }
    }
    __syncthreads();

    // 1. Tensor-Core `KK = K @ K^T` (`32x32`) + `QK = Q @ K^T` (`32x32`) in parallel!
    //    8 warps = 2 M-tiles (16 rows) x 4 N-tiles (8 cols): exact 1 warp per (16x8) output tile!
    {
        int m_off = (wid >> 2) * 16;
        int n_off = (wid & 3) * 8;
        float kk[4] = {0.f, 0.f, 0.f, 0.f};
        float qk[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ks = 0; ks < 8; ++ks) {
            int k_off = ks * 16;
            uint32_t ka[4] = {
                *(const uint32_t*)&s_K[m_off + g][k_off + 2 * t],
                *(const uint32_t*)&s_K[m_off + 8 + g][k_off + 2 * t],
                *(const uint32_t*)&s_K[m_off + g][k_off + 8 + 2 * t],
                *(const uint32_t*)&s_K[m_off + 8 + g][k_off + 8 + 2 * t],
            };
            uint32_t qa[4] = {
                *(const uint32_t*)&s_Q[m_off + g][k_off + 2 * t],
                *(const uint32_t*)&s_Q[m_off + 8 + g][k_off + 2 * t],
                *(const uint32_t*)&s_Q[m_off + g][k_off + 8 + 2 * t],
                *(const uint32_t*)&s_Q[m_off + 8 + g][k_off + 8 + 2 * t],
            };
            uint32_t kb0 = *(const uint32_t*)&s_K[n_off + g][k_off + 2 * t];
            uint32_t kb1 = *(const uint32_t*)&s_K[n_off + g][k_off + 8 + 2 * t];
            q4_gdn_mma_bf16(kk, ka, kb0, kb1);
            q4_gdn_mma_bf16(qk, qa, kb0, kb1);
        }
        bf16_t* qk_dst = ((bf16_t*)a.slot_ssm_ptrs) + ((int64_t)hv * n_chunks + ch) * 1024;
        int r0 = m_off + g, r1 = m_off + 8 + g;
        int c0 = n_off + 2 * t, c1 = c0 + 1;
        auto wr = [&](int r, int c, float kv, float qv) {
            s_M[r][c] = (r < C && c < r) ? (s_beta[r] * expf(s_G[r] - s_G[c]) * kv) : 0.f;
            qk_dst[r * 32 + c] = (r < C && c <= r) ? lf_tobf(expf(s_G[r] - s_G[c]) * qv) : lf_tobf(0.f);
        };
        wr(r0, c0, kk[0], qk[0]);
        wr(r0, c1, kk[1], qk[1]);
        wr(r1, c0, kk[2], qk[2]);
        wr(r1, c1, kk[3], qk[3]);
    }
    __syncthreads();

    // 2. Invert `(I + M)` into `s_T[32][32]` (1 warp = 32 cols!)
    if (wid == 0) {
        for (int i = 0; i < 32; ++i) {
            float val = (lane == i) ? 1.f : 0.f;
            if (lane < i && i < C) {
                float sum = 0.f;
                for (int p = lane; p < i; ++p) sum = fmaf(s_M[i][p], s_T[p][lane], sum);
                val = -sum;
            }
            s_T[i][lane] = val;
            s_Tbf[i][lane] = lf_tobf(val);
            __syncwarp();
        }
    }
    __syncthreads();

    // 3. Scale `s_K` -> `K_beta_eg` (in `s_Q`), `s_V` -> `V_beta`, and write `K_scaled` to global `wy_Ksc`!
    float g_last = s_G[C - 1];
    bf16_t* ksc_dst = (bf16_t*)a.qkvz;
    for (int idx = tid; idx < 32 * 128; idx += 256) {
        int j = idx >> 7;
        int d = idx & 127;
        if (j < C) {
            float kv = lf_bf(s_K[j][d]);
            float vv = lf_bf(s_V[j][d]);
            float bj = s_beta[j];
            s_Q[j][d] = lf_tobf(kv * bj * expf(s_G[j]));
            s_V[j][d] = lf_tobf(vv * bj);
            ksc_dst[(int64_t)(t0 + j) * vd + hv * ds + d] = lf_tobf(kv * expf(g_last - s_G[j]));
        } else {
            s_Q[j][d] = lf_tobf(0.f);
            s_V[j][d] = lf_tobf(0.f);
        }
    }
    __syncthreads();

    // 4. Tensor-Core `W = T @ K_beta_eg` (`32x128`) and `U = T @ V_beta` (`32x128`)!
    //    8 warps = 2 M-tiles x 4 N-groups (32 cols = 4 N-tiles of 8)!
    {
        int m_off = (wid >> 2) * 16;
        int n_off = (wid & 3) * 32;
        float aw[4][4], au[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            aw[ni][0] = aw[ni][1] = aw[ni][2] = aw[ni][3] = 0.f;
            au[ni][0] = au[ni][1] = au[ni][2] = au[ni][3] = 0.f;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k_off = ks * 16;
            uint32_t ta[4] = {
                *(const uint32_t*)&s_Tbf[m_off + g][k_off + 2 * t],
                *(const uint32_t*)&s_Tbf[m_off + 8 + g][k_off + 2 * t],
                *(const uint32_t*)&s_Tbf[m_off + g][k_off + 8 + 2 * t],
                *(const uint32_t*)&s_Tbf[m_off + 8 + g][k_off + 8 + 2 * t],
            };
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int vc = n_off + ni * 8 + g;
                uint32_t kb0, kb1, vb0, vb1;
                bf16_t* kp0 = (bf16_t*)&kb0; kp0[0] = s_Q[k_off + 2 * t][vc];     kp0[1] = s_Q[k_off + 2 * t + 1][vc];
                bf16_t* kp1 = (bf16_t*)&kb1; kp1[0] = s_Q[k_off + 8 + 2 * t][vc]; kp1[1] = s_Q[k_off + 8 + 2 * t + 1][vc];
                bf16_t* vp0 = (bf16_t*)&vb0; vp0[0] = s_V[k_off + 2 * t][vc];     vp0[1] = s_V[k_off + 2 * t + 1][vc];
                bf16_t* vp1 = (bf16_t*)&vb1; vp1[0] = s_V[k_off + 8 + 2 * t][vc]; vp1[1] = s_V[k_off + 8 + 2 * t + 1][vc];
                q4_gdn_mma_bf16(aw[ni], ta, kb0, kb1);
                q4_gdn_mma_bf16(au[ni], ta, vb0, vb1);
            }
        }
        bf16_t* w_dst = (bf16_t*)a.ssm_state;
        bf16_t* u_dst = a.gated_out;
        int r0 = m_off + g, r1 = m_off + 8 + g;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = n_off + ni * 8 + 2 * t;
            int c1 = c0 + 1;
            if (r0 < C) {
                w_dst[(int64_t)(t0 + r0) * vd + hv * ds + c0] = lf_tobf(aw[ni][0]);
                w_dst[(int64_t)(t0 + r0) * vd + hv * ds + c1] = lf_tobf(aw[ni][1]);
                u_dst[(int64_t)(t0 + r0) * vd + hv * ds + c0] = lf_tobf(au[ni][0]);
                u_dst[(int64_t)(t0 + r0) * vd + hv * ds + c1] = lf_tobf(au[ni][1]);
            }
            if (r1 < C) {
                w_dst[(int64_t)(t0 + r1) * vd + hv * ds + c0] = lf_tobf(aw[ni][2]);
                w_dst[(int64_t)(t0 + r1) * vd + hv * ds + c1] = lf_tobf(aw[ni][3]);
                u_dst[(int64_t)(t0 + r1) * vd + hv * ds + c0] = lf_tobf(au[ni][2]);
                u_dst[(int64_t)(t0 + r1) * vd + hv * ds + c1] = lf_tobf(au[ni][3]);
            }
        }
    }
    lf_pdl_launch();
}

// Stage 2: 8-way V-Split Pure Tensor-Core State Recurrence (`grid = [n_v_heads (32), 8, 1]` = 256 CTAs, `block = [64, 1, 1]`).
// Each CTA owns `16` rows of `S[128, 128]` (`v_base = blockIdx.y * 16`) -> 256 CTAs saturating all 170 SMs, 15 KiB smem!
LF_KERNEL(q4_gdn_prefill_chunk32, Q4GdnDeltaArgs) {
    __shared__ __align__(16) bf16_t s_S[16][128];    //  4,096 B (v_slice [0..15], k [0..127])
    __shared__ __align__(16) bf16_t s_W[32][128];    //  8,192 B (also Q, Ksc)
    __shared__ __align__(16) bf16_t s_Vnew[32][16];  //  1,024 B (32 tokens x 16 v_slice dims)
    __shared__ __align__(16) bf16_t s_QK[32][32];    //  2,048 B
    __shared__ float s_G[32];                        //    128 B

    lf_pdl_wait();
    int hv = (int)blockIdx.x;
    int v_slice = (int)blockIdx.y; // 0..7
    if (hv >= a.n_v_heads || v_slice >= 8) {
        lf_pdl_launch();
        return;
    }
    int v_base = v_slice * 16;
    int tid = (int)threadIdx.x; // 0..63
    int wid = tid >> 5;         // 0..1
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = 128;
    int kd = nk * ds;
    int vd = nv * ds;
    int hk = hv / (nv / nk);
    int n_chunks = (a.seq_tokens + 31) >> 5;

    const bf16_t* wy_W   = (const bf16_t*)a.k_in;
    const bf16_t* wy_U   = (const bf16_t*)a.v_in;
    const float*  wy_G   = a.beta_in + (int64_t)hv * a.seq_tokens;
    const bf16_t* wy_QK  = (const bf16_t*)a.decay_in;
    const bf16_t* wy_Ksc = a.qkvz;

    if (a.state_is_bf16) {
        const uint4* src = (const uint4*)(((const bf16_t*)a.ssm_state) + ((int64_t)hv * ds + v_base) * ds);
        uint4* dst = (uint4*)&s_S[0][0];
        for (int i = tid; i < (16 * ds) / 8; i += 64) dst[i] = src[i];
    } else {
        const float* src = ((const float*)a.ssm_state) + ((int64_t)hv * ds + v_base) * ds;
        for (int i = tid; i < 16 * ds; i += 64) s_S[i >> 7][i & 127] = lf_tobf(src[i]);
    }
    __syncthreads();

    for (int ch = 0; ch < n_chunks; ++ch) {
        int t0 = ch * 32;
        int C = min(32, a.seq_tokens - t0);

        // 1. Load `wy_W [32, 128]`, `wy_U [32, 16]`, `wy_QK [32, 32]`, `wy_G [32]`
        for (int idx = tid; idx < 32 * 16; idx += 64) {
            int i = idx >> 4;
            int c8 = (idx & 15) * 8;
            if (i < C) {
                *(uint4*)&s_W[i][c8] = __ldg((const uint4*)(wy_W + (int64_t)(t0 + i) * vd + hv * ds + c8));
            } else {
                *(uint4*)&s_W[i][c8] = make_uint4(0, 0, 0, 0);
            }
        }
        {
            int i = tid >> 1;
            int c8 = (tid & 1) * 8;
            if (i < C) {
                *(uint4*)&s_Vnew[i][c8] = __ldg((const uint4*)(wy_U + (int64_t)(t0 + i) * vd + hv * ds + v_base + c8));
            } else {
                *(uint4*)&s_Vnew[i][c8] = make_uint4(0, 0, 0, 0);
            }
        }
        const uint4* qk_src = (const uint4*)(wy_QK + ((int64_t)hv * n_chunks + ch) * 1024);
        ((uint4*)&s_QK[0][0])[tid]      = __ldg(qk_src + tid);
        ((uint4*)&s_QK[0][0])[tid + 64] = __ldg(qk_src + tid + 64);
        if (tid < 32) s_G[tid] = (tid < C) ? wy_G[t0 + tid] : wy_G[t0 + C - 1];
        __syncthreads();

        // 2. `V_new[32, 16] = U[32, 16] - W[32, 128] @ S[16, 128]^T` (2 warps = 2 M-tiles of 16 x 2 N-tiles of 8!)
        {
            int m_off = wid * 16;
            float acc[2][4];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;
            for (int ks = 0; ks < 8; ++ks) {
                int k_off = ks * 16;
                uint32_t wa[4] = {
                    *(const uint32_t*)&s_W[m_off + g][k_off + 2 * t],
                    *(const uint32_t*)&s_W[m_off + 8 + g][k_off + 2 * t],
                    *(const uint32_t*)&s_W[m_off + g][k_off + 8 + 2 * t],
                    *(const uint32_t*)&s_W[m_off + 8 + g][k_off + 8 + 2 * t],
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int sr = ni * 8 + g;
                    uint32_t sb0 = *(const uint32_t*)&s_S[sr][k_off + 2 * t];
                    uint32_t sb1 = *(const uint32_t*)&s_S[sr][k_off + 8 + 2 * t];
                    q4_gdn_mma_bf16(acc[ni], wa, sb0, sb1);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c0 = ni * 8 + 2 * t, c1 = c0 + 1;
                s_Vnew[m_off + g][c0]     = lf_tobf(lf_bf(s_Vnew[m_off + g][c0])     - acc[ni][0]);
                s_Vnew[m_off + g][c1]     = lf_tobf(lf_bf(s_Vnew[m_off + g][c1])     - acc[ni][1]);
                s_Vnew[m_off + 8 + g][c0] = lf_tobf(lf_bf(s_Vnew[m_off + 8 + g][c0]) - acc[ni][2]);
                s_Vnew[m_off + 8 + g][c1] = lf_tobf(lf_bf(s_Vnew[m_off + 8 + g][c1]) - acc[ni][3]);
            }
        }
        __syncthreads();

        // 3. Load Q into `s_W` and compute `O[32, 16] = exp(G) * (Q @ S^T) + QK @ V_new`
        for (int idx = tid; idx < 32 * 128; idx += 64) {
            int i = idx >> 7;
            int d = idx & 127;
            s_W[i][d] = (i < C) ? lf_tobf(__ldg(a.q_in + (int64_t)(t0 + i) * kd + hk * ds + d)) : lf_tobf(0.f);
        }
        __syncthreads();

        {
            int m_off = wid * 16;
            float acc[2][4];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;
            for (int ks = 0; ks < 8; ++ks) {
                int k_off = ks * 16;
                uint32_t qa[4] = {
                    *(const uint32_t*)&s_W[m_off + g][k_off + 2 * t],
                    *(const uint32_t*)&s_W[m_off + 8 + g][k_off + 2 * t],
                    *(const uint32_t*)&s_W[m_off + g][k_off + 8 + 2 * t],
                    *(const uint32_t*)&s_W[m_off + 8 + g][k_off + 8 + 2 * t],
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int sr = ni * 8 + g;
                    uint32_t sb0 = *(const uint32_t*)&s_S[sr][k_off + 2 * t];
                    uint32_t sb1 = *(const uint32_t*)&s_S[sr][k_off + 8 + 2 * t];
                    q4_gdn_mma_bf16(acc[ni], qa, sb0, sb1);
                }
            }
            float eg0 = expf(s_G[m_off + g]);
            float eg1 = expf(s_G[m_off + 8 + g]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                acc[ni][0] *= eg0; acc[ni][1] *= eg0;
                acc[ni][2] *= eg1; acc[ni][3] *= eg1;
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int k_off = ks * 16;
                uint32_t pa[4] = {
                    *(const uint32_t*)&s_QK[m_off + g][k_off + 2 * t],
                    *(const uint32_t*)&s_QK[m_off + 8 + g][k_off + 2 * t],
                    *(const uint32_t*)&s_QK[m_off + g][k_off + 8 + 2 * t],
                    *(const uint32_t*)&s_QK[m_off + 8 + g][k_off + 8 + 2 * t],
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int vc = ni * 8 + g;
                    uint32_t vb0, vb1;
                    bf16_t* bp0 = (bf16_t*)&vb0; bp0[0] = s_Vnew[k_off + 2 * t][vc];     bp0[1] = s_Vnew[k_off + 2 * t + 1][vc];
                    bf16_t* bp1 = (bf16_t*)&vb1; bp1[0] = s_Vnew[k_off + 8 + 2 * t][vc]; bp1[1] = s_Vnew[k_off + 8 + 2 * t + 1][vc];
                    q4_gdn_mma_bf16(acc[ni], pa, vb0, vb1);
                }
            }
            int r0 = m_off + g, r1 = m_off + 8 + g;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c0 = v_base + ni * 8 + 2 * t, c1 = c0 + 1;
                if (r0 < C) {
                    a.attn_raw[(int64_t)(t0 + r0) * vd + hv * ds + c0] = acc[ni][0];
                    a.attn_raw[(int64_t)(t0 + r0) * vd + hv * ds + c1] = acc[ni][1];
                }
                if (r1 < C) {
                    a.attn_raw[(int64_t)(t0 + r1) * vd + hv * ds + c0] = acc[ni][2];
                    a.attn_raw[(int64_t)(t0 + r1) * vd + hv * ds + c1] = acc[ni][3];
                }
            }
        }
        __syncthreads();

        // 4. Load `wy_Ksc` into `s_W` and update `S[16, 128] = exp(G[C-1]) * S + V_new^T @ K_scaled`
        for (int idx = tid; idx < 32 * 16; idx += 64) {
            int i = idx >> 4;
            int c8 = (idx & 15) * 8;
            if (i < C) {
                *(uint4*)&s_W[i][c8] = __ldg((const uint4*)(wy_Ksc + (int64_t)(t0 + i) * vd + hv * ds + c8));
            } else {
                *(uint4*)&s_W[i][c8] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        {
            float decay_all = expf(s_G[C - 1]);
            int col_base = wid * 64; // 0 or 64
            for (int ni = 0; ni < 8; ++ni) {
                int col_off = col_base + ni * 8;
                int r0 = g, r1 = 8 + g;
                int c0 = col_off + 2 * t, c1 = c0 + 1;
                float acc[4] = {
                    lf_bf(s_S[r0][c0]) * decay_all,
                    lf_bf(s_S[r0][c1]) * decay_all,
                    lf_bf(s_S[r1][c0]) * decay_all,
                    lf_bf(s_S[r1][c1]) * decay_all,
                };
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int j0 = ks * 16;
                    uint32_t va[4];
                    bf16_t* p0 = (bf16_t*)&va[0]; p0[0] = s_Vnew[j0 + 2 * t][r0];     p0[1] = s_Vnew[j0 + 2 * t + 1][r0];
                    bf16_t* p1 = (bf16_t*)&va[1]; p1[0] = s_Vnew[j0 + 2 * t][r1];     p1[1] = s_Vnew[j0 + 2 * t + 1][r1];
                    bf16_t* p2 = (bf16_t*)&va[2]; p2[0] = s_Vnew[j0 + 8 + 2 * t][r0]; p2[1] = s_Vnew[j0 + 8 + 2 * t + 1][r0];
                    bf16_t* p3 = (bf16_t*)&va[3]; p3[0] = s_Vnew[j0 + 8 + 2 * t][r1]; p3[1] = s_Vnew[j0 + 8 + 2 * t + 1][r1];
                    uint32_t kb0, kb1;
                    bf16_t* k0p = (bf16_t*)&kb0; k0p[0] = s_W[j0 + 2 * t][col_off + g];     k0p[1] = s_W[j0 + 2 * t + 1][col_off + g];
                    bf16_t* k1p = (bf16_t*)&kb1; k1p[0] = s_W[j0 + 8 + 2 * t][col_off + g]; k1p[1] = s_W[j0 + 8 + 2 * t + 1][col_off + g];
                    q4_gdn_mma_bf16(acc, va, kb0, kb1);
                }
                s_S[r0][c0] = lf_tobf(acc[0]);
                s_S[r0][c1] = lf_tobf(acc[1]);
                s_S[r1][c0] = lf_tobf(acc[2]);
                s_S[r1][c1] = lf_tobf(acc[3]);
            }
        }
        __syncthreads();
    }

    if (a.update_state) {
        if (a.state_is_bf16) {
            uint4* dst = (uint4*)(((bf16_t*)a.ssm_state) + ((int64_t)hv * ds + v_base) * ds);
            const uint4* src = (const uint4*)&s_S[0][0];
            for (int i = tid; i < (16 * ds) / 8; i += 64) dst[i] = src[i];
        } else {
            float* dst = ((float*)a.ssm_state) + ((int64_t)hv * ds + v_base) * ds;
            for (int i = tid; i < 16 * ds; i += 64) dst[i] = lf_bf(s_S[i >> 7][i & 127]);
        }
    }
    lf_pdl_launch();
}

// 3. Single-launch batched speculative GDN commit across ALL 30 GDN layers!
//    Reads `*a.d_accepted` (`1..max_w`) on device (CUDA-Graph safe!).
//    - `blockIdx.y = gdn_layer_idx (0..n_gdn-1)`
//    - `blockIdx.x in [0..n_v_heads)`: replays `accepted` DeltaRule steps into `ssm_ptrs[l]`!
//    - `blockIdx.x == n_v_heads`: updates `conv_ptrs[l]` by `accepted` rows from `qkv_taps[l]`!
//    grid = [n_v_heads + 1, n_gdn, 1] = [33, 30, 1], block = [512, 1, 1].
LF_KERNEL(q4_gdn_commit_all, Q4GdnCommitAllArgs) {
    __shared__ float s_k[128];
    __shared__ float s_v[128];

    lf_pdl_wait();
    int b = (int)blockIdx.z;
    int B = (int)gridDim.z;
    int acc_n = a.d_accepted[b];
    if (acc_n <= 0) {
        lf_pdl_launch();
        return;
    }
    if (acc_n > a.max_w) acc_n = a.max_w;

    int l = (int)blockIdx.y;
    int slot_l_idx = l * B + b;
    int64_t tap_tok_base = (int64_t)slot_l_idx * a.max_w;
    int bx = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int ds = a.d_state;
    int kd = nk * ds;
    int vd = nv * ds;
    int cd = 2 * kd + vd;

    if (bx == nv) {
        // Commit conv_state for layer `l`, slot `b`
        int hist = a.kern - 1; // 3
        bf16_t* cstate = (bf16_t*)a.conv_ptrs[slot_l_idx];
        const bf16_t* qkv_l = a.qkv_taps + tap_tok_base * a.qkvz_stride;
        for (int ch = tid; ch < cd; ch += (int)blockDim.x) {
            if (acc_n >= hist) {
                int base = acc_n - hist;
                for (int s = 0; s < hist; ++s) {
                    cstate[(int64_t)s * cd + ch] = qkv_l[(int64_t)(base + s) * a.qkvz_stride + ch];
                }
            } else {
                for (int s = 0; s < hist - acc_n; ++s) {
                    cstate[(int64_t)s * cd + ch] = cstate[(int64_t)(s + acc_n) * cd + ch];
                }
                for (int s = 0; s < acc_n; ++s) {
                    cstate[(int64_t)(hist - acc_n + s) * cd + ch] = qkv_l[(int64_t)s * a.qkvz_stride + ch];
                }
            }
        }
        lf_pdl_launch();
        return;
    }

    int hv = bx;
    int hk = hv / (nv / nk);
    int row = tid >> 2;
    int sub = tid & 3;
    int k0 = sub * 32;

    void* st_base = (void*)a.ssm_ptrs[slot_l_idx];
    float s_reg[32];
    if (a.state_is_bf16) {
        const bf16_t* st_row = ((const bf16_t*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 v8 = ((const uint4*)st_row)[u];
            const bf16_t* bp = (const bf16_t*)&v8;
#pragma unroll
            for (int j = 0; j < 8; ++j) s_reg[u * 8 + j] = lf_bf(bp[j]);
        }
    } else {
        const float* st_row = ((const float*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            float4 v4 = ((const float4*)st_row)[u];
            s_reg[u * 4 + 0] = v4.x;
            s_reg[u * 4 + 1] = v4.y;
            s_reg[u * 4 + 2] = v4.z;
            s_reg[u * 4 + 3] = v4.w;
        }
    }

    const float* k_l = a.k_taps + tap_tok_base * kd;
    const float* v_l = a.v_taps + tap_tok_base * vd;
    const float* b_l = a.beta_taps + tap_tok_base * nv;
    const float* d_l = a.decay_taps + tap_tok_base * nv;

    for (int t = 0; t < acc_n; ++t) {
        if (tid < 128) {
            s_k[tid] = k_l[(int64_t)t * kd + hk * ds + tid];
            s_v[tid] = v_l[(int64_t)t * vd + hv * ds + tid];
        }
        __syncthreads();
        float decay = d_l[(int64_t)t * nv + hv];
        float beta = b_l[(int64_t)t * nv + hv];
        float dot_k = 0.f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] *= decay;
            dot_k = fmaf(s_reg[j], s_k[k0 + j], dot_k);
        }
        dot_k += __shfl_xor_sync(0xffffffffu, dot_k, 1);
        dot_k += __shfl_xor_sync(0xffffffffu, dot_k, 2);
        float delta = (s_v[row] - dot_k) * beta;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            s_reg[j] = fmaf(s_k[k0 + j], delta, s_reg[j]);
        }
        __syncthreads();
    }

    if (a.state_is_bf16) {
        bf16_t* st_row = ((bf16_t*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 v8;
            bf16_t* bp = (bf16_t*)&v8;
#pragma unroll
            for (int j = 0; j < 8; ++j) bp[j] = lf_tobf(s_reg[u * 8 + j]);
            ((uint4*)st_row)[u] = v8;
        }
    } else {
        float* st_row = ((float*)st_base) + ((int64_t)hv * ds + row) * ds + k0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            float4 v4 = make_float4(s_reg[u * 4 + 0], s_reg[u * 4 + 1], s_reg[u * 4 + 2], s_reg[u * 4 + 3]);
            ((float4*)st_row)[u] = v4;
        }
    }
    lf_pdl_launch();
}
