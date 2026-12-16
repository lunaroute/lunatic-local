// DFlash2 block drafter shared by RadixArk Qwen4 and Inco Inkling-2-Mini.
//   - `q4_df2_init_block8`: builds `[embed(anchor), embed(MASK) x 7]` (BF16 `[8, 2048]`) on GPU!
//   - `q4_df2_conv_prep`: 2-tap grouped dynamic causal conv (side 0) over the 8-token block!
//   - `q4_df2_conv_finish_add`: 2-tap grouped dynamic causal conv (side 1) + residual add + optional RMSNorm!
//   - `q4_df2_kv_commit`: writes accepted context K/V into the 2048-slot ring buffer with QK-norm + RoPE!
//   - `q4_df2_attn_prep_ring`: Q/K norm + RoPE + causal sliding-window ring attention over `[ctx_ring | noise_8]`!
//   - `q4_df2_swiglu`: SiLU(gate) * up for the 6144-wide draft MLP!
//   - `q4_df2_topk16`: fast 1-CTA-per-step top-16 extraction over the 49K shortlist (or full 248K vocab)!
//   - `q4_df2_selector_walk`: single-CTA sequential 7-step low-rank bilinear candidate path walk
//     `S[p->c] = unary[c] + <pred_book[p] * h_proj, succ_book[c]>`!
//   - `q4_df2_accept_advance`: compares verified target argmax against `[draft_1..7]`, updates `d_accepted`,
//     `d_anchor`, `d_pos`, and writes pinned host round summary!
#include "qwen4_common.cuh"

// 1. Build `[embed(anchor), mask_embed x 7]` in `[8, H]` (BF16).
//    grid = [8, 1, 1], block = [256, 1, 1].
LF_KERNEL(q4_df2_init_block8, Q4Df2SelectArgs) {
    lf_pdl_wait();
    int row = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int h = a.hidden;
    if (row >= 8) {
        lf_pdl_launch();
        return;
    }
    const bf16_t* src = (row == 0)
        ? (a.embed_w + (int64_t)a.d_anchor[b] * h)
        : a.mask_embed;
    uint4* dst = (uint4*)(a.block_out + (int64_t)(b * 8 + row) * h);
    const uint4* src4 = (const uint4*)src;
    int n8 = h >> 3;
    for (int i = tid; i < n8; i += (int)blockDim.x) {
        dst[i] = __ldg(src4 + i);
    }
    lf_pdl_launch();
}

// 2. Grouped Dynamic Causal Conv (Prepare: side = 0, Finish + Residual + Optional RMSNorm: side = 1):
//    `out[b, t, c] = sum_{tap=0..kern-1, t-tap>=0} (base_k[side, tap, c] + dyn_k[b, t, side, tap, c / group_size]) * x[b, t - tap, c]`.
//    grid = [M, B, 1], block = [256, 1, 1] (for H = 2048, 8 elems/thread!).
LF_KERNEL(q4_df2_conv_op, Q4Df2ConvArgs) {
    lf_pdl_wait();
    int t = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (t >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tok = b * a.m + t;
    int tid = (int)threadIdx.x;
    int h = a.hidden;
    int kern = a.kern;       // 2
    int gsz = a.group_size;  // 16
    int ng = h / gsz;        // 128
    int dyn_stride = 2 * kern * ng; // 512
    const bf16_t* base_side = a.base_k + (int64_t)a.side * kern * h;
    const bf16_t* dyn_t = a.dyn_k + (int64_t)tok * dyn_stride + (int64_t)a.side * kern * ng;

    __shared__ float s_red[8];
    float ss = 0.f;

    if (h == 2048 && blockDim.x == 256) {
        float out_v[8];
        int c0 = tid * 8;
        int grp = c0 / gsz; // all 8 elements share the same group (since gsz == 16)!
        for (int j = 0; j < 8; ++j) out_v[j] = 0.f;

        for (int tap = 0; tap < kern; ++tap) {
            if (t >= tap) {
                float d_val = lf_bf(dyn_t[tap * ng + grp]);
                uint4 xu = ((const uint4*)(a.x_in + (int64_t)(tok - tap) * h))[tid];
                uint4 bu = __ldg(((const uint4*)(base_side + (int64_t)tap * h)) + tid);
                const bf16_t* xb = (const bf16_t*)&xu;
                const bf16_t* bb = (const bf16_t*)&bu;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    out_v[j] = fmaf(lf_bf(bb[j]) + d_val, lf_bf(xb[j]), out_v[j]);
                }
            }
        }
        if (a.side == 1 && a.residual != nullptr) {
            uint4 ru = ((const uint4*)(a.residual + (int64_t)tok * h))[tid];
            const bf16_t* rb = (const bf16_t*)&ru;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_v[j] += lf_bf(rb[j]);
                ss = fmaf(out_v[j], out_v[j], ss);
            }
            uint4 r_out;
            bf16_t* rob = (bf16_t*)&r_out;
#pragma unroll
            for (int j = 0; j < 8; ++j) rob[j] = lf_tobf(out_v[j]);
            ((uint4*)(a.out_res + (int64_t)tok * h))[tid] = r_out;
            if (a.norm_w != nullptr) {
                float tot = lf_block_sum<8>(ss, s_red);
                float rrms = rsqrtf(tot / 2048.f + a.eps);
                uint4 nu = __ldg(((const uint4*)a.norm_w) + tid);
                const bf16_t* nb = (const bf16_t*)&nu;
                uint4 n_out;
                bf16_t* nob = (bf16_t*)&n_out;
#pragma unroll
                for (int j = 0; j < 8; ++j) nob[j] = lf_tobf(out_v[j] * rrms * lf_bf(nb[j]));
                ((uint4*)(a.out_conv + (int64_t)tok * h))[tid] = n_out;
            }
        } else {
            uint4 c_out;
            bf16_t* cob = (bf16_t*)&c_out;
#pragma unroll
            for (int j = 0; j < 8; ++j) cob[j] = lf_tobf(out_v[j]);
            ((uint4*)(a.out_conv + (int64_t)tok * h))[tid] = c_out;
        }
        lf_pdl_launch();
        return;
    }

    for (int c = tid; c < h; c += (int)blockDim.x) {
        int grp = c / gsz;
        float acc = 0.f;
        for (int tap = 0; tap < kern; ++tap) {
            if (t >= tap) {
                float k = lf_bf(base_side[tap * h + c]) + lf_bf(dyn_t[tap * ng + grp]);
                acc = fmaf(k, lf_bf(a.x_in[(int64_t)(tok - tap) * h + c]), acc);
            }
        }
        if (a.side == 1 && a.residual != nullptr) {
            acc += lf_bf(a.residual[(int64_t)tok * h + c]);
            a.out_res[(int64_t)tok * h + c] = lf_tobf(acc);
            ss = fmaf(acc, acc, ss);
        } else {
            a.out_conv[(int64_t)tok * h + c] = lf_tobf(acc);
        }
    }
    if (a.side == 1 && a.residual != nullptr && a.norm_w != nullptr) {
        float tot = lf_block_sum<8>(ss, s_red);
        float rrms = rsqrtf(tot / (float)h + a.eps);
        for (int c = tid; c < h; c += (int)blockDim.x) {
            float v = lf_bf(a.out_res[(int64_t)tok * h + c]);
            a.out_conv[(int64_t)tok * h + c] = lf_tobf(v * rrms * lf_bf(a.norm_w[c]));
        }
    }
    lf_pdl_launch();
}

// 3. Commit accepted context K/V into the DFlash2 2048-slot ring buffer:
//    `kv_raw [count, 2 * nkv * hd]` holds `[K (256) | V (256)]` for `t = 0..n-1`.
//    Applies K-RMSNorm + full NEOX RoPE (`rotary_dim = 128`, `theta = 1e7`) at `pos = base_pos + t`,
//    and writes into `k_ring[pos % win]` and `v_ring[pos % win]`.
//    grid = [nkv, max_count, 1], block = [128, 1, 1].
LF_KERNEL(q4_df2_kv_commit, Q4Df2AttnArgs) {
    lf_pdl_wait();
    int kh = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    int cnt = a.d_count ? a.d_count[b] : a.count;
    // Only the last window survives a prefill chunk. Earlier positions would
    // race the surviving keys at identical ring addresses.
    if (kh >= a.nkv || t >= cnt || t < cnt - a.win) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int hd = a.hd; // 128
    int half = hd >> 1;
    if (tid >= hd) {
        lf_pdl_launch();
        return;
    }
    // A variable-length commit follows accept_advance (position is the end).
    // Fixed-size device commits see the position before the advance.
    int base_pos = a.d_pos ? a.d_pos[b] - (a.d_count ? cnt : 0) : a.pos_offset;
    int pos = base_pos + t;
    if (pos < 0) {
        lf_pdl_launch();
        return;
    }
    int slot = pos % a.win;
    int slot_id = a.d_slot_ids ? a.d_slot_ids[b] : 0;
    int64_t ring_off = (int64_t)slot_id * a.win * a.nkv * hd;
    int tok = b * a.count + t;
    int kv_dim = a.nkv * hd;
    const bf16_t* k_src = a.kv_raw + (int64_t)tok * (2 * kv_dim) + kh * hd;
    const bf16_t* v_src = k_src + kv_dim;

    __shared__ float s_k[128];
    __shared__ float s_red[4];
    float kv = lf_bf(k_src[tid]);
    float ss = lf_block_sum<4>(kv * kv, s_red);
    float rrms = rsqrtf(ss / (float)hd + a.eps);
    s_k[tid] = kv * rrms * lf_bf(a.k_norm[tid]);
    __syncthreads();

    bf16_t* k_dst = a.k_ring + ring_off + ((int64_t)slot * a.nkv + kh) * hd;
    bf16_t* v_dst = a.v_ring + ring_off + ((int64_t)slot * a.nkv + kh) * hd;
    if (tid < half) {
        float ang = (float)pos * q4_rope_theta(tid, hd, a.rope_theta);
        float c, s;
        __sincosf(ang, &s, &c);
        k_dst[tid] = lf_tobf(fmaf(s_k[tid], c, -s_k[tid + half] * s));
        k_dst[tid + half] = lf_tobf(fmaf(s_k[tid], s, s_k[tid + half] * c));
    }
    v_dst[tid] = v_src[tid];
    lf_pdl_launch();
}

// 4. DFlash2 Noise Q/K Norm + RoPE (prepares `q_raw [B*8, 16*128]` in-place,
//    and `kv_raw [B*8, 2*256]` into `k_noise [B*8, 256]`, `v_noise [B*8, 256]` at `pos = d_pos[b] + t`).
//    grid = [nh + nkv, 8, B], block = [128, 1, 1].
LF_KERNEL(q4_df2_attn_prep, Q4Df2AttnArgs) {
    lf_pdl_wait();
    int blk = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    int tid = (int)threadIdx.x;
    int hd = a.hd; // 128
    int half = hd >> 1;
    if (t >= a.count || tid >= hd) {
        lf_pdl_launch();
        return;
    }
    int tok = b * a.count + t;
    int base_pos = a.d_pos ? a.d_pos[b] : a.pos_offset;
    int pos = base_pos + t;

    __shared__ float s_buf[128];
    __shared__ float s_red[4];

    if (blk < a.nh) {
        int h = blk;
        bf16_t* q_p = (bf16_t*)a.q_raw + ((int64_t)tok * a.nh + h) * hd;
        float v = lf_bf(q_p[tid]);
        float ss = lf_block_sum<4>(v * v, s_red);
        float rrms = rsqrtf(ss / (float)hd + a.eps);
        s_buf[tid] = v * rrms * lf_bf(a.q_norm[tid]);
        __syncthreads();
        if (tid < half) {
            float ang = (float)pos * q4_rope_theta(tid, hd, a.rope_theta);
            float c, s;
            __sincosf(ang, &s, &c);
            q_p[tid] = lf_tobf(fmaf(s_buf[tid], c, -s_buf[tid + half] * s));
            q_p[tid + half] = lf_tobf(fmaf(s_buf[tid], s, s_buf[tid + half] * c));
        }
    } else {
        int kh = blk - a.nh;
        int kv_dim = a.nkv * hd;
        const bf16_t* k_src = a.kv_raw + (int64_t)tok * (2 * kv_dim) + kh * hd;
        const bf16_t* v_src = k_src + kv_dim;
        float v = lf_bf(k_src[tid]);
        float ss = lf_block_sum<4>(v * v, s_red);
        float rrms = rsqrtf(ss / (float)hd + a.eps);
        s_buf[tid] = v * rrms * lf_bf(a.k_norm[tid]);
        __syncthreads();
        bf16_t* k_dst = a.k_noise + ((int64_t)tok * a.nkv + kh) * hd;
        bf16_t* v_dst = a.v_noise + ((int64_t)tok * a.nkv + kh) * hd;
        if (tid < half) {
            float ang = (float)pos * q4_rope_theta(tid, hd, a.rope_theta);
            float c, s;
            __sincosf(ang, &s, &c);
            k_dst[tid] = lf_tobf(fmaf(s_buf[tid], c, -s_buf[tid + half] * s));
            k_dst[tid + half] = lf_tobf(fmaf(s_buf[tid], s, s_buf[tid + half] * c));
        }
        v_dst[tid] = v_src[tid];
    }
    lf_pdl_launch();
}

// 5. DFlash2 Causal Sliding-Window Ring Attention over `[k_ring[slot, win_start..ctx_len), k_noise[b, 0..t]]`:
//    One CTA per `(kv_head, q_pos in 0..7, batch_b)`: `blockDim.x = 256` (8 warps = 8 Q heads per KV head!).
//    Each lane holds 4 dims (`32 * 4 = 128`).
//    grid = [nkv, 8, B], block = [256, 1, 1].
LF_KERNEL(q4_df2_attn_ring, Q4Df2AttnArgs) {
    lf_pdl_wait();
    int kh = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (kh >= a.nkv || t >= a.count) {
        lf_pdl_launch();
        return;
    }
    int tok_base = b * a.count;
    int tok = tok_base + t;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;  // 0..31 -> 4 dims/lane = 128
    int gqa = a.nh / a.nkv;
    int qh = kh * gqa + wid;
    int hd = a.hd; // 128
    int ctx_len = a.d_pos ? a.d_pos[b] : a.pos_offset;
    int slot_id = a.d_slot_ids ? a.d_slot_ids[b] : 0;
    int64_t ring_off = (int64_t)slot_id * a.win * a.nkv * hd;
    const bf16_t* k_ring_b = a.k_ring + ring_off;
    const bf16_t* v_ring_b = a.v_ring + ring_off;
    int q_pos = ctx_len + t;
    int win_lo = max(0, q_pos - a.win + 1);

    const float scale = rsqrtf((float)hd);
    const bf16_t* qp = a.q_raw + ((int64_t)tok * a.nh + qh) * hd + lane * 4;
    float qr[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qr[j] = lf_bf(qp[j]) * scale;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float rmax = -FLT_MAX;
    float rsum = 0.f;

    // 1. Context ring `[win_lo .. ctx_len)`
    for (int p = win_lo; p < ctx_len; ++p) {
        int sl = p % a.win;
        const bf16_t* kp = k_ring_b + ((int64_t)sl * a.nkv + kh) * hd + lane * 4;
        const bf16_t* vp = v_ring_b + ((int64_t)sl * a.nkv + kh) * hd + lane * 4;
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qr[j], lf_bf(kp[j]), dot);
        dot = lf_warp_sum(dot);
        float nm = fmaxf(rmax, dot);
        float al = (rmax > -1e30f) ? expf(rmax - nm) : 0.f;
        float w = expf(dot - nm);
        rsum = fmaf(rsum, al, w);
        rmax = nm;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], al, w * lf_bf(vp[j]));
    }

    // 2. Causal noise tokens `[0 .. t]`
    int noise_len = a.causal ? t + 1 : a.count;
    for (int jn = 0; jn < noise_len; ++jn) {
        const bf16_t* kp = a.k_noise + ((int64_t)(tok_base + jn) * a.nkv + kh) * hd + lane * 4;
        const bf16_t* vp = a.v_noise + ((int64_t)(tok_base + jn) * a.nkv + kh) * hd + lane * 4;
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qr[j], lf_bf(kp[j]), dot);
        dot = lf_warp_sum(dot);
        float nm = fmaxf(rmax, dot);
        float al = (rmax > -1e30f) ? expf(rmax - nm) : 0.f;
        float w = expf(dot - nm);
        rsum = fmaf(rsum, al, w);
        rmax = nm;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], al, w * lf_bf(vp[j]));
    }

    float inv = (rsum > 0.f) ? (1.f / rsum) : 0.f;
    bf16_t* dst = a.out_bf16 + ((int64_t)tok * a.nh + qh) * hd + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = lf_tobf(acc[j] * inv);
    lf_pdl_launch();
}

// GB10. One CTA handles two heads sharing the same K/V. Each 16-lane
// group follows every 16th key. Merge the softmax partials in FP32.
template <int NH, int NKV, bool CAUSAL>
LF_DEV void q4_df2_attn_ring_pair(const Q4Df2AttnArgs& a) {
    constexpr int G = 16, Q = 2;
    __shared__ float ma[Q][G], mass[Q][G], numer[Q][G][128], weight[Q][G];
    lf_pdl_wait();
    const int tid = threadIdx.x, i = tid / 16, lane = tid % 16;
    const int h = blockIdx.x * Q, t = blockIdx.y, b = blockIdx.z;
    const int kh = h / (NH / NKV);
    const int ctx = a.d_pos ? a.d_pos[b] : a.pos_offset;
    const int slot = a.d_slot_ids ? a.d_slot_ids[b] : 0;
    const int first = max(0, ctx + t - 2047);
    // Inco sees all noise rows. The lower bound on the context still
    // advances with the query, just as in the serial implementation.
    const int end = ctx + (CAUSAL ? t + 1 : a.count);
    const int base = ((b * a.count + t) * NH + h) * 128;
    float q[Q][8], acc[Q][8] = {}, m[Q], z[Q] = {};
#pragma unroll
    for (int r = 0; r < Q; ++r) {
        m[r] = -FLT_MAX;
        const uint4 raw = *(const uint4*)(a.q_raw + base + r * 128 + lane * 8);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            q[r][j] = lf_bf(((const bf16_t*)&raw)[j]) * rsqrtf(128.f);
    }
#pragma unroll 4
    for (int p = first + i; p < end; p += G) {
        const bool noise = p >= ctx;
        const int row = noise ? b * a.count + p - ctx : slot * 2048 + (p & 2047);
        const int offset = (row * NKV + kh) * 128 + lane * 8;
        const uint4 k = *(const uint4*)((noise ? a.k_noise : a.k_ring) + offset);
        const uint4 v = *(const uint4*)((noise ? a.v_noise : a.v_ring) + offset);
#pragma unroll
        for (int r = 0; r < Q; ++r) {
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(q[r][j], lf_bf(((const bf16_t*)&k)[j]), dot);
#pragma unroll
            for (int delta = 8; delta; delta >>= 1)
                dot += __shfl_xor_sync(0xffffu << (tid & 16), dot, delta, 16);
            const float next = fmaxf(m[r], dot);
            const float alpha = expf(m[r] - next), prob = expf(dot - next);
            z[r] = fmaf(z[r], alpha, prob);
            m[r] = next;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[r][j] = fmaf(acc[r][j], alpha, prob * lf_bf(((const bf16_t*)&v)[j]));
        }
    }
#pragma unroll
    for (int r = 0; r < Q; ++r) {
        if (lane == 0) { ma[r][i] = m[r]; mass[r][i] = z[r]; }
#pragma unroll
        for (int j = 0; j < 8; ++j) numer[r][i][lane * 8 + j] = acc[r][j];
    }
    __syncthreads();
    // Reweight each numerator relative to the largest group maximum.
    // Empty groups have zero mass and contribute nothing.
    if (tid < Q * 32) {
        const int r = tid / 32, j = tid & 31;
        const float mx = lf_warp_max(j < G ? ma[r][j] : -FLT_MAX);
        const float v = j < G ? expf(ma[r][j] - mx) : 0.f;
        const float den = lf_warp_sum(j < G ? mass[r][j] * v : 0.f);
        if (j < G) weight[r][j] = v / den;
    }
    __syncthreads();
    const int r = tid / 128, d = tid % 128;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < G; ++j) sum = fmaf(numer[r][j][d], weight[r][j], sum);
    a.out_bf16[base + tid] = lf_tobf(sum);
    lf_pdl_launch();
}

LF_KERNEL(q4_df2_attn_ring_g8, Q4Df2AttnArgs) {
    q4_df2_attn_ring_pair<16, 2, true>(a);
}

LF_KERNEL(q4_df2_attn_ring_g4, Q4Df2AttnArgs) {
    q4_df2_attn_ring_pair<32, 8, false>(a);
}

// 6a. DFlash2 Top-16 Stage 1 (32 parallel CTAs per step -> 224 CTAs saturating all 170 SMs!):
//     Each CTA scans `sl_len / 32` floats and writes its local top-16 `(val, raw_col)` into
//     `part_vals = top_vals` (`[steps, 32 * 16]`) and `part_ids = top_ids` (`[steps, 32 * 16]`).
//     grid = [32, steps (7), 1], block = [256, 1, 1].
LF_KERNEL(q4_df2_topk16_stage1, Q4Df2SelectArgs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ int32_t s_picked[16];

    lf_pdl_wait();
    int chunk = (int)blockIdx.x;
    int step = (int)blockIdx.y;
    if (step >= a.steps) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.sl_ids ? a.sl_len : a.valid_vocab;
    int n_chunks = (int)gridDim.x;
    int c_len = (n + n_chunks - 1) / n_chunks;
    int c_beg = chunk * c_len;
    int c_end = min(n, c_beg + c_len);
    const float* row = a.logits_f32 + (int64_t)step * a.sl_len;
    int K = a.top_k; // 16
    int64_t out_base = ((int64_t)step * n_chunks + chunk) * K;

    for (int k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int best_i = -1;
        for (int i = c_beg + tid; i < c_end; i += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (i == s_picked[p]) { skip = true; break; }
            }
            if (!skip) {
                float v = row[i];
                if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -FLT_MAX;
            int gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] >= 0 && (gi < 0 || s_idx[w] < gi))) {
                    gv = s_val[w];
                    gi = s_idx[w];
                }
            }
            s_picked[k] = gi;
            a.top_vals[out_base + k] = gv;
            a.top_ids[out_base + k] = gi;
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// 6b. DFlash2 Top-16 Stage 2: merges `32 * 16 = 512` candidates per step -> final top-16 `(val, vocab_id)`!
//     Reads from `a.logits_f32` (reused as `part_vals` ptr? No: reads from `a.top_vals` + `a.top_ids`
//     at `[steps, 512]` and writes final top-16 to `a.top_vals[step*16..]` and `a.top_ids[step*16..]`!).
//     Wait: since we read `512` into smem first, in-place write to `a.top_vals[step*16..]` is 100% race-free
//     when `a.top_vals` has stride `512`? Even cleaner: write into `a.top_vals[step*K..]` after reading from
//     `part_vals` = `a.top_vals + steps * K` (offset in same buffer!).
//     grid = [steps (7), 1, 1], block = [256, 1, 1].
LF_KERNEL(q4_df2_topk16_stage2, Q4Df2SelectArgs) {
    __shared__ float s_cand_v[512];
    __shared__ int32_t s_cand_i[512];
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    lf_pdl_wait();
    int step = (int)blockIdx.x;
    if (step >= a.steps) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int K = a.top_k; // 16
    int n_cand = a.sl_len; // 32 * 16 = 512
    const float* pv = a.top_vals + (int64_t)a.steps * K + (int64_t)step * n_cand;
    const int32_t* pi = a.top_ids + (int64_t)a.steps * K + (int64_t)step * n_cand;

    for (int i = tid; i < n_cand; i += 256) {
        s_cand_v[i] = pv[i];
        s_cand_i[i] = pi[i];
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int best_pos = -1;
        for (int i = tid; i < n_cand; i += 256) {
            float v = s_cand_v[i];
            if (v > best_v || (v == best_v && (best_pos < 0 || s_cand_i[i] < s_cand_i[best_pos]))) {
                best_v = v;
                best_pos = i;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
            int op = __shfl_xor_sync(0xffffffffu, best_pos, mask);
            if (ov > best_v || (ov == best_v && op >= 0 && (best_pos < 0 || s_cand_i[op] < s_cand_i[best_pos]))) {
                best_v = ov;
                best_pos = op;
            }
        }
        if (lane == 0) {
            s_val[wid] = best_v;
            s_idx[wid] = best_pos;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -FLT_MAX;
            int gp = 0;
            for (int w = 0; w < 8; ++w) {
                int wp = s_idx[w];
                if (wp >= 0 && (s_val[w] > gv || (s_val[w] == gv && s_cand_i[wp] < s_cand_i[gp]))) {
                    gv = s_val[w];
                    gp = wp;
                }
            }
            int raw_col = s_cand_i[gp];
            s_cand_v[gp] = -FLT_MAX;
            a.top_vals[(int64_t)step * K + k] = gv * a.out_mult;
            a.top_ids[(int64_t)step * K + k] = (a.sl_ids && raw_col >= 0) ? a.sl_ids[raw_col] : max(raw_col, 0);
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// Legacy 1-CTA top-16 (kept for reference)
LF_KERNEL(q4_df2_topk16, Q4Df2SelectArgs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ int32_t s_picked[16];

    lf_pdl_wait();
    int step = (int)blockIdx.x;
    if (step >= a.steps) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* row = a.logits_f32 + (int64_t)step * a.sl_len;
    int n = a.sl_len;
    int K = a.top_k; // 16

    for (int k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int best_i = -1;
        for (int i = tid; i < n; i += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (i == s_picked[p]) { skip = true; break; }
            }
            if (!skip) {
                float v = row[i];
                if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -FLT_MAX;
            int gi = 0;
            for (int w = 0; w < 8; ++w) {
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                    gv = s_val[w];
                    gi = s_idx[w];
                }
            }
            s_picked[k] = gi;
            a.top_vals[(int64_t)step * K + k] = gv * a.out_mult;
            a.top_ids[(int64_t)step * K + k] = a.sl_ids ? a.sl_ids[gi] : gi;
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// 7. DFlash2 Low-Rank Bilinear Candidate Path Walk (1 CTA, 256 threads = exact `rank == 256`!):
//    For `step = 0..steps-1` (7 steps):
//      `q_r = pred_book[pred, r] * h_proj[step, r]`
//      For `k = 0..15`: `score[k] = top_vals[step, k] + sum_r q_r * succ_book[top_ids[step, k], r]`
//      `pred = top_ids[step, argmax_k score[k]]`
//      Writes `d_verify_toks[0] = anchor`, `d_verify_toks[1 + step] = pred`.
//    grid = [1, 1, 1], block = [256, 1, 1].
LF_KERNEL(q4_df2_selector_walk, Q4Df2SelectArgs) {
    __shared__ float s_pred_h[256];
    __shared__ float s_scores[16];
    __shared__ int32_t s_pred_tok;

    lf_pdl_wait();
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int rank = a.rank; // 256
    int K = a.top_k;   // 16
    int step_base = (gridDim.x > 1) ? (b * (a.steps + 1) + 1) : (b * a.steps);
    int out_base = b * (a.steps + 1);

    if (tid == 0) {
        int anc = a.d_anchor[b];
        s_pred_tok = anc;
        a.d_verify_toks[out_base] = anc;
    }
    __syncthreads();

    for (int step = 0; step < a.steps; ++step) {
        int s_idx = step_base + step;
        int pred = s_pred_tok;
        if (tid < rank) {
            float p_val = lf_bf(__ldg(a.pred_book + (int64_t)pred * rank + tid));
            float h_val = lf_bf(a.h_proj[(int64_t)s_idx * rank + tid]);
            s_pred_h[tid] = p_val * h_val;
        }
        __syncthreads();

        // 8 warps score 2 candidates each (`k = wid` and `k = wid + 8`)!
        for (int pass = 0; pass < 2; ++pass) {
            int k = wid + pass * 8;
            if (k < K) {
                int cand = a.top_ids[(int64_t)s_idx * K + k];
                const uint4* sb = (const uint4*)(a.succ_book + (int64_t)cand * rank);
                uint4 su = __ldg(sb + lane); // 32 lanes * 8 = 256!
                const bf16_t* sbp = (const bf16_t*)&su;
                float dot = 0.f;
                int r0 = lane * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(s_pred_h[r0 + j], lf_bf(sbp[j]), dot);
                }
                dot = lf_warp_sum(dot);
                if (lane == 0) {
                    float score = a.top_vals[(int64_t)s_idx * K + k] + dot;
                    if (a.post_softcap > 0.f) {
                        score = a.post_softcap * tanhf(score / a.post_softcap);
                    }
                    s_scores[k] = score;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best_s = -FLT_MAX;
            int best_k = 0;
            for (int k = 0; k < K; ++k) {
                if (s_scores[k] > best_s) {
                    best_s = s_scores[k];
                    best_k = k;
                }
            }
            if (a.confidences) {
                // Conditional probability among the sixteen scored candidates.
                // Width selection can calibrate this against actual acceptances.
                float mass = 0.f;
                for (int k = 0; k < K; ++k) mass += __expf(s_scores[k] - best_s);
                a.confidences[b * a.steps + step] = 1.f / mass;
            }
            int chosen = a.top_ids[(int64_t)s_idx * K + best_k];
            s_pred_tok = chosen;
            a.d_verify_toks[out_base + 1 + step] = chosen;
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// 8. Speculative Verify Acceptance + Position Advance + Pinned-Host Summary (`grid = [B, 1, 1]`, 1 thread/block!):
//    Compares `verify_argmax[b*W .. b*W+W-1]` (passed in `top_ids`) against `d_verify_toks[b*W+1 .. b*W+W-1]`.
LF_KERNEL(q4_df2_accept_advance, Q4Df2SelectArgs) {
    lf_pdl_wait();
    if (threadIdx.x == 0) {
        int b = (int)blockIdx.x;
        int W = a.steps; // verify width (e.g. 8)
        const int32_t* target_out = a.top_ids + (int64_t)b * W;
        const int32_t* vtoks = a.d_verify_toks + (int64_t)b * W;
        int n_acc = 0;
        for (int k = 0; k < W - 1; ++k) {
            if (target_out[k] == vtoks[1 + k]) {
                n_acc++;
            } else {
                break;
            }
        }
        int bonus = target_out[n_acc];
        int produced = n_acc + 1;
        int new_pos = a.d_pos[b] + produced;
        ((int32_t*)a.d_accepted)[b] = produced;
        ((int32_t*)a.d_anchor)[b] = bonus;
        a.d_pos[b] = new_pos;
        if (a.round_out_host) {
            if (gridDim.x == 1) {
                a.round_out_host[0] = produced;
                for (int k = 0; k < n_acc; ++k) {
                    a.round_out_host[1 + k] = vtoks[1 + k];
                }
                a.round_out_host[1 + n_acc] = bonus;
                a.round_out_host[63] = new_pos;
            } else {
                int32_t* rh = a.round_out_host + (int64_t)b * 64;
                rh[0] = produced;
                for (int k = 0; k < n_acc; ++k) {
                    rh[1 + k] = vtoks[1 + k];
                }
                rh[1 + n_acc] = bonus;
                rh[63] = new_pos;
            }
        }
    }
    lf_pdl_launch();
}
