// Native zero-cuBLAS / zero-NCCL CUDA kernel suite for Qwen4-35B-A3B (`qwen4exp`):
// - 4-stream Hyper-Connections (`hc = 4`, `low_rank = 256`) + inline `Q8_1_16` activation quantization
// - Layer-1 20.5B PLE (`VramSharded` on-GPU dequantize-gather + signed-sqrt gate + `kern=4, dil=3, hist=9` conv)
// - 30-layer Gated DeltaNet (`D = 128`, register-cached `[128, 128]` F32 state update + circular ring commit)
// - 10-layer Qwen Sparse Attention (`hd = 256`, partial NeoX RoPE-64, 4-head Lightning Indexer + O(N) 3-pass FP16 radix top-512,
//   Split-K `F16` / `Q8_0` KV online-softmax dense `<=2050` + sparse `>2050`)
// - 256-expert Softmax top-8 router + shared-expert combine (`TP=1` direct HC scatter or `TP=2` BF16 partial)
#include "qsc_common.cuh"

struct Q4HcArgs {
    const int32_t* tokens;
    const bf16_t* embed_w;
    float* res_hc;
    const void* sub_in;
    const float* norm_w;
    float* inject_w;
    float* out_f32;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    int32_t m;
    int32_t n_embd;
    int32_t hc;
    int32_t low_rank;
    int32_t stride;
    int32_t flags;
    float eps;
    float inv_hc;
};

struct Q4QscPleArgs {
    const int32_t* row_indices;
    const uint8_t* ple_codes;
    const uint8_t* ple_params;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    const void* ple_key;
    const void* ple_val;
    float* res_hc;
    const float* norms_cat;
    const float* conv_w;
    float* conv_state;
    float* gated;
    float* normed;
    const uint32_t* frame;
    int32_t m;
    int32_t n_embd;
    int32_t hc;
    int32_t local_heads;
    int32_t head_dim;
    int32_t row_offset;
    int32_t fmt_and_flags;
    int32_t _pad;
    float scale;
    float eps;
};

struct Q4GdnArgs {
    const float* qkvz;
    const float* ba;
    const float* conv_w;
    float* conv_state;
    const float* ssm_dt;
    const float* ssm_a;
    const float* ssm_norm;
    float* qkv_silu;
    float* gb;
    float* gdn_state;
    float* delta_out;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    const uint32_t* frame;
    int32_t m;
    int32_t gdn_idx;
    int32_t n_gdn;
    int32_t n_k_heads;
    int32_t n_v_heads;
    int32_t d_state;
    int32_t flags;
    float eps;
    const int32_t* row_slot;
    const int32_t* row_pos;
    int64_t kv_slot_stride;
};

struct Q4QsaArgs {
    const float* q_gate;
    const float* k_in;
    const float* v_in;
    const float* qk_norms;
    float* q_out;
    float* gate_out;
    uint32_t* kv_cache;
    float* idx_q;
    const float* idx_k_in;
    const float* idx_norms;
    uint32_t* idx_raw;
    uint32_t* idx_pool;
    float* idx_scores;
    uint32_t* idx_sel;
    float* part_o;
    float2* part_ml;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    const uint32_t* frame;
    int32_t m;
    int32_t layer;
    int32_t ctx;
    int32_t n_head;
    int32_t n_kv;
    int32_t hd;
    int32_t n_rot;
    int32_t idx_n_head;
    int32_t idx_hd;
    int32_t top_blk;
    int32_t split_k_and_flags;
    float eps;
    float rope_base;
    float kq_scale;
    const int32_t* row_slot;
    const int32_t* row_pos;
    int64_t kv_slot_stride;
};

struct Q4MoeArgs {
    const float* router_logits;
    int32_t* out_ids;
    float* out_weights;
    int32_t* expert_offsets;
    int32_t* dst2src;
    const float* sh_gate;
    const float* sh_up;
    bf16_t* sh_bf16;
    int8_t* sh_q8;
    float2* sh_ds;
    const float* exp_partials;
    const float* sh_down;
    const float* cur_f32;
    const float* shexp_gate_w;
    const float* inject_w;
    void* res_hc_or_bf16;
    int32_t m;
    int32_t n_embd;
    int32_t n_experts;
    int32_t top_k;
    int32_t sh_inter;
    int32_t hc;
    int32_t write_bf16_partial;
    float route_scale;
};

struct Q4ArgmaxArgs {
    const float* logits;
    float* part_vals;
    int32_t* part_idxs;
    int32_t* out_toks;
    int32_t m;
    int32_t vocab;
    int32_t num_parts;
    int32_t _pad;
};

static_assert(sizeof(Q4HcArgs) == 112, "Q4HcArgs ABI mismatch");
static_assert(sizeof(Q4QscPleArgs) == 160, "Q4QscPleArgs ABI mismatch");
static_assert(sizeof(Q4GdnArgs) == 176, "Q4GdnArgs ABI mismatch");
static_assert(sizeof(Q4QsaArgs) == 240, "Q4QsaArgs ABI mismatch");
static_assert(sizeof(Q4MoeArgs) == 160, "Q4MoeArgs ABI mismatch");
static_assert(sizeof(Q4ArgmaxArgs) == 48, "Q4ArgmaxArgs ABI mismatch");

// Helper: quantize 32 floats across one warp into BF16 + `Q8_1_16` (`int8_t[32]` + `2 x float2(d, d*sum16)`).
// Matches `qsc_quant_x_q8_1_16` (`lf_rbf(val)` BF16 rounding before int8 quant) bit-for-bit!
LF_DEV void q4_warp_store_bf16_q8(
    float raw_v,
    int64_t elem_off,
    int64_t ds16_off,
    bf16_t* dst_bf16,
    int8_t* dst_q8,
    float2* dst_ds
) {
    int lane = (int)threadIdx.x & 31;
    bf16_t b = lf_tobf(raw_v);
    if (dst_bf16) dst_bf16[elem_off + lane] = b;
    if (!dst_q8 || !dst_ds) return;
    float v = lf_bf(b);
    float amax = lf_warp_max(fabsf(v));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q = max(-127, min(127, __float2int_rn(v * inv)));
    dst_q8[elem_off + lane] = (int8_t)q;
    int s16 = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        s16 += __shfl_xor_sync(0xffffffffu, s16, off);
    }
    if (lane == 0) {
        dst_ds[ds16_off] = make_float2(d, d * (float)s16);
    } else if (lane == 16) {
        dst_ds[ds16_off + 1] = make_float2(d, d * (float)s16);
    }
}

// ============================================================================
// 1. Token Embedding Lookup + 4-Stream Hyper-Connection Broadcast & Mixers
// ============================================================================

// `grid = [M, 1, 1], block = [256, 1, 1]`
// Looks up `tokens[m]` in `embed_w [vocab, n_embd]` (BF16), writes optional `out_f32 [M, n_embd]` &
// `out_bf16 [M, n_embd]`, and broadcasts across `res_hc [M, hc, n_embd]` when `res_hc != nullptr`.
// When `a.flags == 1` (multimodal image splice): reads `a.out_f32 [m * n_embd + i]` and broadcasts
// across `res_hc[(a.stride + m), 0..hc, i]` without touching `embed_w`!
LF_KERNEL(q4_embed_broadcast_hc, Q4HcArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.x;
    if (m >= a.m || a.n_embd <= 0) { lf_pdl_launch(); return; }
    if (a.flags == 1) {
        const float* src = a.out_f32 + (int64_t)m * a.n_embd;
        int64_t m_base = (int64_t)(a.stride + m) * a.hc * a.n_embd;
        for (int i = (int)threadIdx.x; i < a.n_embd; i += (int)blockDim.x) {
            float v = src[i];
            if (a.res_hc) {
                for (int s = 0; s < a.hc; ++s) {
                    a.res_hc[m_base + (int64_t)s * a.n_embd + i] = v;
                }
            }
        }
        lf_pdl_launch();
        return;
    }
    int tok = a.tokens[m];
    const bf16_t* erow = a.embed_w + (int64_t)tok * a.n_embd;
    for (int i = (int)threadIdx.x; i < a.n_embd; i += (int)blockDim.x) {
        bf16_t b = erow[i];
        float v = lf_bf(b);
        if (a.out_bf16) a.out_bf16[(int64_t)m * a.n_embd + i] = b;
        if (a.out_f32) a.out_f32[(int64_t)m * a.n_embd + i] = v;
        if (a.res_hc) {
            int64_t m_base = (int64_t)m * a.hc * a.n_embd;
            for (int s = 0; s < a.hc; ++s) {
                a.res_hc[m_base + (int64_t)s * a.n_embd + i] = v;
            }
        }
    }
    lf_pdl_launch();
}

// Wave 4E + Qwen3.8-Flash-Next: Vectorized `(n_embd/4)`-thread `float4` + 8-lane subwarp `int32` Q8_1_16 HC norm
// (`(n_embd & 127) == 0 && n_embd <= 4096`, e.g. `2048` @ 512t, `2560` @ 640t!).
// Single pass over `res_hc` (held in registers), 4x fewer memory ops, 7x fewer warp shuffles vs scalar `q4_hc_norm_q8`!
// `grid = [hc, M, 1], block = [n_embd / 4, 1, 1]`.
extern "C" __global__ __launch_bounds__(640, 2) void q4_hc_norm_q8_v4(const __grid_constant__ Q4HcArgs a) {
    lf_pdl_wait();
    __shared__ float s_red[32];
    int s = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int n4 = a.n_embd >> 2;
    if (s >= a.hc || m >= a.m || (a.n_embd & 127) != 0 || a.n_embd <= 0 || a.n_embd > 4096 || (int)blockDim.x != n4) {
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = n4 >> 5;
    int n_sub16 = a.n_embd >> 4;
    int64_t base4 = ((int64_t)m * a.hc + s) * n4 + tid;

    float4 rv = __ldg(((const float4*)a.res_hc) + base4);
    float ss = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, rv.w * rv.w)));
    ss = lf_warp_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    float tot = lf_warp_sum((lane < n_warps) ? s_red[lane] : 0.f);
    float sc = rsqrtf(tot / (float)a.n_embd + a.eps);

    float4 nw = __ldg(((const float4*)a.norm_w) + (int64_t)s * n4 + tid);
    float4 y = make_float4(rv.x * sc * nw.x, rv.y * sc * nw.y, rv.z * sc * nw.z, rv.w * sc * nw.w);

    bf16_t b0 = lf_tobf(y.x), b1 = lf_tobf(y.y), b2 = lf_tobf(y.z), b3 = lf_tobf(y.w);
    uint2 bo = make_uint2(
        (uint32_t)__bfloat16_as_ushort(b0) | ((uint32_t)__bfloat16_as_ushort(b1) << 16),
        (uint32_t)__bfloat16_as_ushort(b2) | ((uint32_t)__bfloat16_as_ushort(b3) << 16)
    );
    if (a.out_f32) {
        if ((a.flags & 2) != 0) ((uint2*)a.out_f32)[base4] = bo;
        else                    ((float4*)a.out_f32)[base4] = y;
    }
    if (a.out_bf16) {
        ((uint2*)a.out_bf16)[base4] = bo;
    }
    if (!a.out_q8 || !a.out_ds) { lf_pdl_launch(); return; }

    float v0 = lf_bf(b0), v1 = lf_bf(b1), v2 = lf_bf(b2), v3 = lf_bf(b3);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    uint32_t qpack = ((uint32_t)(uint8_t)(int8_t)q0)
                   | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                   | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                   | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
    ((uint32_t*)a.out_q8)[base4] = qpack;

    int s16 = q0 + q1 + q2 + q3;
    s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
    s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
    if ((lane & 3) == 0) {
        a.out_ds[((int64_t)m * a.hc + s) * n_sub16 + (tid >> 2)] = make_float2(d, d * (float)s16);
    }
    lf_pdl_launch();
}

// Grouped RMSNorm over `hc` streams -> `out_f32` (`xn`), `out_bf16`, `out_q8`, `out_ds`.
// `grid = [hc, M, 1], block = [256, 1, 1]` (`n_embd % 32 == 0`).
LF_KERNEL(q4_hc_norm_q8, Q4HcArgs) {
    __shared__ float s_red[8];
    lf_pdl_wait();
    int s = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (s >= a.hc || m >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.n_embd;
    int64_t base = ((int64_t)m * a.hc + s) * n;
    int64_t wbase = (int64_t)s * n;

    float ss = 0.f;
    for (int i = tid; i < n; i += 256) {
        float v = a.res_hc[base + i];
        ss = fmaf(v, v, ss);
    }
    ss = lf_warp_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    float tot = (lane < 8) ? s_red[lane] : 0.f;
    tot = lf_warp_sum(tot);
    float sc = rsqrtf(tot / (float)n + a.eps);

    int n_blk32 = n >> 5;
    int64_t ds_base = ((int64_t)m * a.hc + s) * (n >> 4);
    for (int b32 = wid; b32 < n_blk32; b32 += 8) {
        int i = b32 * 32 + lane;
        float y = a.res_hc[base + i] * sc * a.norm_w[wbase + i];
        if (a.out_f32) a.out_f32[base + i] = y;
        q4_warp_store_bf16_q8(y, base - lane + i, ds_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// HC low-rank scale + SiLU + `Q8_1_16` quant, plus optional `inject_w = 2 * sigmoid(inject / hc)`.
// `grid = [1, M, 1], block = [256, 1, 1]` (`low_rank % 32 == 0`).
// `sub_in` points to `const float* lo_inject [M, stride]` (or `[split_k, stride]` when `M == 1 && (flags >> 8) > 1`!);
// `flags & 1` enables `inject_w` write; `(flags >> 8) & 0xFF` specifies deterministic `M=1` Split-K planes to reduce.
LF_KERNEL(q4_hc_lo_silu_q8, Q4HcArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) { lf_pdl_launch(); return; }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int lr = a.low_rank;
    int split_k = max(1, (a.flags >> 8) & 0xFF);
    const float* lo_in = ((const float*)a.sub_in) + (int64_t)m * a.stride;

    int n_blk32 = lr >> 5;
    int64_t elem_base = (int64_t)m * lr;
    int64_t ds_base = (int64_t)m * (lr >> 4);
    for (int b32 = wid; b32 < n_blk32; b32 += 8) {
        int i = b32 * 32 + lane;
        float acc = lo_in[i];
        if (a.m == 1 && split_k > 1) {
            for (int sk = 1; sk < split_k; ++sk) acc += lo_in[(int64_t)sk * a.stride + i];
        }
        float y = lf_silu(acc * a.inv_hc);
        q4_warp_store_bf16_q8(y, elem_base + b32 * 32, ds_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    if ((a.flags & 1) != 0 && tid < a.hc) {
        float acc = lo_in[lr + tid];
        if (a.m == 1 && split_k > 1) {
            for (int sk = 1; sk < split_k; ++sk) acc += lo_in[(int64_t)sk * a.stride + lr + tid];
        }
        a.inject_w[(int64_t)m * a.hc + tid] = 2.f * lf_sigmoid(acc * a.inv_hc);
    }
    lf_pdl_launch();
}

// HC stream gate-mix: `cur = inv_hc * sum_{s=0..hc} xn[s] * sigmoid(gate[s])` -> `cur_f32`, `cur_bf16`, `cur_q8`, `cur_ds`.
// `grid = [ceil(n_embd / 256), M, 1], block = [256, 1, 1]`.
// `res_hc` = `const float* xn [M, hc, n_embd]`, `sub_in` = `const float* gate [M, hc, n_embd]`.
LF_KERNEL(q4_hc_gate_mix_q8, Q4HcArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) { lf_pdl_launch(); return; }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.n_embd;
    int n_blk32 = n >> 5;
    int b32 = (int)blockIdx.x * 8 + wid;
    if (b32 >= n_blk32) { lf_pdl_launch(); return; }

    int i = b32 * 32 + lane;
    const float* xn = a.res_hc + (int64_t)m * a.hc * n + i;
    float acc = 0.f;
    if ((a.flags & 1) != 0) {
        const bf16_t* gt = ((const bf16_t*)a.sub_in) + (int64_t)m * a.hc * n + i;
        for (int s = 0; s < a.hc; ++s) {
            acc += xn[(int64_t)s * n] * lf_sigmoid(lf_bf(gt[(int64_t)s * n]));
        }
    } else {
        const float* gt = ((const float*)a.sub_in) + (int64_t)m * a.hc * n + i;
        for (int s = 0; s < a.hc; ++s) {
            acc += xn[(int64_t)s * n] * lf_sigmoid(gt[(int64_t)s * n]);
        }
    }
    float y = acc * a.inv_hc;
    int64_t out_off = (int64_t)m * n;
    if (a.out_f32) a.out_f32[out_off + i] = y;
    q4_warp_store_bf16_q8(y, out_off + b32 * 32, (int64_t)m * (n >> 4) + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    lf_pdl_launch();
}

// Vectorized 4-elem/thread HC gate-mix + Q8_1_16 quant (`grid = [1, M, 1], block = [n_embd / 4, 1, 1]`).
// `flags & 1`: `sub_in` (`gate`) is BF16; `flags & 2`: `res_hc` (`xn`) is BF16 (halves `d_xn` R+W traffic in prefill!).
extern "C" __global__ __launch_bounds__(640, 2) void q4_hc_gate_mix_q8_v4(const __grid_constant__ Q4HcArgs a) {
    int m = (int)blockIdx.y;
    int n4 = a.n_embd >> 2;
    if (m >= a.m || (a.n_embd & 127) != 0 || a.n_embd <= 0 || a.n_embd > 4096 || (int)blockDim.x != n4) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int n_sub16 = a.n_embd >> 4;
    bool gt_bf16 = (a.flags & 1) != 0;
    bool xn_bf16 = (a.flags & 2) != 0;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int64_t row_base4 = (int64_t)m * a.hc * n4 + tid;
    for (int s = 0; s < a.hc; ++s) {
        int64_t off4 = row_base4 + (int64_t)s * n4;
        float x0, x1, x2, x3;
        if (xn_bf16) {
            uint2 xv = __ldg(((const uint2*)a.res_hc) + off4);
            x0 = lf_bf(__ushort_as_bfloat16((uint16_t)(xv.x & 0xFFFFu)));
            x1 = lf_bf(__ushort_as_bfloat16((uint16_t)(xv.x >> 16)));
            x2 = lf_bf(__ushort_as_bfloat16((uint16_t)(xv.y & 0xFFFFu)));
            x3 = lf_bf(__ushort_as_bfloat16((uint16_t)(xv.y >> 16)));
        } else {
            float4 xf = __ldg(((const float4*)a.res_hc) + off4);
            x0 = xf.x; x1 = xf.y; x2 = xf.z; x3 = xf.w;
        }
        float g0, g1, g2, g3;
        if (gt_bf16) {
            uint2 gv = __ldg(((const uint2*)a.sub_in) + off4);
            g0 = lf_bf(__ushort_as_bfloat16((uint16_t)(gv.x & 0xFFFFu)));
            g1 = lf_bf(__ushort_as_bfloat16((uint16_t)(gv.x >> 16)));
            g2 = lf_bf(__ushort_as_bfloat16((uint16_t)(gv.y & 0xFFFFu)));
            g3 = lf_bf(__ushort_as_bfloat16((uint16_t)(gv.y >> 16)));
        } else {
            float4 gf = __ldg(((const float4*)a.sub_in) + off4);
            g0 = gf.x; g1 = gf.y; g2 = gf.z; g3 = gf.w;
        }
        a0 = fmaf(x0, lf_sigmoid(g0), a0);
        a1 = fmaf(x1, lf_sigmoid(g1), a1);
        a2 = fmaf(x2, lf_sigmoid(g2), a2);
        a3 = fmaf(x3, lf_sigmoid(g3), a3);
    }
    float4 y = make_float4(a0 * a.inv_hc, a1 * a.inv_hc, a2 * a.inv_hc, a3 * a.inv_hc);
    int64_t out4 = (int64_t)m * n4 + tid;
    if (a.out_f32) ((float4*)a.out_f32)[out4] = y;
    bf16_t b0 = lf_tobf(y.x), b1 = lf_tobf(y.y), b2 = lf_tobf(y.z), b3 = lf_tobf(y.w);
    if (a.out_bf16) {
        uint2 bo = make_uint2(
            (uint32_t)__bfloat16_as_ushort(b0) | ((uint32_t)__bfloat16_as_ushort(b1) << 16),
            (uint32_t)__bfloat16_as_ushort(b2) | ((uint32_t)__bfloat16_as_ushort(b3) << 16)
        );
        ((uint2*)a.out_bf16)[out4] = bo;
    }
    if (!a.out_q8 || !a.out_ds) return;
    float v0 = lf_bf(b0), v1 = lf_bf(b1), v2 = lf_bf(b2), v3 = lf_bf(b3);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    uint32_t qpack = ((uint32_t)(uint8_t)(int8_t)q0)
                   | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                   | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                   | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
    ((uint32_t*)a.out_q8)[out4] = qpack;
    int s16 = q0 + q1 + q2 + q3;
    s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
    s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
    if ((lane & 3) == 0) {
        a.out_ds[(int64_t)m * n_sub16 + (tid >> 2)] = make_float2(d, d * (float)s16);
    }
}

// HC residual combine: `res_hc[m, s, i] += sub_in[m, i] * inject_w[m, s]`.
// `flags & 1` selects `bf16_t* sub_in` (`TP=2` post-AllReduce!) vs `float* sub_in` (`TP=1`).
// `grid = [ceil(hc * n_embd / 256), M, 1], block = [256, 1, 1]`.
LF_KERNEL(q4_hc_combine, Q4HcArgs) {
    lf_pdl_wait();
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int m = (int)blockIdx.y;
    int hc_dim = a.hc * a.n_embd;
    if (m >= a.m || idx >= hc_dim) { lf_pdl_launch(); return; }
    int s = idx / a.n_embd;
    int c = idx - s * a.n_embd;
    float sv = ((a.flags & 1) != 0)
        ? lf_bf(((const bf16_t*)a.sub_in)[(int64_t)m * a.n_embd + c])
        : ((const float*)a.sub_in)[(int64_t)m * a.n_embd + c];
    a.res_hc[(int64_t)m * hc_dim + idx] += sv * a.inject_w[(int64_t)m * a.hc + s];
    lf_pdl_launch();
}

// Saturated 1-CTA/row Q8_0 HC down-projection (`[N=260, K=8192]`) + fused `inject_w` write (E9-HC).
// `grid = [stride (N), 1, 1], block = [256, 1, 1]`.
// Reuses `Q4HcArgs`: `tokens = w_codes`, `embed_w = w_params`, `norm_w = tensor_sc`,
// `out_q8 = x_q8 [m, K]`, `out_ds = x_ds [m, K/16]`, `out_f32 = lo_inj [m, stride]`, `inject_w = inject_w [m, hc]`,
// `n_embd = K` (`K % 32 == 0`). Reads each 16B weight chunk once across all `m <= 4` tokens!
template <int MAX_M, bool EXACT_M = false>
LF_DEV void q4_hc_down_q8_impl(const Q4HcArgs& a) {
    int row = (int)blockIdx.x;
    if (row >= a.stride || a.m <= 0 || a.m > MAX_M) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int K = a.n_embd;
    int n_u4 = K >> 4;
    int n_b32 = K >> 5;
    int k16 = K >> 4;

    const uint8_t* rc = ((const uint8_t*)a.tokens) + (int64_t)row * K;
    const uint16_t* rp16 = (const uint16_t*)(((const uint8_t*)a.embed_w) + (int64_t)row * (n_b32 * 2));
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;
    const int8_t* xq8 = (const int8_t*)a.out_q8;
    const float2* xds = (const float2*)a.out_ds;

    float acc[MAX_M];
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) acc[p] = 0.f;

    for (int i16 = tid; i16 < n_u4; i16 += 256) {
        int b32 = i16 >> 1;
        uint4 wv;
#if LF_ARCH >= 800
        asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
            : "l"(rc + (int64_t)i16 * 16));
#else
        wv = __ldcs((const uint4*)(rc + (int64_t)i16 * 16));
#endif
        float dl = __half2float(__ushort_as_half(__ldcs(rp16 + b32))) * tsc;
        if constexpr (EXACT_M || MAX_M <= 4) {
#pragma unroll
            for (int p = 0; p < MAX_M; ++p) {
                if (EXACT_M || p < a.m) {
                    int4 xv = __ldg(((const int4*)(xq8 + (int64_t)p * K)) + i16);
                    int id = __dp4a((int)wv.x, xv.x, __dp4a((int)wv.y, xv.y, __dp4a((int)wv.z, xv.z, __dp4a((int)wv.w, xv.w, 0))));
                    float dx = __ldg(xds + (int64_t)p * k16 + (b32 << 1)).x;
                    acc[p] = fmaf(dl * dx, (float)id, acc[p]);
                }
            }
        } else {
            for (int p = 0; p < a.m; ++p) {
                int4 xv = __ldg(((const int4*)(xq8 + (int64_t)p * K)) + i16);
                int id = __dp4a((int)wv.x, xv.x, __dp4a((int)wv.y, xv.y, __dp4a((int)wv.z, xv.z, __dp4a((int)wv.w, xv.w, 0))));
                float dx = __ldg(xds + (int64_t)p * k16 + (b32 << 1)).x;
                acc[p] = fmaf(dl * dx, (float)id, acc[p]);
            }
        }
    }

    __shared__ float s_red[MAX_M][8];
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) {
        if (EXACT_M || p < a.m) {
            float ws = lf_warp_sum(acc[p]);
            if (lane == 0) s_red[p][wid] = ws;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            if (EXACT_M || p < a.m) {
                float v = s_red[p][lane];
                v += __shfl_xor_sync(0x000000ffu, v, 4);
                v += __shfl_xor_sync(0x000000ffu, v, 2);
                v += __shfl_xor_sync(0x000000ffu, v, 1);
                if (lane == 0) {
                    a.out_f32[(int64_t)p * a.stride + row] = v;
                    if ((a.flags & 1) != 0 && row >= a.low_rank && (row - a.low_rank) < a.hc) {
                        a.inject_w[(int64_t)p * a.hc + (row - a.low_rank)] = 2.f * lf_sigmoid(v * a.inv_hc);
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q8_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_impl<1, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q8_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_impl<2, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q8_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_impl<3, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q8_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_impl<4, false>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q8_m8(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_impl<8, false>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void q4_hc_down_q8_m16(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_impl<16, false>(a); }

// 4-row/CTA 512-thread (`grid = [ceil(stride / 4), 1, 1], block = [512, 1, 1]`) `w_hc_down` for `K == 8192` (`Q8_0`):
// Maps all `512` `uint4`s (`8192 B`) 1-to-1 onto `tid in 0..511` (ZERO K-loop!), loads `xq8` ONCE across 4 rows
// (`4x` less L2 `xq8` traffic: `520 KB` vs `2.08 MB`), and issues 4 streaming `L2::256B` weight loads in parallel!
template <int MAX_M, bool EXACT_M = true>
LF_DEV void q4_hc_down_q8_4r_impl(const Q4HcArgs& a) {
    __shared__ float s_red[4][MAX_M][16];
    lf_pdl_wait();
    int r0 = (int)blockIdx.x * 4;
    if (r0 >= a.stride || a.m <= 0 || a.m > MAX_M || (EXACT_M && a.m != MAX_M) || a.n_embd != 8192) {
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x; // 0..511 (16B each = 8192B exact!)
    int wid = tid >> 5;         // 0..15
    int lane = tid & 31;
    int b32 = tid >> 1;         // 0..255

    const uint8_t* w_base = (const uint8_t*)a.tokens;
    const uint16_t* p_base = (const uint16_t*)a.embed_w;
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;
    const int8_t* xq8 = (const int8_t*)a.out_q8;
    const float2* xds = (const float2*)a.out_ds;

    auto ld256 = [](const void* p) -> uint4 {
        uint4 v;
#if LF_ARCH >= 800
        asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = __ldcs((const uint4*)p);
#endif
        return v;
    };

    bool v1 = (r0 + 1 < a.stride), v2 = (r0 + 2 < a.stride), v3 = (r0 + 3 < a.stride);
    int64_t c_off = (int64_t)tid * 16;
    uint4 w0 = ld256(w_base + (int64_t)(r0 + 0) * 8192 + c_off);
    uint4 w1 = v1 ? ld256(w_base + (int64_t)(r0 + 1) * 8192 + c_off) : make_uint4(0, 0, 0, 0);
    uint4 w2 = v2 ? ld256(w_base + (int64_t)(r0 + 2) * 8192 + c_off) : make_uint4(0, 0, 0, 0);
    uint4 w3 = v3 ? ld256(w_base + (int64_t)(r0 + 3) * 8192 + c_off) : make_uint4(0, 0, 0, 0);

    float d0 = __half2float(__ushort_as_half(__ldcs(p_base + (int64_t)(r0 + 0) * 256 + b32))) * tsc;
    float d1 = v1 ? (__half2float(__ushort_as_half(__ldcs(p_base + (int64_t)(r0 + 1) * 256 + b32))) * tsc) : 0.f;
    float d2 = v2 ? (__half2float(__ushort_as_half(__ldcs(p_base + (int64_t)(r0 + 2) * 256 + b32))) * tsc) : 0.f;
    float d3 = v3 ? (__half2float(__ushort_as_half(__ldcs(p_base + (int64_t)(r0 + 3) * 256 + b32))) * tsc) : 0.f;

#pragma unroll
    for (int p = 0; p < MAX_M; ++p) {
        if (EXACT_M || p < a.m) {
            int4 xv = __ldg(((const int4*)(xq8 + (int64_t)p * 8192)) + tid);
            float dx = __ldg(xds + (int64_t)p * 512 + (b32 << 1)).x;
            int id0 = __dp4a((int)w0.x, xv.x, __dp4a((int)w0.y, xv.y, __dp4a((int)w0.z, xv.z, __dp4a((int)w0.w, xv.w, 0))));
            int id1 = __dp4a((int)w1.x, xv.x, __dp4a((int)w1.y, xv.y, __dp4a((int)w1.z, xv.z, __dp4a((int)w1.w, xv.w, 0))));
            int id2 = __dp4a((int)w2.x, xv.x, __dp4a((int)w2.y, xv.y, __dp4a((int)w2.z, xv.z, __dp4a((int)w2.w, xv.w, 0))));
            int id3 = __dp4a((int)w3.x, xv.x, __dp4a((int)w3.y, xv.y, __dp4a((int)w3.z, xv.z, __dp4a((int)w3.w, xv.w, 0))));
            float s0 = lf_warp_sum((d0 * dx) * (float)id0);
            float s1 = lf_warp_sum((d1 * dx) * (float)id1);
            float s2 = lf_warp_sum((d2 * dx) * (float)id2);
            float s3 = lf_warp_sum((d3 * dx) * (float)id3);
            if (lane == 0) {
                s_red[0][p][wid] = s0;
                s_red[1][p][wid] = s1;
                s_red[2][p][wid] = s2;
                s_red[3][p][wid] = s3;
            }
        }
    }
    __syncthreads();

    if (wid < 4 && lane < 16) {
        int row = r0 + wid;
        if (row < a.stride) {
#pragma unroll
            for (int p = 0; p < MAX_M; ++p) {
                if (EXACT_M || p < a.m) {
                    float v = s_red[wid][p][lane];
                    v += __shfl_xor_sync(0x0000ffffu, v, 8);
                    v += __shfl_xor_sync(0x0000ffffu, v, 4);
                    v += __shfl_xor_sync(0x0000ffffu, v, 2);
                    v += __shfl_xor_sync(0x0000ffffu, v, 1);
                    if (lane == 0) {
                        a.out_f32[(int64_t)p * a.stride + row] = v;
                        if ((a.flags & 1) != 0 && row >= a.low_rank && (row - a.low_rank) < a.hc) {
                            a.inject_w[(int64_t)p * a.hc + (row - a.low_rank)] = 2.f * lf_sigmoid(v * a.inv_hc);
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_down_q8_4r_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_4r_impl<1, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_down_q8_4r_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_4r_impl<2, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_down_q8_4r_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_4r_impl<3, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_down_q8_4r_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_4r_impl<4, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_down_q8_4r_m8(const __grid_constant__ Q4HcArgs a) { q4_hc_down_q8_4r_impl<8, false>(a); }

// Fused `SiLU + Q8_1` (SMEM) + `w_hc_up [hc * n_embd, 256]` (Q8_0, 8-lane coalesced 128B) + `gate_mix` + `d_cur` `BF16/Q8_1_16` (E9-HC).
// Eliminates `q4_hc_lo_silu_q8`, `w_hc_up` idle warp lanes (75% wasted), `d_hc_gate` HBM round-trip, and `q4_hc_gate_mix_q8`!
// `grid = [n_embd / 32, 1, 1], block = [256, 1, 1]` (`low_rank == 256`, `n_embd % 32 == 0`).
// Reuses `Q4HcArgs`: `tokens = w_codes`, `embed_w = w_params`, `norm_w = tensor_sc`,
// `sub_in = d_lo_inj [m, stride]`, `res_hc = d_xn_f32 [m, hc, n_embd]`,
// `out_f32/out_bf16/out_q8/out_ds = d_cur_*`.
template <int MAX_M, bool EXACT_M = false>
LF_DEV void q4_hc_up_mix_q8_impl(const Q4HcArgs& a) {
    if (a.m <= 0 || a.m > MAX_M || a.low_rank != 256) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ alignas(16) int8_t s_lo_q8[MAX_M][256];
    __shared__ float s_lo_dx[MAX_M][8];
    __shared__ float s_mix[MAX_M][32];

    const float* lo_in = (const float*)a.sub_in;
    if constexpr (EXACT_M || MAX_M <= 4) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            if (EXACT_M || p < a.m) {
                float v = lf_silu(lo_in[(int64_t)p * a.stride + tid] * a.inv_hc);
                float amax = lf_warp_max(fabsf(v));
                float d = amax / 127.f;
                float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
                int q = max(-127, min(127, __float2int_rn(v * inv)));
                s_lo_q8[p][tid] = (int8_t)q;
                if (lane == 0) s_lo_dx[p][wid] = d;
            }
        }
    } else {
        for (int p = 0; p < a.m; ++p) {
            float v = lf_silu(lo_in[(int64_t)p * a.stride + tid] * a.inv_hc);
            float amax = lf_warp_max(fabsf(v));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(v * inv)));
            s_lo_q8[p][tid] = (int8_t)q;
            if (lane == 0) s_lo_dx[p][wid] = d;
        }
    }
    __syncthreads();

    int grp = tid >> 3;      // 0..31 -> output column within 32-col CTA tile
    int glane = tid & 7;     // 0..7  -> 128B coalesced chunk of 256B Q8_0 row
    int col = (int)blockIdx.x * 32 + grp;
    int b_lo = glane >> 1;   // 0..3
    int b_hi = 4 + b_lo;     // 4..7

    const uint8_t* w_codes = (const uint8_t*)a.tokens;
    const uint16_t* w_params16 = (const uint16_t*)a.embed_w;
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;

    float mix[MAX_M];
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) mix[p] = 0.f;

    for (int s = 0; s < a.hc; ++s) {
        int row = s * a.n_embd + col;
        const uint8_t* rc = w_codes + (int64_t)row * 256;
        const uint16_t* rp16 = w_params16 + (int64_t)row * 8;
        uint4 w0 = __ldg((const uint4*)(rc + glane * 16));
        uint4 w1 = __ldg((const uint4*)(rc + 128 + glane * 16));
        float d0 = __half2float(__ushort_as_half(__ldg(rp16 + b_lo))) * tsc;
        float d1 = __half2float(__ushort_as_half(__ldg(rp16 + b_hi))) * tsc;
        if constexpr (EXACT_M || MAX_M <= 4) {
#pragma unroll
            for (int p = 0; p < MAX_M; ++p) {
                if (EXACT_M || p < a.m) {
                    int4 x0 = ((const int4*)s_lo_q8[p])[glane];
                    int4 x1 = ((const int4*)s_lo_q8[p])[8 + glane];
                    int id0 = __dp4a((int)w0.x, x0.x, __dp4a((int)w0.y, x0.y, __dp4a((int)w0.z, x0.z, __dp4a((int)w0.w, x0.w, 0))));
                    int id1 = __dp4a((int)w1.x, x1.x, __dp4a((int)w1.y, x1.y, __dp4a((int)w1.z, x1.z, __dp4a((int)w1.w, x1.w, 0))));
                    float g = fmaf(d0 * s_lo_dx[p][b_lo], (float)id0, d1 * s_lo_dx[p][b_hi] * (float)id1);
                    g += __shfl_xor_sync(0xffffffffu, g, 4);
                    g += __shfl_xor_sync(0xffffffffu, g, 2);
                    g += __shfl_xor_sync(0xffffffffu, g, 1);
                    if (glane == 0) {
                        float xv = a.res_hc[((int64_t)p * a.hc + s) * a.n_embd + col];
                        mix[p] = fmaf(xv, lf_sigmoid(g), mix[p]);
                    }
                }
            }
        } else {
            for (int p = 0; p < a.m; ++p) {
                int4 x0 = ((const int4*)s_lo_q8[p])[glane];
                int4 x1 = ((const int4*)s_lo_q8[p])[8 + glane];
                int id0 = __dp4a((int)w0.x, x0.x, __dp4a((int)w0.y, x0.y, __dp4a((int)w0.z, x0.z, __dp4a((int)w0.w, x0.w, 0))));
                int id1 = __dp4a((int)w1.x, x1.x, __dp4a((int)w1.y, x1.y, __dp4a((int)w1.z, x1.z, __dp4a((int)w1.w, x1.w, 0))));
                float g = fmaf(d0 * s_lo_dx[p][b_lo], (float)id0, d1 * s_lo_dx[p][b_hi] * (float)id1);
                g += __shfl_xor_sync(0xffffffffu, g, 4);
                g += __shfl_xor_sync(0xffffffffu, g, 2);
                g += __shfl_xor_sync(0xffffffffu, g, 1);
                if (glane == 0) {
                    float xv = a.res_hc[((int64_t)p * a.hc + s) * a.n_embd + col];
                    mix[p] = fmaf(xv, lf_sigmoid(g), mix[p]);
                }
            }
        }
    }

    if (glane == 0) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            if (EXACT_M || p < a.m) {
                s_mix[p][grp] = mix[p] * a.inv_hc;
            }
        }
    }
    __syncthreads();

    for (int p = wid; p < (EXACT_M ? MAX_M : a.m); p += 8) {
        float y = s_mix[p][lane];
        int64_t out_off = (int64_t)p * a.n_embd;
        if (a.out_f32) a.out_f32[out_off + (int64_t)blockIdx.x * 32 + lane] = y;
        q4_warp_store_bf16_q8(
            y,
            out_off + (int64_t)blockIdx.x * 32,
            (int64_t)p * (a.n_embd >> 4) + (int64_t)blockIdx.x * 2,
            a.out_bf16,
            a.out_q8,
            a.out_ds
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q8_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_impl<1, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q8_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_impl<2, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q8_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_impl<3, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q8_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_impl<4, false>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q8_m8(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_impl<8, false>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void q4_hc_up_mix_q8_m16(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_impl<16, false>(a); }

// Fused `SiLU + Q8_1` (SMEM) + `w_hc_up [hc * n_embd, 256]` (Q6_K, 1 superblock/row, 8-lane subwarp) + `gate_mix` + `BF16/Q8_1_16`.
// Accelerates mixed `(w_down = Q8_0, w_up = Q6_K)` Hyper-Connections in Unsloth `UD-IQ2_M`, `UD-IQ3_XXS`, `UD-IQ4_XS`, and `UD-Q6_K`.
template <int MAX_M, bool EXACT_M = false>
LF_DEV void q4_hc_up_mix_q6k_impl(const Q4HcArgs& a) {
    if (a.m <= 0 || a.m > MAX_M || a.low_rank != 256) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ alignas(16) int8_t s_lo_q8[MAX_M][256];
    __shared__ float s_lo_dx[MAX_M][8];
    __shared__ float s_mix[MAX_M][32];

    const float* lo_in = (const float*)a.sub_in;
    if constexpr (EXACT_M || MAX_M <= 4) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            if (EXACT_M || p < a.m) {
                float v = lf_bf(lf_tobf(lf_silu(lo_in[(int64_t)p * a.stride + tid] * a.inv_hc)));
                float amax = lf_warp_max(fabsf(v));
                float d = amax / 127.f;
                float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
                int q = max(-127, min(127, __float2int_rn(v * inv)));
                s_lo_q8[p][tid] = (int8_t)q;
                if (lane == 0) s_lo_dx[p][wid] = d;
            }
        }
    } else {
        for (int p = 0; p < a.m; ++p) {
            float v = lf_bf(lf_tobf(lf_silu(lo_in[(int64_t)p * a.stride + tid] * a.inv_hc)));
            float amax = lf_warp_max(fabsf(v));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(v * inv)));
            s_lo_q8[p][tid] = (int8_t)q;
            if (lane == 0) s_lo_dx[p][wid] = d;
        }
    }
    __syncthreads();

    int grp = tid >> 3;      // 0..31 -> output column within 32-col CTA tile
    int glane = tid & 7;     // 0..7  -> 32-element sub-block `[glane * 32 .. +31]` of 256-elem Q6_K superblock
    int col = (int)blockIdx.x * 32 + grp;
    int half128 = glane >> 2;
    int q_grp = glane & 3;
    int nib_sh = (q_grp >> 1) * 4;
    int qh_sh = q_grp * 2;

    const uint8_t* w_codes = (const uint8_t*)a.tokens;
    const uint8_t* w_params = (const uint8_t*)a.embed_w;
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;

    float mix[MAX_M];
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) mix[p] = 0.f;

    for (int s = 0; s < a.hc; ++s) {
        int row = s * a.n_embd + col;
        const uint8_t* bc = w_codes + (int64_t)row * 192;
        const uint8_t* pp = w_params + (int64_t)row * 18;
        const uint8_t* qlp = bc + half128 * 64 + (q_grp & 1) * 32;
        const uint8_t* qhp = bc + 128 + half128 * 32;
        float d = qsc_f16_ua(pp + 16) * tsc;
        float d0 = d * (float)(int8_t)pp[glane * 2 + 0];
        float d1 = d * (float)(int8_t)pp[glane * 2 + 1];

        uint4 ql0 = __ldg((const uint4*)(qlp + 0));
        uint4 qh0 = __ldg((const uint4*)(qhp + 0));
        uint32_t w00 = qsc_sub32_4(((ql0.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.x >> qh_sh) & 0x03030303u) << 4));
        uint32_t w01 = qsc_sub32_4(((ql0.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.y >> qh_sh) & 0x03030303u) << 4));
        uint32_t w02 = qsc_sub32_4(((ql0.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.z >> qh_sh) & 0x03030303u) << 4));
        uint32_t w03 = qsc_sub32_4(((ql0.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.w >> qh_sh) & 0x03030303u) << 4));

        uint4 ql1 = __ldg((const uint4*)(qlp + 16));
        uint4 qh1 = __ldg((const uint4*)(qhp + 16));
        uint32_t w10 = qsc_sub32_4(((ql1.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.x >> qh_sh) & 0x03030303u) << 4));
        uint32_t w11 = qsc_sub32_4(((ql1.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.y >> qh_sh) & 0x03030303u) << 4));
        uint32_t w12 = qsc_sub32_4(((ql1.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.z >> qh_sh) & 0x03030303u) << 4));
        uint32_t w13 = qsc_sub32_4(((ql1.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.w >> qh_sh) & 0x03030303u) << 4));

        if constexpr (EXACT_M || MAX_M <= 4) {
#pragma unroll
            for (int p = 0; p < MAX_M; ++p) {
                if (EXACT_M || p < a.m) {
                    int4 x0 = ((const int4*)s_lo_q8[p])[glane * 2 + 0];
                    int4 x1 = ((const int4*)s_lo_q8[p])[glane * 2 + 1];
                    int id0 = __dp4a((int)w00, x0.x, __dp4a((int)w01, x0.y, __dp4a((int)w02, x0.z, __dp4a((int)w03, x0.w, 0))));
                    int id1 = __dp4a((int)w10, x1.x, __dp4a((int)w11, x1.y, __dp4a((int)w12, x1.z, __dp4a((int)w13, x1.w, 0))));
                    float g = s_lo_dx[p][glane] * fmaf(d0, (float)id0, d1 * (float)id1);
                    g += __shfl_xor_sync(0xffffffffu, g, 4);
                    g += __shfl_xor_sync(0xffffffffu, g, 2);
                    g += __shfl_xor_sync(0xffffffffu, g, 1);
                    if (glane == 0) {
                        float xv = a.res_hc[((int64_t)p * a.hc + s) * a.n_embd + col];
                        mix[p] = fmaf(xv, lf_sigmoid(g), mix[p]);
                    }
                }
            }
        } else {
            for (int p = 0; p < a.m; ++p) {
                int4 x0 = ((const int4*)s_lo_q8[p])[glane * 2 + 0];
                int4 x1 = ((const int4*)s_lo_q8[p])[glane * 2 + 1];
                int id0 = __dp4a((int)w00, x0.x, __dp4a((int)w01, x0.y, __dp4a((int)w02, x0.z, __dp4a((int)w03, x0.w, 0))));
                int id1 = __dp4a((int)w10, x1.x, __dp4a((int)w11, x1.y, __dp4a((int)w12, x1.z, __dp4a((int)w13, x1.w, 0))));
                float g = s_lo_dx[p][glane] * fmaf(d0, (float)id0, d1 * (float)id1);
                g += __shfl_xor_sync(0xffffffffu, g, 4);
                g += __shfl_xor_sync(0xffffffffu, g, 2);
                g += __shfl_xor_sync(0xffffffffu, g, 1);
                if (glane == 0) {
                    float xv = a.res_hc[((int64_t)p * a.hc + s) * a.n_embd + col];
                    mix[p] = fmaf(xv, lf_sigmoid(g), mix[p]);
                }
            }
        }
    }

    if (glane == 0) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            if (EXACT_M || p < a.m) {
                s_mix[p][grp] = mix[p] * a.inv_hc;
            }
        }
    }
    __syncthreads();

    for (int p = wid; p < (EXACT_M ? MAX_M : a.m); p += 8) {
        float y = s_mix[p][lane];
        int64_t out_off = (int64_t)p * a.n_embd;
        if (a.out_f32) a.out_f32[out_off + (int64_t)blockIdx.x * 32 + lane] = y;
        q4_warp_store_bf16_q8(
            y,
            out_off + (int64_t)blockIdx.x * 32,
            (int64_t)p * (a.n_embd >> 4) + (int64_t)blockIdx.x * 2,
            a.out_bf16,
            a.out_q8,
            a.out_ds
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q6k_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q6k_impl<1, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q6k_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q6k_impl<2, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q6k_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q6k_impl<3, true>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q6k_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q6k_impl<4, false>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q6k_m8(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q6k_impl<8, false>(a); }
// Exact-M8 TP1 geometry: E=2048, HC=4, LR=256, grid 64 x block 256.
// Other batch widths retain the dynamic-loop implementation above.
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q6k_m8_exact(const __grid_constant__ Q4HcArgs a) {
    if (a.m != 8) return;
    q4_hc_up_mix_q6k_impl<8, true>(a);
}
extern "C" __global__ __launch_bounds__(256, 2) void q4_hc_up_mix_q6k_m16(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q6k_impl<16, false>(a); }

// R3-1B: 4-stream fully unrolled `__ldcs` HC up-projection + mix + Q8_1_16 (`grid = [n_embd/32, 1, 1], block = [256, 1, 1]`).
// Issues ALL 4 streams (8x uint4 = 128B/thread = 2.1 MB GPU-wide!) + scales in flight simultaneously BEFORE dp4a,
// overlapping the full DRAM latency of all 4 streams into ONE burst! Uses 1-block/SM register budget cleanly.
template <int MAX_M>
LF_DEV void q4_hc_up_mix_q8_u4_impl(const Q4HcArgs& a) {
    if (a.m != MAX_M || a.low_rank != 256 || a.hc != 4) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ alignas(16) int8_t s_lo_q8[MAX_M][256];
    __shared__ float s_lo_dx[MAX_M][8];
    __shared__ float s_mix[MAX_M][32];

    const float* lo_in = (const float*)a.sub_in;
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) {
        float v = lf_silu(lo_in[(int64_t)p * a.stride + tid] * a.inv_hc);
        float amax = lf_warp_max(fabsf(v));
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        s_lo_q8[p][tid] = (int8_t)q;
        if (lane == 0) s_lo_dx[p][wid] = d;
    }

    int grp = tid >> 3;      // 0..31
    int glane = tid & 7;     // 0..7
    int col = (int)blockIdx.x * 32 + grp;
    int b_lo = glane >> 1;   // 0..3
    int b_hi = 4 + b_lo;     // 4..7

    const uint8_t* w_codes = (const uint8_t*)a.tokens;
    const uint16_t* w_params16 = (const uint16_t*)a.embed_w;
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;

    // Issue ALL 4 streams of streaming weight loads BEFORE __syncthreads so DRAM latency hides behind SMEM quant + barrier!
    const uint8_t* rc0 = w_codes + (int64_t)(0 * a.n_embd + col) * 256;
    const uint8_t* rc1 = w_codes + (int64_t)(1 * a.n_embd + col) * 256;
    const uint8_t* rc2 = w_codes + (int64_t)(2 * a.n_embd + col) * 256;
    const uint8_t* rc3 = w_codes + (int64_t)(3 * a.n_embd + col) * 256;
    const uint16_t* rp0 = w_params16 + (int64_t)(0 * a.n_embd + col) * 8;
    const uint16_t* rp1 = w_params16 + (int64_t)(1 * a.n_embd + col) * 8;
    const uint16_t* rp2 = w_params16 + (int64_t)(2 * a.n_embd + col) * 8;
    const uint16_t* rp3 = w_params16 + (int64_t)(3 * a.n_embd + col) * 8;

    uint4 w0a = __ldcs((const uint4*)(rc0 + glane * 16));
    uint4 w0b = __ldcs((const uint4*)(rc0 + 128 + glane * 16));
    uint4 w1a = __ldcs((const uint4*)(rc1 + glane * 16));
    uint4 w1b = __ldcs((const uint4*)(rc1 + 128 + glane * 16));
    uint4 w2a = __ldcs((const uint4*)(rc2 + glane * 16));
    uint4 w2b = __ldcs((const uint4*)(rc2 + 128 + glane * 16));
    uint4 w3a = __ldcs((const uint4*)(rc3 + glane * 16));
    uint4 w3b = __ldcs((const uint4*)(rc3 + 128 + glane * 16));

    uint16_t s0a = __ldcs(rp0 + b_lo), s0b = __ldcs(rp0 + b_hi);
    uint16_t s1a = __ldcs(rp1 + b_lo), s1b = __ldcs(rp1 + b_hi);
    uint16_t s2a = __ldcs(rp2 + b_lo), s2b = __ldcs(rp2 + b_hi);
    uint16_t s3a = __ldcs(rp3 + b_lo), s3b = __ldcs(rp3 + b_hi);

    __syncthreads();

    float d0a = __half2float(__ushort_as_half(s0a)) * tsc, d0b = __half2float(__ushort_as_half(s0b)) * tsc;
    float d1a = __half2float(__ushort_as_half(s1a)) * tsc, d1b = __half2float(__ushort_as_half(s1b)) * tsc;
    float d2a = __half2float(__ushort_as_half(s2a)) * tsc, d2b = __half2float(__ushort_as_half(s2b)) * tsc;
    float d3a = __half2float(__ushort_as_half(s3a)) * tsc, d3b = __half2float(__ushort_as_half(s3b)) * tsc;

#pragma unroll
    for (int p = 0; p < MAX_M; ++p) {
        int4 x0 = ((const int4*)s_lo_q8[p])[glane];
        int4 x1 = ((const int4*)s_lo_q8[p])[8 + glane];
        float dx_lo = s_lo_dx[p][b_lo];
        float dx_hi = s_lo_dx[p][b_hi];

        int id0a = __dp4a((int)w0a.x, x0.x, __dp4a((int)w0a.y, x0.y, __dp4a((int)w0a.z, x0.z, __dp4a((int)w0a.w, x0.w, 0))));
        int id0b = __dp4a((int)w0b.x, x1.x, __dp4a((int)w0b.y, x1.y, __dp4a((int)w0b.z, x1.z, __dp4a((int)w0b.w, x1.w, 0))));
        float g0 = fmaf(d0a * dx_lo, (float)id0a, d0b * dx_hi * (float)id0b);
        g0 += __shfl_xor_sync(0xffffffffu, g0, 4); g0 += __shfl_xor_sync(0xffffffffu, g0, 2); g0 += __shfl_xor_sync(0xffffffffu, g0, 1);

        int id1a = __dp4a((int)w1a.x, x0.x, __dp4a((int)w1a.y, x0.y, __dp4a((int)w1a.z, x0.z, __dp4a((int)w1a.w, x0.w, 0))));
        int id1b = __dp4a((int)w1b.x, x1.x, __dp4a((int)w1b.y, x1.y, __dp4a((int)w1b.z, x1.z, __dp4a((int)w1b.w, x1.w, 0))));
        float g1 = fmaf(d1a * dx_lo, (float)id1a, d1b * dx_hi * (float)id1b);
        g1 += __shfl_xor_sync(0xffffffffu, g1, 4); g1 += __shfl_xor_sync(0xffffffffu, g1, 2); g1 += __shfl_xor_sync(0xffffffffu, g1, 1);

        int id2a = __dp4a((int)w2a.x, x0.x, __dp4a((int)w2a.y, x0.y, __dp4a((int)w2a.z, x0.z, __dp4a((int)w2a.w, x0.w, 0))));
        int id2b = __dp4a((int)w2b.x, x1.x, __dp4a((int)w2b.y, x1.y, __dp4a((int)w2b.z, x1.z, __dp4a((int)w2b.w, x1.w, 0))));
        float g2 = fmaf(d2a * dx_lo, (float)id2a, d2b * dx_hi * (float)id2b);
        g2 += __shfl_xor_sync(0xffffffffu, g2, 4); g2 += __shfl_xor_sync(0xffffffffu, g2, 2); g2 += __shfl_xor_sync(0xffffffffu, g2, 1);

        int id3a = __dp4a((int)w3a.x, x0.x, __dp4a((int)w3a.y, x0.y, __dp4a((int)w3a.z, x0.z, __dp4a((int)w3a.w, x0.w, 0))));
        int id3b = __dp4a((int)w3b.x, x1.x, __dp4a((int)w3b.y, x1.y, __dp4a((int)w3b.z, x1.z, __dp4a((int)w3b.w, x1.w, 0))));
        float g3 = fmaf(d3a * dx_lo, (float)id3a, d3b * dx_hi * (float)id3b);
        g3 += __shfl_xor_sync(0xffffffffu, g3, 4); g3 += __shfl_xor_sync(0xffffffffu, g3, 2); g3 += __shfl_xor_sync(0xffffffffu, g3, 1);

        if (glane == 0) {
            const float* rh = a.res_hc + ((int64_t)p * 4) * a.n_embd + col;
            float mix = __ldg(rh + 0 * a.n_embd) * lf_sigmoid(g0);
            mix = fmaf(__ldg(rh + 1 * a.n_embd), lf_sigmoid(g1), mix);
            mix = fmaf(__ldg(rh + 2 * a.n_embd), lf_sigmoid(g2), mix);
            mix = fmaf(__ldg(rh + 3 * a.n_embd), lf_sigmoid(g3), mix);
            s_mix[p][grp] = mix * a.inv_hc;
        }
    }
    __syncthreads();

    if (wid < MAX_M) {
        int p = wid;
        float y = s_mix[p][lane];
        int64_t out_off = (int64_t)p * a.n_embd;
        if (a.out_f32) a.out_f32[out_off + (int64_t)blockIdx.x * 32 + lane] = y;
        q4_warp_store_bf16_q8(
            y,
            out_off + (int64_t)blockIdx.x * 32,
            (int64_t)p * (a.n_embd >> 4) + (int64_t)blockIdx.x * 2,
            a.out_bf16,
            a.out_q8,
            a.out_ds
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void q4_hc_up_mix_q8_u4_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_u4_impl<1>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void q4_hc_up_mix_q8_u4_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_u4_impl<2>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void q4_hc_up_mix_q8_u4_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_u4_impl<3>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void q4_hc_up_mix_q8_u4_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_u4_impl<4>(a); }

// 512-thread (`16` warps/CTA = 2x SM occupancy!) 4-stream-parallel `w_hc_up` for `low_rank == 256, hc == 4` (`Q8_0`):
// `32` output cols x `4` HC streams x `4` lanes/row (`4` `L2::256B` `uint4`s/lane = 256B exact!),
// pre-issuing all weight loads BEFORE `__syncthreads()` so GDDR6X latency hides behind `lo_in` SMEM quant!
// `grid = [n_embd / 32, 1, 1], block = [512, 1, 1]`.
template <int MAX_M, bool EXACT_M = true>
LF_DEV void q4_hc_up_mix_q8_lr256_512_impl(const Q4HcArgs& a) {
    __shared__ alignas(16) int8_t s_lo_q8[MAX_M][256];
    __shared__ float s_lo_dx[MAX_M][8];
    __shared__ float s_mix[MAX_M][4][32];

    lf_pdl_wait();
    if (a.m <= 0 || a.m > MAX_M || (EXACT_M && a.m != MAX_M) || a.low_rank != 256 || a.hc != 4) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float* lo_in = (const float*)a.sub_in;
    if (wid < 8) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            if (EXACT_M || p < a.m) {
                float v = lf_silu(lo_in[(int64_t)p * a.stride + tid] * a.inv_hc);
                float amax = lf_warp_max(fabsf(v));
                float d = amax / 127.f;
                float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
                int q = max(-127, min(127, __float2int_rn(v * inv)));
                s_lo_q8[p][tid] = (int8_t)q;
                if (lane == 0) s_lo_dx[p][wid] = d;
            }
        }
    }

    int row_loc = tid >> 2;   // 0..127 -> 4 streams x 32 cols
    int glane = tid & 3;      // 0..3   -> 4 lanes/row x 4 uint4s/lane = 256B exact!
    int s = row_loc >> 5;     // 0..3
    int c_loc = row_loc & 31; // 0..31
    int col = (int)blockIdx.x * 32 + c_loc;
    int row = s * a.n_embd + col;
    int b_off = glane >> 1;   // 0 or 1

    const uint8_t* rc = ((const uint8_t*)a.tokens) + (int64_t)row * 256;
    const uint16_t* rp16 = ((const uint16_t*)a.embed_w) + (int64_t)row * 8;
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;

    auto ld256 = [](const void* p) -> uint4 {
        uint4 v;
#if LF_ARCH >= 800
        asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = __ldcs((const uint4*)p);
#endif
        return v;
    };

    uint4 wv[4];
    uint16_t sc16[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        wv[k] = ld256(rc + k * 64 + glane * 16);
        sc16[k] = __ldcs(rp16 + k * 2 + b_off);
    }

    __syncthreads();

    float dw[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dw[k] = __half2float(__ushort_as_half(sc16[k])) * tsc;
    }

#pragma unroll
    for (int p = 0; p < MAX_M; ++p) {
        if (EXACT_M || p < a.m) {
            float g = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int4 xv = ((const int4*)s_lo_q8[p])[k * 4 + glane];
                int id = __dp4a((int)wv[k].x, xv.x, __dp4a((int)wv[k].y, xv.y, __dp4a((int)wv[k].z, xv.z, __dp4a((int)wv[k].w, xv.w, 0))));
                g = fmaf(dw[k] * s_lo_dx[p][k * 2 + b_off], (float)id, g);
            }
            g += __shfl_xor_sync(0xffffffffu, g, 2);
            g += __shfl_xor_sync(0xffffffffu, g, 1);
            if (glane == 0) {
                float xv = __ldg(a.res_hc + ((int64_t)p * 4 + s) * a.n_embd + col);
                s_mix[p][s][c_loc] = xv * lf_sigmoid(g);
            }
        }
    }
    __syncthreads();

    if (wid < a.m) {
        int p = wid;
        float y = (s_mix[p][0][lane] + s_mix[p][1][lane] + s_mix[p][2][lane] + s_mix[p][3][lane]) * a.inv_hc;
        int64_t out_off = (int64_t)p * a.n_embd;
        if (a.out_f32) a.out_f32[out_off + (int64_t)blockIdx.x * 32 + lane] = y;
        q4_warp_store_bf16_q8(
            y,
            out_off + (int64_t)blockIdx.x * 32,
            (int64_t)p * (a.n_embd >> 4) + (int64_t)blockIdx.x * 2,
            a.out_bf16,
            a.out_q8,
            a.out_ds
        );
    }
    lf_pdl_launch();
}

extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr256_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr256_512_impl<1, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr256_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr256_512_impl<2, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr256_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr256_512_impl<3, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr256_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr256_512_impl<4, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr256_m8(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr256_512_impl<8, false>(a); }

// Qwen3.8-Flash-Next (`low_rank == 320`, `hc == 4`): Fused `SiLU + Q8_1` + `w_hc_up [4 * n_embd, 320]` (Q8_0) + `gate_mix` + `d_cur` `BF16/Q8_1_16`.
// 512 threads/CTA = `32` output cols x `4` HC streams in parallel x `4` lanes/row (`5` `uint4`s/lane = 320B exact,
// 100% lane utilization, 5x GDDR6X MLP, 2x warp occupancy, 2 shuffles/row, 1-pass 10-warp `quant_lo`!).
// `grid = [n_embd / 32, 1, 1], block = [512, 1, 1]`.
template <int MAX_M, bool EXACT_M = false>
LF_DEV void q4_hc_up_mix_q8_lr320_impl(const Q4HcArgs& a) {
    if (a.m <= 0 || a.m > MAX_M || a.low_rank != 320 || a.hc != 4) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ alignas(16) int8_t s_lo_q8[MAX_M][320];
    __shared__ float s_lo_dx[MAX_M][10];
    __shared__ float s_mix[MAX_M][4][32];

    const float* lo_in = (const float*)a.sub_in;
    auto quant_lo = [&](int p) {
        if (wid < 10) {
            float v = lf_silu(lo_in[(int64_t)p * a.stride + tid] * a.inv_hc);
            float amax = lf_warp_max(fabsf(v));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(v * inv)));
            s_lo_q8[p][tid] = (int8_t)q;
            if (lane == 0) s_lo_dx[p][wid] = d;
        }
    };
    if constexpr (EXACT_M || MAX_M <= 4) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            if (EXACT_M || p < a.m) quant_lo(p);
        }
    } else {
        for (int p = 0; p < a.m; ++p) quant_lo(p);
    }
    __syncthreads();

    int row_loc = tid >> 2;   // 0..127 -> 4 streams x 32 cols
    int glane = tid & 3;      // 0..3   -> 4 lanes/row, 5 uint4s/lane = 320B exact!
    int s = row_loc >> 5;     // 0..3
    int c_loc = row_loc & 31; // 0..31
    int col = (int)blockIdx.x * 32 + c_loc;
    int row = s * a.n_embd + col;
    int b_off = glane >> 1;   // 0 or 1

    const uint8_t* rc = ((const uint8_t*)a.tokens) + (int64_t)row * 320;
    const uint16_t* rp16 = ((const uint16_t*)a.embed_w) + (int64_t)row * 10;
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;

    auto ld256 = [](const void* p) -> uint4 {
        uint4 v;
#if LF_ARCH >= 800
        asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = __ldcs((const uint4*)p);
#endif
        return v;
    };
    uint4 wv[5];
    float dw[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        wv[k] = ld256(rc + k * 64 + glane * 16);
        dw[k] = __half2float(__ushort_as_half(__ldcs(rp16 + k * 2 + b_off))) * tsc;
    }

    auto accum_p = [&](int p) {
        float g = 0.f;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            int4 xv = ((const int4*)s_lo_q8[p])[k * 4 + glane];
            int id = __dp4a((int)wv[k].x, xv.x, __dp4a((int)wv[k].y, xv.y, __dp4a((int)wv[k].z, xv.z, __dp4a((int)wv[k].w, xv.w, 0))));
            g = fmaf(dw[k] * s_lo_dx[p][k * 2 + b_off], (float)id, g);
        }
        g += __shfl_xor_sync(0xffffffffu, g, 2);
        g += __shfl_xor_sync(0xffffffffu, g, 1);
        if (glane == 0) {
            float xv = __ldg(a.res_hc + ((int64_t)p * 4 + s) * a.n_embd + col);
            s_mix[p][s][c_loc] = xv * lf_sigmoid(g);
        }
    };
    if constexpr (EXACT_M || MAX_M <= 4) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            if (EXACT_M || p < a.m) accum_p(p);
        }
    } else {
        for (int p = 0; p < a.m; ++p) accum_p(p);
    }
    __syncthreads();

    if (wid < a.m) {
        int p = wid;
        float y = (s_mix[p][0][lane] + s_mix[p][1][lane] + s_mix[p][2][lane] + s_mix[p][3][lane]) * a.inv_hc;
        int64_t out_off = (int64_t)p * a.n_embd;
        if (a.out_f32) a.out_f32[out_off + (int64_t)blockIdx.x * 32 + lane] = y;
        q4_warp_store_bf16_q8(
            y,
            out_off + (int64_t)blockIdx.x * 32,
            (int64_t)p * (a.n_embd >> 4) + (int64_t)blockIdx.x * 2,
            a.out_bf16,
            a.out_q8,
            a.out_ds
        );
    }
}

extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr320_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr320_impl<1, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr320_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr320_impl<2, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr320_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr320_impl<3, true>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr320_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr320_impl<4, false>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_hc_up_mix_q8_lr320_m8(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_q8_lr320_impl<8, false>(a); }

// R3-B1: 100% bit-exact Q5_K helper + fused HC kernels for `blk.40` (MTP draft block).
// Eliminates 42 unfused Q5_K HC launches/round in `blk.40` down to 14 fused launches!
LF_DEV void q4_scale_min_k4_u4(int j, uint4 hdr, uint8_t& sc, uint8_t& mn) {
    uint32_t b03 = hdr.y;
    uint32_t b47 = hdr.z;
    uint32_t b8b = hdr.w;
    if (j < 4) {
        sc = (uint8_t)((b03 >> (j * 8)) & 63u);
        mn = (uint8_t)((b47 >> (j * 8)) & 63u);
    } else {
        int k = j - 4;
        uint32_t lo = (b8b >> (k * 8)) & 0xFFu;
        uint32_t h0 = (b03 >> (k * 8)) & 0xC0u;
        uint32_t h1 = (b47 >> (k * 8)) & 0xC0u;
        sc = (uint8_t)((lo & 0xFu) | (h0 >> 2));
        mn = (uint8_t)((lo >> 4) | (h1 >> 2));
    }
}

// `grid = [stride (260), 1, 1], block = [256, 1, 1]` (`K % 256 == 0`).
template <bool IS_Q5K, int MAX_M>
LF_DEV void q4_hc_down_k_impl(const Q4HcArgs& a) {
    int row = (int)blockIdx.x;
    if (row >= a.stride || a.m != MAX_M) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int src_lane = lane & ~7;
    int K = a.n_embd;
    int n_blocks = K >> 8;
    int n_b32 = K >> 5;
    int k4 = K >> 2;
    int k16 = K >> 4;
    constexpr int CPB = IS_Q5K ? 160 : 128;

    const uint8_t* rc = ((const uint8_t*)a.tokens) + (int64_t)row * n_blocks * CPB;
    const uint8_t* rp = ((const uint8_t*)a.embed_w) + (int64_t)row * n_blocks * 16;
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;
    const int32_t* xq4 = (const int32_t*)a.out_q8;
    const float2* xds = (const float2*)a.out_ds;

    float acc[MAX_M];
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) acc[p] = 0.f;

    // `__shfl_sync(0xffffffffu, ...)` requires all 32 lanes of each warp to reach the shuffle,
    // but the trip count `n_b32 = K >> 5` is not a multiple of the 256 launch threads; round the
    // bound so every lane iterates and gate all loads/accumulation on `valid`.
    int n_b32_round = (n_b32 + 255) & ~255;
    for (int b32 = tid; b32 < n_b32_round; b32 += 256) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        int s0 = b32 * 2;
        bool valid = (b32 < n_b32);
        uint4 hdr = (valid && ib32 == 0) ? __ldg((const uint4*)(rp + (int64_t)blk * 16)) : make_uint4(0u, 0u, 0u, 0u);
        hdr.x = __shfl_sync(0xffffffffu, hdr.x, src_lane);
        hdr.y = __shfl_sync(0xffffffffu, hdr.y, src_lane);
        hdr.z = __shfl_sync(0xffffffffu, hdr.z, src_lane);
        hdr.w = __shfl_sync(0xffffffffu, hdr.w, src_lane);
        if (valid) {
        float d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
        float mn = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
        uint8_t sc6, mn6;
        q4_scale_min_k4_u4(ib32, hdr, sc6, mn6);
        float dl = d * (float)sc6 * tsc;
        float ml = mn * (float)mn6 * tsc;

        const uint8_t* bc = rc + (int64_t)blk * CPB;
        const uint8_t* qlp = bc + (IS_Q5K ? 32 : 0) + (ib32 >> 1) * 32;
        int sh = (ib32 & 1) * 4;
        uint4 ql0 = __ldg((const uint4*)(qlp + 0));
        uint32_t w0 = (ql0.x >> sh) & 0x0F0F0F0Fu;
        uint32_t w1 = (ql0.y >> sh) & 0x0F0F0F0Fu;
        uint32_t w2 = (ql0.z >> sh) & 0x0F0F0F0Fu;
        uint32_t w3 = (ql0.w >> sh) & 0x0F0F0F0Fu;
        if constexpr (IS_Q5K) {
            uint4 qh0 = __ldg((const uint4*)(bc + 0));
            w0 |= (((qh0.x >> ib32) & 0x01010101u) << 4);
            w1 |= (((qh0.y >> ib32) & 0x01010101u) << 4);
            w2 |= (((qh0.z >> ib32) & 0x01010101u) << 4);
            w3 |= (((qh0.w >> ib32) & 0x01010101u) << 4);
        }
        int id_lo[MAX_M];
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            int4 xlo = __ldg((const int4*)(xq4 + (int64_t)p * k4 + s0 * 4));
            id_lo[p] = __dp4a((int)w0, xlo.x, __dp4a((int)w1, xlo.y, __dp4a((int)w2, xlo.z, __dp4a((int)w3, xlo.w, 0))));
        }
        uint4 ql1 = __ldg((const uint4*)(qlp + 16));
        w0 = (ql1.x >> sh) & 0x0F0F0F0Fu;
        w1 = (ql1.y >> sh) & 0x0F0F0F0Fu;
        w2 = (ql1.z >> sh) & 0x0F0F0F0Fu;
        w3 = (ql1.w >> sh) & 0x0F0F0F0Fu;
        if constexpr (IS_Q5K) {
            uint4 qh1 = __ldg((const uint4*)(bc + 16));
            w0 |= (((qh1.x >> ib32) & 0x01010101u) << 4);
            w1 |= (((qh1.y >> ib32) & 0x01010101u) << 4);
            w2 |= (((qh1.z >> ib32) & 0x01010101u) << 4);
            w3 |= (((qh1.w >> ib32) & 0x01010101u) << 4);
        }
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            int4 xhi = __ldg((const int4*)(xq4 + (int64_t)p * k4 + s0 * 4 + 4));
            int idot = __dp4a((int)w0, xhi.x, __dp4a((int)w1, xhi.y, __dp4a((int)w2, xhi.z, __dp4a((int)w3, xhi.w, id_lo[p]))));
            float2 ds0 = __ldg(xds + (int64_t)p * k16 + s0);
            float2 ds1 = __ldg(xds + (int64_t)p * k16 + s0 + 1);
            acc[p] += (dl * ds0.x) * (float)idot - ml * (ds0.y + ds1.y);
        }
        }
    }

    __shared__ float s_red[MAX_M][8];
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) {
        float ws = lf_warp_sum(acc[p]);
        if (lane == 0) s_red[p][wid] = ws;
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            float v = s_red[p][lane];
            v += __shfl_xor_sync(0x000000ffu, v, 4);
            v += __shfl_xor_sync(0x000000ffu, v, 2);
            v += __shfl_xor_sync(0x000000ffu, v, 1);
            if (lane == 0) {
                a.out_f32[(int64_t)p * a.stride + row] = v;
                if ((a.flags & 1) != 0 && row >= a.low_rank && (row - a.low_rank) < a.hc) {
                    a.inject_w[(int64_t)p * a.hc + (row - a.low_rank)] = 2.f * lf_sigmoid(v * a.inv_hc);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q5k_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_down_k_impl<true, 1>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q5k_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_down_k_impl<true, 2>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void q4_hc_down_q5k_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_down_k_impl<true, 3>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q5k_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_down_k_impl<true, 4>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q4k_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_down_k_impl<false, 1>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q4k_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_down_k_impl<false, 2>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q4k_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_down_k_impl<false, 3>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_down_q4k_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_down_k_impl<false, 4>(a); }

// `grid = [n_embd / 32, 1, 1], block = [256, 1, 1]` (`low_rank == 256`, `n_embd % 32 == 0`).
template <bool IS_Q5K, int MAX_M>
LF_DEV void q4_hc_up_mix_k_impl(const Q4HcArgs& a) {
    if (a.m != MAX_M || a.low_rank != 256) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    constexpr int CPB = IS_Q5K ? 160 : 128;

    __shared__ alignas(16) int8_t s_lo_q8[MAX_M][256];
    __shared__ float2 s_lo_ds[MAX_M][16];
    __shared__ float s_mix[MAX_M][32];

    const float* lo_in = (const float*)a.sub_in;
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) {
        float v = lf_silu(lo_in[(int64_t)p * a.stride + tid] * a.inv_hc);
        float amax = lf_warp_max(fabsf(v));
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        s_lo_q8[p][tid] = (int8_t)q;
        int s16 = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, off);
        if (lane == 0) s_lo_ds[p][wid * 2] = make_float2(d, d * (float)s16);
        else if (lane == 16) s_lo_ds[p][wid * 2 + 1] = make_float2(d, d * (float)s16);
    }
    __syncthreads();

    int grp = tid >> 3;      // 0..31 -> output column
    int glane = tid & 7;     // 0..7  -> ib32 of the single 256-elem Q4_K/Q5_K superblock!
    int col = (int)blockIdx.x * 32 + grp;
    int src_lane = lane & ~7;
    int sh = (glane & 1) * 4;

    const uint8_t* w_codes = (const uint8_t*)a.tokens;
    const uint8_t* w_params = (const uint8_t*)a.embed_w;
    float tsc = a.norm_w ? __ldg(a.norm_w) : 1.f;

    float mix[MAX_M];
#pragma unroll
    for (int p = 0; p < MAX_M; ++p) mix[p] = 0.f;

    for (int s = 0; s < a.hc; ++s) {
        int row = s * a.n_embd + col;
        const uint8_t* bc = w_codes + (int64_t)row * CPB;
        const uint8_t* rp = w_params + (int64_t)row * 16;
        uint4 hdr = (glane == 0) ? __ldg((const uint4*)rp) : make_uint4(0u, 0u, 0u, 0u);
        hdr.x = __shfl_sync(0xffffffffu, hdr.x, src_lane);
        hdr.y = __shfl_sync(0xffffffffu, hdr.y, src_lane);
        hdr.z = __shfl_sync(0xffffffffu, hdr.z, src_lane);
        hdr.w = __shfl_sync(0xffffffffu, hdr.w, src_lane);
        float d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
        float mn = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
        uint8_t sc6, mn6;
        q4_scale_min_k4_u4(glane, hdr, sc6, mn6);
        float dl = d * (float)sc6 * tsc;
        float ml = mn * (float)mn6 * tsc;

        const uint8_t* qlp = bc + (IS_Q5K ? 32 : 0) + (glane >> 1) * 32;
        uint4 ql0 = __ldg((const uint4*)(qlp + 0));
        uint32_t w0 = (ql0.x >> sh) & 0x0F0F0F0Fu;
        uint32_t w1 = (ql0.y >> sh) & 0x0F0F0F0Fu;
        uint32_t w2 = (ql0.z >> sh) & 0x0F0F0F0Fu;
        uint32_t w3 = (ql0.w >> sh) & 0x0F0F0F0Fu;
        if constexpr (IS_Q5K) {
            uint4 qh0 = __ldg((const uint4*)(bc + 0));
            w0 |= (((qh0.x >> glane) & 0x01010101u) << 4);
            w1 |= (((qh0.y >> glane) & 0x01010101u) << 4);
            w2 |= (((qh0.z >> glane) & 0x01010101u) << 4);
            w3 |= (((qh0.w >> glane) & 0x01010101u) << 4);
        }
        int id_lo[MAX_M];
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            int4 xlo = ((const int4*)s_lo_q8[p])[glane * 2];
            id_lo[p] = __dp4a((int)w0, xlo.x, __dp4a((int)w1, xlo.y, __dp4a((int)w2, xlo.z, __dp4a((int)w3, xlo.w, 0))));
        }
        uint4 ql1 = __ldg((const uint4*)(qlp + 16));
        w0 = (ql1.x >> sh) & 0x0F0F0F0Fu;
        w1 = (ql1.y >> sh) & 0x0F0F0F0Fu;
        w2 = (ql1.z >> sh) & 0x0F0F0F0Fu;
        w3 = (ql1.w >> sh) & 0x0F0F0F0Fu;
        if constexpr (IS_Q5K) {
            uint4 qh1 = __ldg((const uint4*)(bc + 16));
            w0 |= (((qh1.x >> glane) & 0x01010101u) << 4);
            w1 |= (((qh1.y >> glane) & 0x01010101u) << 4);
            w2 |= (((qh1.z >> glane) & 0x01010101u) << 4);
            w3 |= (((qh1.w >> glane) & 0x01010101u) << 4);
        }
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) {
            int4 xhi = ((const int4*)s_lo_q8[p])[glane * 2 + 1];
            int idot = __dp4a((int)w0, xhi.x, __dp4a((int)w1, xhi.y, __dp4a((int)w2, xhi.z, __dp4a((int)w3, xhi.w, id_lo[p]))));
            float2 ds0 = s_lo_ds[p][glane * 2];
            float2 ds1 = s_lo_ds[p][glane * 2 + 1];
            float g = (dl * ds0.x) * (float)idot - ml * (ds0.y + ds1.y);
            g += __shfl_xor_sync(0xffffffffu, g, 4);
            g += __shfl_xor_sync(0xffffffffu, g, 2);
            g += __shfl_xor_sync(0xffffffffu, g, 1);
            if (glane == 0) {
                float xv = __ldg(a.res_hc + ((int64_t)p * a.hc + s) * a.n_embd + col);
                mix[p] = fmaf(xv, lf_sigmoid(g), mix[p]);
            }
        }
    }

    if (glane == 0) {
#pragma unroll
        for (int p = 0; p < MAX_M; ++p) s_mix[p][grp] = mix[p] * a.inv_hc;
    }
    __syncthreads();

    if (wid < MAX_M) {
        int p = wid;
        float y = s_mix[p][lane];
        int64_t out_off = (int64_t)p * a.n_embd;
        if (a.out_f32) a.out_f32[out_off + (int64_t)blockIdx.x * 32 + lane] = y;
        q4_warp_store_bf16_q8(
            y,
            out_off + (int64_t)blockIdx.x * 32,
            (int64_t)p * (a.n_embd >> 4) + (int64_t)blockIdx.x * 2,
            a.out_bf16,
            a.out_q8,
            a.out_ds
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q5k_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_k_impl<true, 1>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q5k_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_k_impl<true, 2>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q5k_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_k_impl<true, 3>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q5k_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_k_impl<true, 4>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q4k_m1(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_k_impl<false, 1>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q4k_m2(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_k_impl<false, 2>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q4k_m3(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_k_impl<false, 3>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void q4_hc_up_mix_q4k_m4(const __grid_constant__ Q4HcArgs a) { q4_hc_up_mix_k_impl<false, 4>(a); }

// R2-2 + Qwen3.8-Flash-Next: Vectorized `(n_embd/4)`-thread `float4` + `uint2` + 8-lane subwarp `int32` Q8_1_16 HC combine+norm
// (`(n_embd & 127) == 0 && n_embd <= 4096`, e.g. `2048` @ 512t, `2560` @ 640t!).
// Zero loops, 4x fewer memory ops, 7x fewer warp shuffles, 100% bit-exact with `q4_hc_combine_norm_q8`!
// `grid = [hc, M, 1], block = [n_embd / 4, 1, 1]`.
extern "C" __global__ __launch_bounds__(640, 2) void q4_hc_combine_norm_q8_v4(const __grid_constant__ Q4HcArgs a) {
    __shared__ float s_red[32];
    lf_pdl_wait();
    int s = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int n4 = a.n_embd >> 2;
    if (s >= a.hc || m >= a.m || (a.n_embd & 127) != 0 || a.n_embd <= 0 || a.n_embd > 4096 || (int)blockDim.x != n4) {
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = n4 >> 5;
    int n_sub16 = a.n_embd >> 4;
    int64_t base4 = ((int64_t)m * a.hc + s) * n4 + tid;
    float iw = a.inject_w[(int64_t)m * a.hc + s];
    bool sub_bf16 = (a.flags & 1) != 0;

    float s0, s1, s2, s3;
    if (sub_bf16) {
        uint2 sv2 = __ldg(((const uint2*)a.sub_in) + (int64_t)m * n4 + tid);
        s0 = lf_bf(__ushort_as_bfloat16((uint16_t)(sv2.x & 0xFFFFu)));
        s1 = lf_bf(__ushort_as_bfloat16((uint16_t)(sv2.x >> 16)));
        s2 = lf_bf(__ushort_as_bfloat16((uint16_t)(sv2.y & 0xFFFFu)));
        s3 = lf_bf(__ushort_as_bfloat16((uint16_t)(sv2.y >> 16)));
    } else {
        float4 sf = __ldg(((const float4*)a.sub_in) + (int64_t)m * n4 + tid);
        s0 = sf.x; s1 = sf.y; s2 = sf.z; s3 = sf.w;
    }

    float4 rv = ((const float4*)a.res_hc)[base4];
    rv.x = fmaf(s0, iw, rv.x);
    rv.y = fmaf(s1, iw, rv.y);
    rv.z = fmaf(s2, iw, rv.z);
    rv.w = fmaf(s3, iw, rv.w);
    ((float4*)a.res_hc)[base4] = rv;

    float ss = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, rv.w * rv.w)));
    ss = lf_warp_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    float tot = lf_warp_sum((lane < n_warps) ? s_red[lane] : 0.f);
    float sc = rsqrtf(tot / (float)a.n_embd + a.eps);

    float4 nw = __ldg(((const float4*)a.norm_w) + (int64_t)s * n4 + tid);
    float4 y = make_float4(rv.x * sc * nw.x, rv.y * sc * nw.y, rv.z * sc * nw.z, rv.w * sc * nw.w);

    bf16_t b0 = lf_tobf(y.x), b1 = lf_tobf(y.y), b2 = lf_tobf(y.z), b3 = lf_tobf(y.w);
    uint2 bo = make_uint2(
        (uint32_t)__bfloat16_as_ushort(b0) | ((uint32_t)__bfloat16_as_ushort(b1) << 16),
        (uint32_t)__bfloat16_as_ushort(b2) | ((uint32_t)__bfloat16_as_ushort(b3) << 16)
    );
    if (a.out_f32) {
        if ((a.flags & 2) != 0) ((uint2*)a.out_f32)[base4] = bo;
        else                    ((float4*)a.out_f32)[base4] = y;
    }
    if (a.out_bf16) {
        ((uint2*)a.out_bf16)[base4] = bo;
    }
    if (!a.out_q8 || !a.out_ds) { lf_pdl_launch(); return; }

    float v0 = lf_bf(b0), v1 = lf_bf(b1), v2 = lf_bf(b2), v3 = lf_bf(b3);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    uint32_t qpack = ((uint32_t)(uint8_t)(int8_t)q0)
                   | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                   | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                   | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
    ((uint32_t*)a.out_q8)[base4] = qpack;

    int s16 = q0 + q1 + q2 + q3;
    s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
    s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
    if ((lane & 3) == 0) {
        a.out_ds[((int64_t)m * a.hc + s) * n_sub16 + (tid >> 2)] = make_float2(d, d * (float)s16);
    }
    lf_pdl_launch();
}

// Fused HC combine (`res_hc += sub_in * inject_w`) + next `q4_hc_norm_q8` (`flags & 1`: `sub_in` is `bf16_t*`).
// `grid = [hc, M, 1], block = [256, 1, 1]`.
LF_KERNEL(q4_hc_combine_norm_q8, Q4HcArgs) {
    __shared__ float s_red[8];
    lf_pdl_wait();
    int s = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (s >= a.hc || m >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.n_embd;
    int64_t base = ((int64_t)m * a.hc + s) * n;
    int64_t sbase = (int64_t)m * n;
    int64_t wbase = (int64_t)s * n;
    float iw = a.inject_w[(int64_t)m * a.hc + s];
    bool sub_bf16 = (a.flags & 1) != 0;

    float ss = 0.f;
    if (n == 2048) {
        float v_reg[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int i = tid + k * 256;
            float sv = sub_bf16
                ? lf_bf(((const bf16_t*)a.sub_in)[sbase + i])
                : ((const float*)a.sub_in)[sbase + i];
            float v = a.res_hc[base + i] + sv * iw;
            a.res_hc[base + i] = v;
            v_reg[k] = v;
            ss = fmaf(v, v, ss);
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        float tot = (lane < 8) ? s_red[lane] : 0.f;
        tot = lf_warp_sum(tot);
        float sc = rsqrtf(tot / 2048.f + a.eps);

        int64_t ds_base = ((int64_t)m * a.hc + s) * 128;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int b32 = wid + k * 8;
            int i = b32 * 32 + lane;
            float y = v_reg[k] * sc * a.norm_w[wbase + i];
            if (a.out_f32) a.out_f32[base + i] = y;
            q4_warp_store_bf16_q8(y, base + b32 * 32, ds_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        }
        return;
    }
    for (int i = tid; i < n; i += 256) {
        float sv = sub_bf16
            ? lf_bf(((const bf16_t*)a.sub_in)[sbase + i])
            : ((const float*)a.sub_in)[sbase + i];
        float v = a.res_hc[base + i] + sv * iw;
        a.res_hc[base + i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = lf_warp_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    float tot = (lane < 8) ? s_red[lane] : 0.f;
    tot = lf_warp_sum(tot);
    float sc = rsqrtf(tot / (float)n + a.eps);

    int n_blk32 = n >> 5;
    int64_t ds_base = ((int64_t)m * a.hc + s) * (n >> 4);
    for (int b32 = wid; b32 < n_blk32; b32 += 8) {
        int i = b32 * 32 + lane;
        float y = a.res_hc[base + i] * sc * a.norm_w[wbase + i];
        if (a.out_f32) a.out_f32[base + i] = y;
        q4_warp_store_bf16_q8(y, base - lane + i, ds_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// MTP input prep (`blk.40 nextn`): `RMSNorm(tok_emb, enorm) || RMSNorm(res_hc[s], hnorm[s])` -> `[M * hc, 2 * n_embd]` BF16 + `Q8_1_16`.
// - `flags & 2 == 0` (`M = 1` legacy): `sub_in` = `const float*` (or `const bf16_t*` when `flags & 1`) `tok_emb [n_embd]`,
//   `res_hc` = `const float* [hc, n_embd]`.
// - `flags & 2 != 0` (batched `grid = [hc, M, 1]`): reads `tok_emb` directly from `embed_w[tokens[mi]]` and `h_in` from
//   `sub_in [hc, n_embd]` when `mi == 0` or `res_hc[(mi - 1) * hc + s]` when `mi >= 1`!
// `norm_w` = `[enorm(n_embd) | hnorm(hc * n_embd)]`.
LF_KERNEL(q4_mtp_prep_q8, Q4HcArgs) {
    __shared__ float s_re[8];
    __shared__ float s_rh[8];
    int s = (int)blockIdx.x;
    int mi = (int)blockIdx.y;
    int m_tot = (a.m > 0) ? a.m : 1;
    if (s >= a.hc || mi >= m_tot) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.n_embd;
    int64_t sbase = (int64_t)s * n;
    bool batched = (a.flags & 2) != 0;
    bool emb_bf16 = batched || ((a.flags & 1) != 0);
    const bf16_t* emb_bf_row = batched
        ? (a.embed_w + (int64_t)a.tokens[mi] * n)
        : (const bf16_t*)a.sub_in;
    const float* emb_f_row = (const float*)a.sub_in;
    const float* h_row = batched
        ? ((mi == 0) ? (((const float*)a.sub_in) + sbase) : (a.res_hc + ((int64_t)(mi - 1) * a.hc + s) * n))
        : (a.res_hc + sbase);

    float sse = 0.f, ssh = 0.f;
    for (int i = tid; i < n; i += 256) {
        float ev = emb_bf16 ? lf_bf(emb_bf_row[i]) : emb_f_row[i];
        float hv = h_row[i];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    sse = lf_warp_sum(sse);
    ssh = lf_warp_sum(ssh);
    if (lane == 0) { s_re[wid] = sse; s_rh[wid] = ssh; }
    __syncthreads();
    float te = (lane < 8) ? s_re[lane] : 0.f;
    float th = (lane < 8) ? s_rh[lane] : 0.f;
    float sce = rsqrtf(lf_warp_sum(te) / (float)n + a.eps);
    float sch = rsqrtf(lf_warp_sum(th) / (float)n + a.eps);

    int n_blk32 = n >> 5;
    int64_t row_idx = (int64_t)mi * a.hc + s;
    int64_t out_row_base = row_idx * (2 * n);
    int64_t ds_row_base = row_idx * (n >> 3);
    for (int b32 = wid; b32 < n_blk32; b32 += 8) {
        int i = b32 * 32 + lane;
        float ev = emb_bf16 ? lf_bf(emb_bf_row[i]) : emb_f_row[i];
        float ye = ev * sce * a.norm_w[i];
        float yh = h_row[i] * sch * a.norm_w[n + sbase + i];
        q4_warp_store_bf16_q8(ye, out_row_base + b32 * 32, ds_row_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        q4_warp_store_bf16_q8(yh, out_row_base + n + b32 * 32, ds_row_base + (n >> 4) + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
}

// Batched MTP `enorm(tok_emb[m]) || hnorm(h_prev[m])` -> `[m * hc, 2 * n]` BF16 + `Q8_1_16` (E4).
// `grid = [hc, M, 1], block = [256, 1, 1]`.
// For `mi == 0`, reads `h_prev` from `inject_w` (`h_first [hc, n]`); for `mi > 0`, reads `res_hc[(mi - 1) * hc * n]`.
LF_KERNEL(q4_mtp_prep_q8_batch, Q4HcArgs) {
    __shared__ float s_re[8];
    __shared__ float s_rh[8];
    int s = (int)blockIdx.x;
    int mi = (int)blockIdx.y;
    if (s >= a.hc || mi >= a.m) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.n_embd;
    int64_t sbase = (int64_t)s * n;
    const float* emb_p = ((const float*)a.sub_in) + (int64_t)mi * n;
    const float* h_p = (mi == 0)
        ? (a.inject_w + sbase)
        : (a.res_hc + ((int64_t)(mi - 1) * a.hc + s) * n);

    float sse = 0.f, ssh = 0.f;
    for (int i = tid; i < n; i += 256) {
        float ev = emb_p[i];
        float hv = h_p[i];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    sse = lf_warp_sum(sse);
    ssh = lf_warp_sum(ssh);
    if (lane == 0) { s_re[wid] = sse; s_rh[wid] = ssh; }
    __syncthreads();
    float te = (lane < 8) ? s_re[lane] : 0.f;
    float th = (lane < 8) ? s_rh[lane] : 0.f;
    float sce = rsqrtf(lf_warp_sum(te) / (float)n + a.eps);
    float sch = rsqrtf(lf_warp_sum(th) / (float)n + a.eps);

    int n_blk32 = n >> 5;
    int64_t row_idx = (int64_t)mi * a.hc + s;
    int64_t out_row_base = row_idx * (2 * n);
    int64_t ds_row_base = row_idx * (n >> 3);
    for (int b32 = wid; b32 < n_blk32; b32 += 8) {
        int i = b32 * 32 + lane;
        float ye = emb_p[i] * sce * a.norm_w[i];
        float yh = h_p[i] * sch * a.norm_w[n + sbase + i];
        q4_warp_store_bf16_q8(ye, out_row_base + b32 * 32, ds_row_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        q4_warp_store_bf16_q8(yh, out_row_base + n + b32 * 32, ds_row_base + (n >> 4) + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
}

// ============================================================================
// 2. Layer-1 PLE (`VramSharded` Gather + Signed-Sqrt Gate + Dilated Conv)
// ============================================================================

// On-GPU dequantize-gather for `PleStore::VramSharded`:
// `grid = [M, 1, 1], block = [256, 1, 1]`.
// Gathers `local_heads` rows (`head_dim` elems each, `local_emb_dim = local_heads * head_dim`, `local_emb_dim % 32 == 0`)
// from device-resident `(ple_codes, ple_params)` (any canonical `.qsc` format!) into `out_bf16` + `Q8_1_16` `(out_q8, out_ds)`.
LF_KERNEL(q4_ple_gather_vram, Q4QscPleArgs) {
    int m = (int)blockIdx.x;
    if (m >= a.m || a.local_heads <= 0 || a.head_dim <= 0) return;

    int fmt = a.fmt_and_flags & 0xFFFF;
    int hd = a.head_dim;
    int local_dim = a.local_heads * hd;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int be, cpb, ppb;
    qsc_fmt_geom(fmt, be, cpb, ppb);
    bool is_scalar = (fmt == QSC_FMT_F32 || fmt == QSC_FMT_F16 || fmt == QSC_FMT_BF16);
    int n_blocks = hd / be;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;

    int n_blk32 = local_dim >> 5;
    int64_t out_base = (int64_t)m * local_dim;
    int64_t ds_base = (int64_t)m * (local_dim >> 4);

    for (int b32 = wid; b32 < n_blk32; b32 += 8) {
        int col_in_emb = b32 * 32 + lane;
        int h_idx = col_in_emb / hd;
        int c_in_head = col_in_emb - h_idx * hd;
        int local_row = a.row_indices[(int64_t)m * a.local_heads + h_idx] - a.row_offset;

        float val = 0.f;
        const uint8_t* rc = a.ple_codes + (int64_t)local_row * rc_stride;
        if (is_scalar) {
            val = qsc_read_scalar_elem(fmt, rc, c_in_head, a.scale);
        } else {
            const uint8_t* rp = (ppb > 0) ? (a.ple_params + (int64_t)local_row * rp_stride) : nullptr;
            int s16 = c_in_head >> 4;
            int in16 = c_in_head & 15;
            uint32_t q4[4];
            float d_16, m_16;
            qsc_unpack_sub16_s8(fmt, rc, rp, s16, a.scale, q4, d_16, m_16);
            uint32_t w = q4[in16 >> 2];
            int8_t qv = (int8_t)((w >> (8 * (in16 & 3))) & 0xFFu);
            val = (float)qv * d_16 - m_16;
        }
        q4_warp_store_bf16_q8(val, out_base + b32 * 32, ds_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
}

// PLE grouped RMSNorms + signed-sqrt gate + broadcast gated value + conv RMSNorm.
// `fmt_and_flags & 0x10000`: `ple_key` / `ple_val` are `bf16_t*` (`TP=2` post-AllReduce) else `float*` (`TP=1`).
// `grid = [hc, M, 1], block = [256, 1, 1]`.
LF_KERNEL(q4_qsc_ple_gate_norm, Q4QscPleArgs) {
    __shared__ float sm0[8];
    __shared__ float sm1[8];
    int s = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (s >= a.hc || m >= a.m) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.n_embd;
    int hc_dim = a.hc * n;
    int64_t base = ((int64_t)m * a.hc + s) * n;
    int64_t wbase = (int64_t)s * n;
    bool kv_bf16 = (a.fmt_and_flags & 0x10000) != 0;

    auto read_key = [&](int64_t idx) -> float {
        return kv_bf16 ? lf_bf(((const bf16_t*)a.ple_key)[idx]) : ((const float*)a.ple_key)[idx];
    };
    auto read_val = [&](int64_t idx) -> float {
        return kv_bf16 ? lf_bf(((const bf16_t*)a.ple_val)[idx]) : ((const float*)a.ple_val)[idx];
    };

    float ssk = 0.f, ssq = 0.f;
    for (int i = tid; i < n; i += 256) {
        float kv = read_key(base + i);
        float qv = a.res_hc[base + i];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(qv, qv, ssq);
    }
    ssk = lf_warp_sum(ssk);
    ssq = lf_warp_sum(ssq);
    if (lane == 0) { sm0[wid] = ssk; sm1[wid] = ssq; }
    __syncthreads();
    float tk = (lane < 8) ? sm0[lane] : 0.f;
    float tq = (lane < 8) ? sm1[lane] : 0.f;
    float sck = rsqrtf(lf_warp_sum(tk) / (float)n + a.eps);
    float scq = rsqrtf(lf_warp_sum(tq) / (float)n + a.eps);
    __syncthreads();

    float dot = 0.f;
    for (int i = tid; i < n; i += 256) {
        float kn = read_key(base + i) * sck * a.norms_cat[wbase + i];
        float qn = a.res_hc[base + i] * scq * a.norms_cat[hc_dim + wbase + i];
        dot = fmaf(kn, qn, dot);
    }
    dot = lf_warp_sum(dot);
    if (lane == 0) sm0[wid] = dot;
    __syncthreads();
    float d_sum = (lane < 8) ? sm0[lane] : 0.f;
    float d = lf_warp_sum(d_sum) * rsqrtf((float)n);
    float sgn = (d > 0.f) ? 1.f : ((d < 0.f) ? -1.f : 0.f);
    float gate = lf_sigmoid(sgn * sqrtf(fmaxf(fabsf(d), 1e-6f)));
    __syncthreads();

    int64_t vbase = (int64_t)m * n;
    float ssg = 0.f;
    for (int i = tid; i < n; i += 256) {
        float gv = read_val(vbase + i) * gate;
        a.gated[base + i] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    ssg = lf_warp_sum(ssg);
    if (lane == 0) sm0[wid] = ssg;
    __syncthreads();
    float tg = (lane < 8) ? sm0[lane] : 0.f;
    float scg = rsqrtf(lf_warp_sum(tg) / (float)n + a.eps);
    for (int i = tid; i < n; i += 256) {
        a.normed[base + i] = a.gated[base + i] * scg * a.norms_cat[2 * hc_dim + wbase + i];
    }
}

// PLE dilated causal conv (`kern = 4, dil = 3, hist = 9`) + SiLU + `res_hc += gated + conv_out`.
// `frame = [pos0, live_slot, n_slots, commit_ring]`.
// When `commit_ring != 0` (`M > 1` MTP verify), writes intermediate snapshots `(live_slot + m + 1) % n_slots`;
// when `commit_ring == 0` (`M == 1` or prefill), updates `live_slot` in-place once at the end!
// `grid = [ceil(hc * n_embd / 256), 1, 1], block = [256, 1, 1]`.
LF_KERNEL(q4_qsc_ple_conv_add, Q4QscPleArgs) {
    int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int ch = a.hc * a.n_embd;
    if (c >= ch || a.m <= 0) return;

    int64_t snap_stride = (int64_t)ch * 9;
    int64_t so = (int64_t)c * 9;
    const float* cw = a.conv_w + (int64_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    // Multi-slot batched decode (`grid = [ceil(ch / 256), B, 1]`): row `m = blockIdx.y` updates
    // its own independent slot `a.row_indices[m]` in place (`fmt_and_flags & 0x20000`).
    if ((a.fmt_and_flags & 0x20000) != 0) {
        int m = (int)blockIdx.y;
        if (m >= a.m) return;
        uint32_t sl = (uint32_t)__ldg(a.row_indices + m);
        int64_t sso = (int64_t)sl * snap_stride + so;
        float h0 = a.conv_state[sso + 0], h1 = a.conv_state[sso + 1], h2 = a.conv_state[sso + 2];
        float h3 = a.conv_state[sso + 3], h4 = a.conv_state[sso + 4], h5 = a.conv_state[sso + 5];
        float h6 = a.conv_state[sso + 6], h7 = a.conv_state[sso + 7], h8 = a.conv_state[sso + 8];
        int64_t idx = (int64_t)m * ch + c;
        float x = a.normed[idx];
        float acc = h0 * w0 + h3 * w1 + h6 * w2 + x * w3;
        if (a.res_hc) a.res_hc[idx] += a.gated[idx] + lf_silu(acc);
        a.conv_state[sso + 0] = h1; a.conv_state[sso + 1] = h2; a.conv_state[sso + 2] = h3;
        a.conv_state[sso + 3] = h4; a.conv_state[sso + 4] = h5; a.conv_state[sso + 5] = h6;
        a.conv_state[sso + 6] = h7; a.conv_state[sso + 7] = h8; a.conv_state[sso + 8] = x;
        return;
    }

    uint32_t src_slot = a.frame[1];
    bool seg_mode = (a.frame[3] & 16u) != 0u;
    uint32_t n_slots = seg_mode ? 1u : max(a.frame[2], 1u);
    bool ring = !seg_mode && ((a.frame[3] & 1u) != 0u) && (a.m > 1);
    int seg_off = 0;
    int seg_len = a.m;
    if (seg_mode) {
        int stab = (int)a.frame[2];
        int s = (int)blockIdx.z;
        seg_off = (int)a.frame[stab + 2 * s];
        seg_len = (int)a.frame[stab + 2 * s + 1];
    }
    int64_t sso = (int64_t)src_slot * snap_stride + so;

    float h0 = a.conv_state[sso + 0], h1 = a.conv_state[sso + 1], h2 = a.conv_state[sso + 2];
    float h3 = a.conv_state[sso + 3], h4 = a.conv_state[sso + 4], h5 = a.conv_state[sso + 5];
    float h6 = a.conv_state[sso + 6], h7 = a.conv_state[sso + 7], h8 = a.conv_state[sso + 8];

    for (int m = 0; m < seg_len; ++m) {
        int64_t idx = (int64_t)(seg_off + m) * ch + c;
        float x = a.normed[idx];
        float acc = h0 * w0 + h3 * w1 + h6 * w2 + x * w3;
        if (a.res_hc) a.res_hc[idx] += a.gated[idx] + lf_silu(acc);
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = x;
        if (ring) {
            uint32_t dst_slot = (src_slot + (uint32_t)m + 1u) % n_slots;
            int64_t dso = (int64_t)dst_slot * snap_stride + so;
            a.conv_state[dso + 0] = h0; a.conv_state[dso + 1] = h1; a.conv_state[dso + 2] = h2;
            a.conv_state[dso + 3] = h3; a.conv_state[dso + 4] = h4; a.conv_state[dso + 5] = h5;
            a.conv_state[dso + 6] = h6; a.conv_state[dso + 7] = h7; a.conv_state[dso + 8] = h8;
        }
    }
    if (!ring && !seg_mode) {
        uint32_t dst_slot = ((a.frame[3] & 2u) != 0u) ? ((src_slot + 1u) % n_slots) : src_slot;
        int64_t dso = (int64_t)dst_slot * snap_stride + so;
        a.conv_state[dso + 0] = h0; a.conv_state[dso + 1] = h1; a.conv_state[dso + 2] = h2;
        a.conv_state[dso + 3] = h3; a.conv_state[dso + 4] = h4; a.conv_state[dso + 5] = h5;
        a.conv_state[dso + 6] = h6; a.conv_state[dso + 7] = h7; a.conv_state[dso + 8] = h8;
    }
}

// Read-only tree-aware PLE conv1d (`kern = 4`, `hist = 9`) + residual injection for DFlash tree
// verification (`m` nodes). Reads `parent[0..16]` (`int32`, root `-1`) from `a.frame[4..20]`; for a node
// at depth `d`, tap `k` back (`k in {9, 6, 3}`) is the ancestor `k` hops up when `d >= k`, otherwise
// history slot `9 - k + d` of `conv_state[frame[1]]`. Writes `res_hc[node] += gated[node] + silu(acc)`
// for every node; never writes `conv_state`.
LF_KERNEL(q4_qsc_ple_conv_add_tree, Q4QscPleArgs) {
    if (a.m <= 0 || a.m > 16) return;
    __shared__ int s_parent[17];
    for (int i = (int)threadIdx.x; i < a.m; i += (int)blockDim.x) s_parent[i] = (int)a.frame[4 + i];
    __syncthreads();

    int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int ch = a.hc * a.n_embd;
    if (c >= ch) return;

    uint32_t src_slot = a.frame[1];
    int64_t snap_stride = (int64_t)ch * 9;
    int64_t sso = (int64_t)src_slot * snap_stride + (int64_t)c * 9;
    const float* cw = a.conv_w + (int64_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    for (int m = 0; m < a.m; ++m) {
        // Ancestors up to 9 hops: `anc[k]` = node k hops up (-1 past the root).
        int anc[10];
        int cur = m;
        for (int k = 0; k < 10; ++k) {
            anc[k] = cur;
            if (cur >= 0 && cur < a.m) cur = s_parent[cur]; else cur = -1;
        }
        auto tap = [&](int back) -> float {
            if (anc[back] >= 0) return a.normed[(int64_t)anc[back] * ch + c];
            int d = 0;
            while (d < 9 && anc[d + 1] >= 0) ++d; // hops up to the root (depth of this node)
            int slot = 9 - back + d; // back in {9,6,3}: slot = 9 - (back - d)
            return a.conv_state[sso + slot];
        };
        int64_t idx = (int64_t)m * ch + c;
        float x = a.normed[idx];
        float acc = tap(9) * w0 + tap(6) * w1 + tap(3) * w2 + x * w3;
        if (a.res_hc) a.res_hc[idx] += a.gated[idx] + lf_silu(acc);
    }
}

// ============================================================================
// 3. Gated DeltaNet (`D = 128`, Register-Resident State Update, FP16/FP32 State)
// ============================================================================

LF_DEV uint32_t q4_pack_half2(float x, float y) {
    __half2 h2 = __floats2half2_rn(x, y);
    return *(const uint32_t*)&h2;
}

LF_DEV float2 q4_unpack_half2(uint32_t u) {
    __half2 h2 = *(const __half2*)&u;
    return __half22float2(h2);
}

LF_DEV float4 q4_load_st4(const void* base, int64_t idx4, bool fp16_state) {
    if (fp16_state) {
        uint2 u = ((const uint2*)base)[idx4];
        float2 lo = q4_unpack_half2(u.x);
        float2 hi = q4_unpack_half2(u.y);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    return ((const float4*)base)[idx4];
}

LF_DEV void q4_store_st4(void* base, int64_t idx4, float4 v, bool fp16_state) {
    if (fp16_state) {
        ((uint2*)base)[idx4] = make_uint2(q4_pack_half2(v.x, v.y), q4_pack_half2(v.z, v.w));
    } else {
        ((float4*)base)[idx4] = v;
    }
}

// Streaming non-allocating store (`st.global.cs`) for write-only GDN ring snapshots (avoids 90 MiB L2 thrash).
LF_DEV void q4_store_st4_cs(void* base, int64_t idx4, float4 v, bool fp16_state) {
    if (fp16_state) {
        uint2 pk = make_uint2(q4_pack_half2(v.x, v.y), q4_pack_half2(v.z, v.w));
#if LF_ARCH >= 700
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(((uint2*)base) + idx4), "r"(pk.x), "r"(pk.y));
#else
        ((uint2*)base)[idx4] = pk;
#endif
    } else {
#if LF_ARCH >= 700
        asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(((float4*)base) + idx4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
        ((float4*)base)[idx4] = v;
#endif
    }
}

// GDN causal `conv1d` (`kern = 4`) + SiLU over `conv_dim = 2 * n_k_heads * d_state + n_v_heads * d_state`.
// `grid = [ceil(conv_dim / 256), 1, 1], block = [256, 1, 1]`.
LF_KERNEL(q4_gdn_conv_silu, Q4GdnArgs) {
    int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int d_state = a.d_state & 0xFFFF;
    bool split_qkvz = (a.d_state & 0x10000) != 0;
    int key_dim = a.n_k_heads * d_state;
    int val_dim = a.n_v_heads * d_state;
    int conv_dim = 2 * key_dim + val_dim;
    int qkvz_dim = split_qkvz ? conv_dim : (conv_dim + val_dim);
    if (c >= conv_dim || a.m <= 0) return;

    uint32_t src_slot = a.frame[1];
    uint32_t n_slots = max(a.frame[2], 1u);
    bool ring = ((a.frame[3] & 1u) != 0u) && (a.m > 1);
    int64_t snap_stride = (int64_t)a.n_gdn * conv_dim * 3;
    int64_t layer_off = (int64_t)a.gdn_idx * conv_dim * 3 + (int64_t)c * 3;
    int64_t sso = (int64_t)src_slot * snap_stride + layer_off;

    float h0 = a.conv_state[sso + 0], h1 = a.conv_state[sso + 1], h2 = a.conv_state[sso + 2];
    const float* cw = a.conv_w + (int64_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    for (int m = 0; m < a.m; ++m) {
        float x = a.qkvz[(int64_t)m * qkvz_dim + c];
        float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        a.qkv_silu[(int64_t)m * conv_dim + c] = lf_silu(y);
        h0 = h1; h1 = h2; h2 = x;
        if (ring) {
            uint32_t dst_slot = (src_slot + (uint32_t)m + 1u) % n_slots;
            int64_t dso = (int64_t)dst_slot * snap_stride + layer_off;
            a.conv_state[dso + 0] = h0; a.conv_state[dso + 1] = h1; a.conv_state[dso + 2] = h2;
        }
    }
    if (!ring) {
        uint32_t dst_slot = ((a.frame[3] & 2u) != 0u) ? ((src_slot + 1u) % n_slots) : src_slot;
        int64_t dso = (int64_t)dst_slot * snap_stride + layer_off;
        a.conv_state[dso + 0] = h0; a.conv_state[dso + 1] = h1; a.conv_state[dso + 2] = h2;
    }
}

// Read-only tree-aware causal `conv1d` (`kern = 4`) + SiLU for DFlash tree verification (`2 <= m <= 16`).
// Reads `parent[0..16]` (`int32_t`) from `a.frame[4..20]`; never mutates `a.conv_state`.
LF_KERNEL(q4_gdn_conv_silu_tree, Q4GdnArgs) {
    int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int d_state = a.d_state & 0xFFFF;
    bool split_qkvz = (a.d_state & 0x10000) != 0;
    int key_dim = a.n_k_heads * d_state;
    int val_dim = a.n_v_heads * d_state;
    int conv_dim = 2 * key_dim + val_dim;
    int qkvz_dim = split_qkvz ? conv_dim : (conv_dim + val_dim);
    if (c >= conv_dim || a.m <= 0 || a.m > 16) return;

    uint32_t src_slot = a.frame[1];
    int64_t snap_stride = (int64_t)a.n_gdn * conv_dim * 3;
    int64_t sso = (int64_t)src_slot * snap_stride + (int64_t)a.gdn_idx * conv_dim * 3 + (int64_t)c * 3;
    float h0 = a.conv_state[sso + 0], h1 = a.conv_state[sso + 1], h2 = a.conv_state[sso + 2];
    const float* cw = a.conv_w + (int64_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    for (int i = 0; i < a.m; ++i) {
        int p1 = (int)a.frame[4 + i];
        int p2 = (p1 >= 0) ? (int)a.frame[4 + p1] : -1;
        int p3 = (p2 >= 0) ? (int)a.frame[4 + p2] : -1;
        float x = a.qkvz[(int64_t)i * qkvz_dim + c];
        float c0, c1, c2;
        if (p1 < 0) {
            c0 = h0; c1 = h1; c2 = h2;
        } else if (p2 < 0) {
            c0 = h1; c1 = h2; c2 = a.qkvz[(int64_t)p1 * qkvz_dim + c];
        } else if (p3 < 0) {
            c0 = h2; c1 = a.qkvz[(int64_t)p2 * qkvz_dim + c]; c2 = a.qkvz[(int64_t)p1 * qkvz_dim + c];
        } else {
            c0 = a.qkvz[(int64_t)p3 * qkvz_dim + c]; c1 = a.qkvz[(int64_t)p2 * qkvz_dim + c]; c2 = a.qkvz[(int64_t)p1 * qkvz_dim + c];
        }
        float y = c0 * w0 + c1 * w1 + c2 * w2 + x * w3;
        a.qkv_silu[(int64_t)i * conv_dim + c] = lf_silu(y);
    }
}

// Parallel M-tiled causal `conv1d` (`kern = 4`) + SiLU for prefill (`!ring`, `m >= 16`) -> 11x faster!
// Stage 1 (`q4_gdn_conv_silu_par`): read-only `conv_state`, `grid = [ceil(conv_dim / 256), ceil(M / 16), 1]`, `block = [256, 1, 1]`.
LF_KERNEL(q4_gdn_conv_silu_par, Q4GdnArgs) {
    int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int m0 = (int)blockIdx.y * 16;
    bool seg_mode = (a.frame[3] & 16u) != 0u;
    int seg_off = 0;
    int seg_len = a.m;
    if (seg_mode) {
        int stab = (int)a.frame[2];
        int s = (int)blockIdx.z;
        seg_off = (int)a.frame[stab + 2 * s];
        seg_len = (int)a.frame[stab + 2 * s + 1];
    }
    int d_state = a.d_state & 0xFFFF;
    bool split_qkvz = (a.d_state & 0x10000) != 0;
    int key_dim = a.n_k_heads * d_state;
    int val_dim = a.n_v_heads * d_state;
    int conv_dim = 2 * key_dim + val_dim;
    int qkvz_dim = split_qkvz ? conv_dim : (conv_dim + val_dim);
    if (c >= conv_dim || m0 >= seg_len) return;

    uint32_t src_slot = a.frame[1];
    int64_t snap_stride = (int64_t)a.n_gdn * conv_dim * 3;
    int64_t sso = (int64_t)src_slot * snap_stride + (int64_t)a.gdn_idx * conv_dim * 3 + (int64_t)c * 3;
    const float* cw = a.conv_w + (int64_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    float h0, h1, h2;
    if (m0 == 0) {
        h0 = a.conv_state[sso + 0];
        h1 = a.conv_state[sso + 1];
        h2 = a.conv_state[sso + 2];
    } else {
        h0 = a.qkvz[(int64_t)(seg_off + m0 - 3) * qkvz_dim + c];
        h1 = a.qkvz[(int64_t)(seg_off + m0 - 2) * qkvz_dim + c];
        h2 = a.qkvz[(int64_t)(seg_off + m0 - 1) * qkvz_dim + c];
    }
    int m_end = min(seg_len, m0 + 16);
    for (int m = m0; m < m_end; ++m) {
        float x = a.qkvz[(int64_t)(seg_off + m) * qkvz_dim + c];
        a.qkv_silu[(int64_t)(seg_off + m) * conv_dim + c] = lf_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
        h0 = h1; h1 = h2; h2 = x;
    }
}

// Stage 2 (`q4_gdn_conv_state_tail`): writes final 3 inputs into `conv_state` after `q4_gdn_conv_silu_par` (100% race-free!).
// `grid = [ceil(conv_dim / 256), 1, 1], block = [256, 1, 1]` (`a.m >= 3`).
LF_KERNEL(q4_gdn_conv_state_tail, Q4GdnArgs) {
    int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int d_state = a.d_state & 0xFFFF;
    bool split_qkvz = (a.d_state & 0x10000) != 0;
    int key_dim = a.n_k_heads * d_state;
    int val_dim = a.n_v_heads * d_state;
    int conv_dim = 2 * key_dim + val_dim;
    int qkvz_dim = split_qkvz ? conv_dim : (conv_dim + val_dim);
    if (c >= conv_dim || a.m < 3) return;

    uint32_t src_slot = a.frame[1];
    uint32_t n_slots = max(a.frame[2], 1u);
    uint32_t dst_slot = ((a.frame[3] & 2u) != 0u) ? ((src_slot + 1u) % n_slots) : src_slot;
    int64_t snap_stride = (int64_t)a.n_gdn * conv_dim * 3;
    int64_t sso = (int64_t)dst_slot * snap_stride + (int64_t)a.gdn_idx * conv_dim * 3 + (int64_t)c * 3;
    a.conv_state[sso + 0] = a.qkvz[(int64_t)(a.m - 3) * qkvz_dim + c];
    a.conv_state[sso + 1] = a.qkvz[(int64_t)(a.m - 2) * qkvz_dim + c];
    a.conv_state[sso + 2] = a.qkvz[(int64_t)(a.m - 1) * qkvz_dim + c];
}

// GDN Q/K per-head L2-norm (in-place on `qkv_silu`) + `(g, beta)` prep from `ba`.
// `grid = [2 * n_k_heads + 1, M, 1], block = [128, 1, 1]` (`d_state == 128`, `n_v_heads <= 128`).
LF_KERNEL(q4_gdn_qk_norm_gb, Q4GdnArgs) {
    __shared__ float sm[4];
    int wg = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (m >= a.m) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int hd = a.d_state & 0xFFFF;
    bool split_ba = (a.d_state & 0x10000) != 0;
    int conv_dim = (2 * nk + nv) * hd;

    if (wg < 2 * nk) {
        int64_t off = (int64_t)m * conv_dim + (int64_t)wg * hd;
        float v = (tid < hd) ? a.qkv_silu[off + tid] : 0.f;
        float ss = lf_warp_sum(v * v);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        float inv = rsqrtf(tot + a.eps);
        if (tid < hd) a.qkv_silu[off + tid] = v * inv;
    } else if (tid < nv) {
        float b_raw, a_raw;
        if (split_ba) {
            b_raw = a.ba[(int64_t)m * nv + tid];
            a_raw = a.ba[(int64_t)(a.m + m) * nv + tid] + a.ssm_dt[tid];
        } else {
            int64_t ba_off = (int64_t)m * (2 * nv);
            b_raw = a.ba[ba_off + tid];
            a_raw = a.ba[ba_off + nv + tid] + a.ssm_dt[tid];
        }
        int64_t gb_off = (int64_t)m * (2 * nv);
        float sp = (a_raw > 20.f) ? a_raw : log1pf(expf(a_raw));
        a.gb[gb_off + tid] = a.ssm_a[tid] * sp;       // g[0..nv]
        a.gb[gb_off + nv + tid] = lf_sigmoid(b_raw);  // beta[nv..2*nv]
    }
}

// Vectorized, register-cached Gated DeltaNet recurrent state update (`d_state == 128`, `STACK:0, LOCAL:0`).
// `grid = [n_v_heads, 4, 1], block = [128, 1, 1]` (4 warps/CTA x 4 CTAs/head x 8 rows/warp = 128 rows/head!).
// Reads `gdn_state` ONCE into FP32 registers across all `m = 0..M` tokens (`d_state & 0x20000` selects FP16 HBM storage!).
LF_KERNEL(q4_gdn_state_step, Q4GdnArgs) {
    int h = (int)blockIdx.x;
    int chunk = (int)blockIdx.y; // 0..3
    if (h >= a.n_v_heads || chunk >= 4 || (a.d_state & 0xFFFF) != 128 || a.m <= 0) return;

    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5; // 0..3
    bool fp16_state = (a.d_state & 0x20000) != 0;
    int khead = h % a.n_k_heads;
    int key_dim = a.n_k_heads * 128;
    int val_dim = a.n_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;
    float scale = rsqrtf(128.f);

    uint32_t src_slot = a.frame[1];
    uint32_t n_slots = max(a.frame[2], 1u);
    bool ring = ((a.frame[3] & 1u) != 0u) && (a.m > 1);

    int64_t snap_stride4 = (int64_t)a.n_gdn * a.n_v_heads * 128 * 32;
    int64_t head_base4 = ((int64_t)a.gdn_idx * a.n_v_heads + h) * 128 * 32;
    const float4* qkv4_all = (const float4*)a.qkv_silu;
    int cd4 = conv_dim >> 2;
    int qb4 = (khead * 128) >> 2;
    int kb4 = (key_dim + khead * 128) >> 2;
    int j_start = chunk * 32 + warp * 8;
    int v_head_off = 2 * key_dim + h * 128;

    float4 st[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        st[r] = q4_load_st4(a.gdn_state, (int64_t)src_slot * snap_stride4 + head_base4 + (j_start + r) * 32 + lane, fp16_state);
    }

    for (int m = 0; m < a.m; ++m) {
        float4 qv = qkv4_all[(int64_t)m * cd4 + qb4 + lane];
        float4 kv = qkv4_all[(int64_t)m * cd4 + kb4 + lane];
        float dec = __expf(a.gb[(int64_t)m * 2 * a.n_v_heads + h]);
        float beta = a.gb[(int64_t)m * 2 * a.n_v_heads + a.n_v_heads + h];
        const float* v_tok = a.qkv_silu + (int64_t)m * conv_dim + v_head_off;
        float* o_tok = a.delta_out + (int64_t)m * val_dim + h * 128;

        float4 v0 = __ldg((const float4*)(v_tok + j_start));
        float4 v1 = __ldg((const float4*)(v_tok + j_start + 4));
        float v_arr[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float o_arr[8];

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            int j = j_start + r;
            st[r].x *= dec; st[r].y *= dec; st[r].z *= dec; st[r].w *= dec;
            float dk = lf_warp_sum(st[r].x * kv.x + st[r].y * kv.y + st[r].z * kv.z + st[r].w * kv.w);
            float dl = (v_arr[r] - dk) * beta;
            st[r].x = fmaf(kv.x, dl, st[r].x);
            st[r].y = fmaf(kv.y, dl, st[r].y);
            st[r].z = fmaf(kv.z, dl, st[r].z);
            st[r].w = fmaf(kv.w, dl, st[r].w);
            if (ring) {
                uint32_t dst_slot = (src_slot + (uint32_t)m + 1u) % n_slots;
                q4_store_st4(a.gdn_state, (int64_t)dst_slot * snap_stride4 + head_base4 + j * 32 + lane, st[r], fp16_state);
            }
            o_arr[r] = lf_warp_sum(st[r].x * qv.x + st[r].y * qv.y + st[r].z * qv.z + st[r].w * qv.w) * scale;
        }
        if (lane == 0) {
            *(float4*)(o_tok + j_start) = make_float4(o_arr[0], o_arr[1], o_arr[2], o_arr[3]);
            *(float4*)(o_tok + j_start + 4) = make_float4(o_arr[4], o_arr[5], o_arr[6], o_arr[7]);
        }
    }

    if (!ring) {
        uint32_t dst_slot = ((a.frame[3] & 2u) != 0u) ? ((src_slot + 1u) % n_slots) : src_slot;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            q4_store_st4(a.gdn_state, (int64_t)dst_slot * snap_stride4 + head_base4 + (j_start + r) * 32 + lane, st[r], fp16_state);
        }
    }
}

// Read-only 16-CTA tree-aware GDN recurrence (`2 <= m <= 16`, 2 rows/warp for 4x SM parallelism).
// Reads `parent[0..16]` from `a.frame[4..20]` and branch-point `save_mask` from `a.frame[52]`.
// Uses `a.row_slot` as a single-layer temporary `tree_scratch` (`[16, n_v_heads, 128, 128]`), never mutating `a.gdn_state`.
// On a linear chain (`save_mask == 0`, `parent[m] == m - 1`), incurs ZERO `tree_scratch` reads or writes.
extern "C" __global__ __launch_bounds__(128, 4) void q4_gdn_state_step_tree(const __grid_constant__ Q4GdnArgs a) {
    int h = (int)blockIdx.x;
    int chunk = (int)blockIdx.y; // 0..15
    if (h >= a.n_v_heads || chunk >= 16 || (a.d_state & 0xFFFF) != 128 || a.m <= 0 || a.m > 16) return;

    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5; // 0..3
    bool fp16_state = (a.d_state & 0x20000) != 0;
    int khead = h % a.n_k_heads;
    int key_dim = a.n_k_heads * 128;
    int val_dim = a.n_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;
    float scale = rsqrtf(128.f);

    uint32_t src_slot = a.frame[1];
    uint32_t save_mask = a.frame[52];
    int64_t snap_stride4 = (int64_t)a.n_gdn * a.n_v_heads * 128 * 32;
    int64_t head_base4 = ((int64_t)a.gdn_idx * a.n_v_heads + h) * 128 * 32;
    int64_t tree_node_stride4 = (int64_t)a.n_v_heads * 128 * 32;
    int64_t tree_head_off4 = (int64_t)h * 128 * 32;
    void* tree_scratch = (void*)a.row_slot;

    const float4* qkv4_all = (const float4*)a.qkv_silu;
    int cd4 = conv_dim >> 2;
    int qb4 = (khead * 128) >> 2;
    int kb4 = (key_dim + khead * 128) >> 2;
    int j_start = chunk * 8 + warp * 2;
    int v_head_off = 2 * key_dim + h * 128;

    int64_t live_off0 = (int64_t)src_slot * snap_stride4 + head_base4 + (j_start + 0) * 32 + lane;
    int64_t live_off1 = (int64_t)src_slot * snap_stride4 + head_base4 + (j_start + 1) * 32 + lane;
    float4 st0 = q4_load_st4(a.gdn_state, live_off0, fp16_state);
    float4 st1 = q4_load_st4(a.gdn_state, live_off1, fp16_state);

    int cur_node = -1;
    for (int m = 0; m < a.m; ++m) {
        int p = (int)a.frame[4 + m];
        if (p != cur_node) {
            if (p < 0) {
                st0 = q4_load_st4(a.gdn_state, live_off0, fp16_state);
                st1 = q4_load_st4(a.gdn_state, live_off1, fp16_state);
            } else {
                int64_t tp0 = (int64_t)p * tree_node_stride4 + tree_head_off4 + (j_start + 0) * 32 + lane;
                int64_t tp1 = (int64_t)p * tree_node_stride4 + tree_head_off4 + (j_start + 1) * 32 + lane;
                st0 = q4_load_st4(tree_scratch, tp0, fp16_state);
                st1 = q4_load_st4(tree_scratch, tp1, fp16_state);
            }
        }

        float4 qv = qkv4_all[(int64_t)m * cd4 + qb4 + lane];
        float4 kv = qkv4_all[(int64_t)m * cd4 + kb4 + lane];
        float dec = __expf(a.gb[(int64_t)m * 2 * a.n_v_heads + h]);
        float beta = a.gb[(int64_t)m * 2 * a.n_v_heads + a.n_v_heads + h];
        const float* v_tok = a.qkv_silu + (int64_t)m * conv_dim + v_head_off;
        float* o_tok = a.delta_out + (int64_t)m * val_dim + h * 128;

        float2 vv = __ldg((const float2*)(v_tok + j_start));

        st0.x *= dec; st0.y *= dec; st0.z *= dec; st0.w *= dec;
        float dk0 = lf_warp_sum(st0.x * kv.x + st0.y * kv.y + st0.z * kv.z + st0.w * kv.w);
        float dl0 = (vv.x - dk0) * beta;
        st0.x = fmaf(kv.x, dl0, st0.x);
        st0.y = fmaf(kv.y, dl0, st0.y);
        st0.z = fmaf(kv.z, dl0, st0.z);
        st0.w = fmaf(kv.w, dl0, st0.w);
        float o0 = lf_warp_sum(st0.x * qv.x + st0.y * qv.y + st0.z * qv.z + st0.w * qv.w) * scale;

        st1.x *= dec; st1.y *= dec; st1.z *= dec; st1.w *= dec;
        float dk1 = lf_warp_sum(st1.x * kv.x + st1.y * kv.y + st1.z * kv.z + st1.w * kv.w);
        float dl1 = (vv.y - dk1) * beta;
        st1.x = fmaf(kv.x, dl1, st1.x);
        st1.y = fmaf(kv.y, dl1, st1.y);
        st1.z = fmaf(kv.z, dl1, st1.z);
        st1.w = fmaf(kv.w, dl1, st1.w);
        float o1 = lf_warp_sum(st1.x * qv.x + st1.y * qv.y + st1.z * qv.z + st1.w * qv.w) * scale;

        if ((save_mask & (1u << m)) != 0u) {
            int64_t tm0 = (int64_t)m * tree_node_stride4 + tree_head_off4 + (j_start + 0) * 32 + lane;
            int64_t tm1 = (int64_t)m * tree_node_stride4 + tree_head_off4 + (j_start + 1) * 32 + lane;
            q4_store_st4(tree_scratch, tm0, st0, fp16_state);
            q4_store_st4(tree_scratch, tm1, st1, fp16_state);
        }
        cur_node = m;
        if (lane == 0) {
            *(float2*)(o_tok + j_start) = make_float2(o0, o1);
        }
    }
}

// E11-GDN-M3: Fused `m <= 8` GDN prep (`conv1d + SiLU + ring conv_state` + in-register `Q/K L2-norm` + pre-exp `(dec, beta)`).
// Replaces `q4_gdn_conv_silu` + `q4_gdn_qk_norm_gb` (-30 launches/round, zero Q/K HBM RMW, zero `__expf` in state_step!).
// `grid = [2 * n_k_heads + n_v_heads + 1, 1, 1], block = [128, 1, 1]` (`d_state == 128`).
extern "C" __global__ __launch_bounds__(128, 4) void q4_gdn_prep_m4(const __grid_constant__ Q4GdnArgs a) {
    __shared__ float sm[4];
    int wg = (int)blockIdx.x;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int n_heads_tot = 2 * nk + nv;
    if (wg > n_heads_tot || a.m <= 0 || (a.d_state & 0xFFFF) != 128) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    bool split_qkvz = (a.d_state & 0x10000) != 0;

    if (wg == n_heads_tot) {
        if (tid < nv) {
            float dt = a.ssm_dt[tid];
            float sa = a.ssm_a[tid];
            for (int m = 0; m < a.m; ++m) {
                float b_raw, a_raw;
                if (split_qkvz) {
                    b_raw = a.ba[(int64_t)m * nv + tid];
                    a_raw = a.ba[(int64_t)(a.m + m) * nv + tid] + dt;
                } else {
                    int64_t ba_off = (int64_t)m * (2 * nv);
                    b_raw = a.ba[ba_off + tid];
                    a_raw = a.ba[ba_off + nv + tid] + dt;
                }
                int64_t gb_off = (int64_t)m * (2 * nv);
                float sp = (a_raw > 20.f) ? a_raw : log1pf(expf(a_raw));
                a.gb[gb_off + tid] = __expf(sa * sp);      // pre-exponentiated decay `dec`!
                a.gb[gb_off + nv + tid] = lf_sigmoid(b_raw);
            }
        }
        return;
    }

    int conv_dim = n_heads_tot * 128;
    int val_dim = nv * 128;
    int qkvz_dim = split_qkvz ? conv_dim : (conv_dim + val_dim);
    int c = wg * 128 + tid;

    uint32_t src_slot = a.frame[1];
    uint32_t n_slots = max(a.frame[2], 1u);
    bool ring = ((a.frame[3] & 1u) != 0u) && (a.m > 1);
    int64_t snap_stride = (int64_t)a.n_gdn * conv_dim * 3;
    int64_t layer_off = (int64_t)a.gdn_idx * conv_dim * 3 + (int64_t)c * 3;
    int64_t sso = (int64_t)src_slot * snap_stride + layer_off;

    float h0 = a.conv_state[sso + 0], h1 = a.conv_state[sso + 1], h2 = a.conv_state[sso + 2];
    const float* cw = a.conv_w + (int64_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    float pos_eps = fabsf(a.eps);

    for (int m = 0; m < a.m; ++m) {
        float x = a.qkvz[(int64_t)m * qkvz_dim + c];
        float y = lf_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
        h0 = h1; h1 = h2; h2 = x;
        if (ring) {
            uint32_t dst_slot = (src_slot + (uint32_t)m + 1u) % n_slots;
            int64_t dso = (int64_t)dst_slot * snap_stride + layer_off;
            a.conv_state[dso + 0] = h0;
            a.conv_state[dso + 1] = h1;
            a.conv_state[dso + 2] = h2;
        }
        if (wg < 2 * nk) {
            float ss = lf_warp_sum(y * y);
            if (lane == 0) sm[wid] = ss;
            __syncthreads();
            float inv = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + pos_eps);
            __syncthreads();
            y *= inv;
        }
        a.qkv_silu[(int64_t)m * conv_dim + c] = y;
    }
    if (!ring) {
        uint32_t dst_slot = ((a.frame[3] & 2u) != 0u) ? ((src_slot + 1u) % n_slots) : src_slot;
        int64_t dso = (int64_t)dst_slot * snap_stride + layer_off;
        a.conv_state[dso + 0] = h0;
        a.conv_state[dso + 1] = h1;
        a.conv_state[dso + 2] = h2;
    }
}

// E11-GDN-M3: High-occupancy 256-CTA GDN state step (`grid = [n_v_heads, 16, 1], block = [128, 1, 1]`).
// 2 rows/warp (`float4 st[2]`, ~36 regs, 0 spill, 12 warps/SM across all 82 SMs!) + streaming `st.global.cs` ring stores.
// When `(a.flags & 1) != 0`, `a.gb[m*2*nv + h]` is already pre-exponentiated `dec` from `q4_gdn_prep_m4`.
extern "C" __global__ __launch_bounds__(128, 4) void q4_gdn_state_step_256(const __grid_constant__ Q4GdnArgs a) {
    int h = (int)blockIdx.x;
    int chunk = (int)blockIdx.y; // 0..15
    if (h >= a.n_v_heads || chunk >= 16 || (a.d_state & 0xFFFF) != 128 || a.m <= 0) return;

    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5; // 0..3
    bool fp16_state = (a.d_state & 0x20000) != 0;
    bool pre_exp = (a.flags & 1) != 0;
    int khead = h % a.n_k_heads;
    int key_dim = a.n_k_heads * 128;
    int val_dim = a.n_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;
    float scale = rsqrtf(128.f);

    uint32_t src_slot = a.frame[1];
    uint32_t n_slots = max(a.frame[2], 1u);
    bool ring = ((a.frame[3] & 1u) != 0u) && (a.m > 1);

    int64_t snap_stride4 = (int64_t)a.n_gdn * a.n_v_heads * 128 * 32;
    int64_t head_base4 = ((int64_t)a.gdn_idx * a.n_v_heads + h) * 128 * 32;
    const float4* qkv4_all = (const float4*)a.qkv_silu;
    int cd4 = conv_dim >> 2;
    int qb4 = (khead * 128) >> 2;
    int kb4 = (key_dim + khead * 128) >> 2;
    int j_start = chunk * 8 + warp * 2;
    int v_head_off = 2 * key_dim + h * 128;

    float4 st0 = q4_load_st4(a.gdn_state, (int64_t)src_slot * snap_stride4 + head_base4 + (j_start + 0) * 32 + lane, fp16_state);
    float4 st1 = q4_load_st4(a.gdn_state, (int64_t)src_slot * snap_stride4 + head_base4 + (j_start + 1) * 32 + lane, fp16_state);

    for (int m = 0; m < a.m; ++m) {
        float4 qv = qkv4_all[(int64_t)m * cd4 + qb4 + lane];
        float4 kv = qkv4_all[(int64_t)m * cd4 + kb4 + lane];
        float g_raw = a.gb[(int64_t)m * 2 * a.n_v_heads + h];
        float dec = pre_exp ? g_raw : __expf(g_raw);
        float beta = a.gb[(int64_t)m * 2 * a.n_v_heads + a.n_v_heads + h];
        const float* v_tok = a.qkv_silu + (int64_t)m * conv_dim + v_head_off;
        float* o_tok = a.delta_out + (int64_t)m * val_dim + h * 128;

        float2 vv = __ldg((const float2*)(v_tok + j_start));

        st0.x *= dec; st0.y *= dec; st0.z *= dec; st0.w *= dec;
        float dk0 = lf_warp_sum(st0.x * kv.x + st0.y * kv.y + st0.z * kv.z + st0.w * kv.w);
        float dl0 = (vv.x - dk0) * beta;
        st0.x = fmaf(kv.x, dl0, st0.x);
        st0.y = fmaf(kv.y, dl0, st0.y);
        st0.z = fmaf(kv.z, dl0, st0.z);
        st0.w = fmaf(kv.w, dl0, st0.w);

        st1.x *= dec; st1.y *= dec; st1.z *= dec; st1.w *= dec;
        float dk1 = lf_warp_sum(st1.x * kv.x + st1.y * kv.y + st1.z * kv.z + st1.w * kv.w);
        float dl1 = (vv.y - dk1) * beta;
        st1.x = fmaf(kv.x, dl1, st1.x);
        st1.y = fmaf(kv.y, dl1, st1.y);
        st1.z = fmaf(kv.z, dl1, st1.z);
        st1.w = fmaf(kv.w, dl1, st1.w);

        if (ring) {
            uint32_t dst_slot = (src_slot + (uint32_t)m + 1u) % n_slots;
            int64_t dst_base = (int64_t)dst_slot * snap_stride4 + head_base4;
            q4_store_st4_cs(a.gdn_state, dst_base + (j_start + 0) * 32 + lane, st0, fp16_state);
            q4_store_st4_cs(a.gdn_state, dst_base + (j_start + 1) * 32 + lane, st1, fp16_state);
        }

        float o0 = lf_warp_sum(st0.x * qv.x + st0.y * qv.y + st0.z * qv.z + st0.w * qv.w) * scale;
        float o1 = lf_warp_sum(st1.x * qv.x + st1.y * qv.y + st1.z * qv.z + st1.w * qv.w) * scale;
        if (lane == 0) {
            *(float2*)(o_tok + j_start) = make_float2(o0, o1);
        }
    }

    if (!ring) {
        uint32_t dst_slot = ((a.frame[3] & 2u) != 0u) ? ((src_slot + 1u) % n_slots) : src_slot;
        int64_t dst_base = (int64_t)dst_slot * snap_stride4 + head_base4;
        q4_store_st4(a.gdn_state, dst_base + (j_start + 0) * 32 + lane, st0, fp16_state);
        q4_store_st4(a.gdn_state, dst_base + (j_start + 1) * 32 + lane, st1, fp16_state);
    }
}

// Fused `M == 1` GDN prep: `conv1d + SiLU + conv_state update` + in-register `Q/K L2-norm` + `(dec, beta)` in 1 launch!
// Replaces `q4_gdn_conv_silu` + `q4_gdn_qk_norm_gb` (-48 launches/tok on Qwen3.5, -30 on Qwen4, zero Q/K HBM RMW!).
// `grid = [2 * n_k_heads + n_v_heads + 1, m, 1], block = [128, 1, 1]` (`d_state == 128`). With `row_slot` set
// each `blockIdx.y` row is an independent sequence (multi-slot decode); `d_state & 0x40000` = split `ba` layout.
LF_KERNEL(q4_gdn_prep_m1, Q4GdnArgs) {
    __shared__ float sm[4];
    lf_pdl_wait();
    int wg = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    int nk = a.n_k_heads;
    int nv = a.n_v_heads;
    int n_heads_tot = 2 * nk + nv;
    bool batched_row = a.row_slot != nullptr;
    if (wg > n_heads_tot || !(a.m == 1 || batched_row) || (a.d_state & 0xFFFF) != 128) { lf_pdl_launch(); return; }
    if (row >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    bool split_qkvz = (a.d_state & 0x10000) != 0;
    bool split_ba = (a.d_state & 0x40000) != 0;
    uint32_t sl = batched_row ? (uint32_t)__ldg(a.row_slot + row) : a.frame[1];

    if (wg == n_heads_tot) {
        if (tid < nv) {
            // `split_ba` stores `[m, nv]` beta then `[m, nv]` alpha; fused stores `[m, 2 * nv]`.
            int64_t b_off = split_ba ? (int64_t)row * nv : (int64_t)row * 2 * nv;
            int64_t a_off = split_ba ? (int64_t)(a.m + row) * nv : (int64_t)row * 2 * nv + nv;
            float b_raw = a.ba[b_off + tid];
            float a_raw = a.ba[a_off + tid] + a.ssm_dt[tid];
            float sp = (a_raw > 20.f) ? a_raw : log1pf(expf(a_raw));
            int64_t gb_off = (int64_t)row * 2 * nv;
            a.gb[gb_off + tid] = __expf(a.ssm_a[tid] * sp); // pre-exponentiated decay `dec`!
            a.gb[gb_off + nv + tid] = lf_sigmoid(b_raw);    // beta
        }
        lf_pdl_launch();
        return;
    }

    int conv_dim = n_heads_tot * 128;
    int qkvz_dim = split_qkvz ? conv_dim : (conv_dim + nv * 128);
    int c = wg * 128 + tid;
    int64_t snap_stride = (int64_t)a.n_gdn * conv_dim * 3;
    int64_t sso = (int64_t)sl * snap_stride + (int64_t)a.gdn_idx * conv_dim * 3 + (int64_t)c * 3;

    float h0 = a.conv_state[sso + 0], h1 = a.conv_state[sso + 1], h2 = a.conv_state[sso + 2];
    const float* cw = a.conv_w + (int64_t)c * 4;
    float x = a.qkvz[(int64_t)row * qkvz_dim + c];
    float y = lf_silu(h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + x * cw[3]);
    a.conv_state[sso + 0] = h1;
    a.conv_state[sso + 1] = h2;
    a.conv_state[sso + 2] = x;

    if (wg < 2 * nk) {
        float ss = lf_warp_sum(y * y);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float inv = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + fabsf(a.eps));
        y *= inv;
    }
    a.qkv_silu[(int64_t)row * conv_dim + c] = y;
    lf_pdl_launch();
}

// Mega-fused `M == 1` GDN state update (`FP16` or `FP32` state) + per-head `RMSNorm * gate(z)` + `out_bf16 / Q8_1_16`!
// Replaces `q4_gdn_state_step` + `q4_gdn_norm_gate_q8` (-48 launches/tok on Qwen3.5, -30 on Qwen4, ZERO `delta_out` HBM traffic!).
// `grid = [n_v_heads, m, 1], block = [512, 1, 1]` (16 warps x 8 rows/warp = all 128 rows of V-head `h` in 1 CTA!);
// with `row_slot` set each `blockIdx.y` row is an independent sequence (multi-slot decode).
extern "C" __global__ __launch_bounds__(512, 2) void q4_gdn_state_norm_gate_m1(const __grid_constant__ Q4GdnArgs a) {
    __shared__ float s_o[128];
    __shared__ float sm[4];
    lf_pdl_wait();
    int h = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    bool batched_row = a.row_slot != nullptr;
    if (h >= a.n_v_heads || !(a.m == 1 || batched_row) || (a.d_state & 0xFFFF) != 128) { lf_pdl_launch(); return; }
    if (row >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int warp = tid >> 5; // 0..15
    int lane = tid & 31;
    bool split_qkvz = (a.d_state & 0x10000) != 0;
    bool fp16_state = (a.d_state & 0x20000) != 0;
    int khead = h % a.n_k_heads;
    int key_dim = a.n_k_heads * 128;
    int val_dim = a.n_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;
    float scale = rsqrtf(128.f);

    uint32_t sl = batched_row ? (uint32_t)__ldg(a.row_slot + row) : a.frame[1];
    int64_t snap_stride4 = (int64_t)a.n_gdn * a.n_v_heads * 128 * 32;
    int64_t base4 = (int64_t)sl * snap_stride4 + ((int64_t)a.gdn_idx * a.n_v_heads + h) * 128 * 32;

    const float* qkv_silu_row = a.qkv_silu + (int64_t)row * conv_dim;
    const float4* qkv4 = (const float4*)qkv_silu_row;
    float4 qv = qkv4[(khead * 128 >> 2) + lane];
    float4 kv = qkv4[((key_dim + khead * 128) >> 2) + lane];
    float dec = a.gb[(int64_t)row * 2 * a.n_v_heads + h];              // already expf(g) from `q4_gdn_prep_m1`!
    float beta = a.gb[(int64_t)row * 2 * a.n_v_heads + a.n_v_heads + h];

    int j_start = warp * 8;
    const float* v_head = qkv_silu_row + 2 * key_dim + h * 128;
    float4 v0 = __ldg((const float4*)(v_head + j_start));
    float4 v1 = __ldg((const float4*)(v_head + j_start + 4));
    float v_arr[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float o_arr[8];

    // R4-7: prefetch state rows in two batches of 4 so 4 independent LDG.128s are in flight
    // per lane (the per-row load->use chain was the latency bottleneck; ncu showed 12% DRAM,
    // 0.22 IPC, 78% no-eligible). Stores to gdn_state alias the next loads, so batch them.
    float4 st_pre[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        st_pre[r] = q4_load_st4(a.gdn_state, base4 + (int64_t)(j_start + r) * 32 + lane, fp16_state);
    }
    auto gdn_row = [&](int r, float4 st) {
        st.x *= dec; st.y *= dec; st.z *= dec; st.w *= dec;
        float dk = lf_warp_sum(st.x * kv.x + st.y * kv.y + st.z * kv.z + st.w * kv.w);
        float dl = (v_arr[r] - dk) * beta;
        st.x = fmaf(kv.x, dl, st.x);
        st.y = fmaf(kv.y, dl, st.y);
        st.z = fmaf(kv.z, dl, st.z);
        st.w = fmaf(kv.w, dl, st.w);
        q4_store_st4(a.gdn_state, base4 + (int64_t)(j_start + r) * 32 + lane, st, fp16_state);
        o_arr[r] = lf_warp_sum(st.x * qv.x + st.y * qv.y + st.z * qv.z + st.w * qv.w) * scale;
    };
#pragma unroll
    for (int r = 0; r < 4; ++r) gdn_row(r, st_pre[r]);
#pragma unroll
    for (int r = 4; r < 8; ++r) {
        st_pre[r - 4] = q4_load_st4(a.gdn_state, base4 + (int64_t)(j_start + r) * 32 + lane, fp16_state);
    }
#pragma unroll
    for (int r = 4; r < 8; ++r) gdn_row(r, st_pre[r - 4]);
    if (lane == 0) {
        *(float4*)(s_o + j_start) = make_float4(o_arr[0], o_arr[1], o_arr[2], o_arr[3]);
        *(float4*)(s_o + j_start + 4) = make_float4(o_arr[4], o_arr[5], o_arr[6], o_arr[7]);
    }
    __syncthreads();

    if (tid < 128) {
        float v = s_o[tid];
        float ss = lf_warp_sum(v * v);
        if (lane == 0) sm[warp] = ss;
    }
    __syncthreads();

    if (tid < 128) {
        bool use_silu_gate = (a.eps < 0.f);
        float pos_eps = fabsf(a.eps);
        float sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.f / 128.f) + pos_eps);
        float zv = split_qkvz
            ? a.qkvz[(int64_t)row * val_dim + (int64_t)h * 128 + tid]
            : a.qkvz[(int64_t)row * (conv_dim + val_dim) + (int64_t)conv_dim + (int64_t)h * 128 + tid];
        float gate_val = use_silu_gate ? lf_silu(zv) : lf_sigmoid(zv);
        float y = (s_o[tid] * sc * a.ssm_norm[tid]) * gate_val;
        int64_t d_off = ((int64_t)row * a.n_v_heads + h) * 128;
        int64_t ds_off = ((int64_t)row * a.n_v_heads + h) * 8 + warp * 2;
        q4_warp_store_bf16_q8(y, d_off + warp * 32, ds_off, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// Local `ldmatrix` + `HMMA.16816.F32.BF16` helpers for chunked `C = 16` Tensor-Core GDN prefill (`q4_gdn_chunk16_tc`).
LF_DEV void q4_gdn_ldsm4_a(uint32_t (&r)[4], const bf16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = (int)threadIdx.x & 31;
    int lm = lane >> 3, lr = lane & 7;
    const void* p = base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = (int)threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    r[0] = *(const uint32_t*)(base + (row_base + g) * stride + col_base + 2 * t);
    r[1] = *(const uint32_t*)(base + (row_base + 8 + g) * stride + col_base + 2 * t);
    r[2] = *(const uint32_t*)(base + (row_base + g) * stride + col_base + 8 + 2 * t);
    r[3] = *(const uint32_t*)(base + (row_base + 8 + g) * stride + col_base + 8 + 2 * t);
#endif
}

LF_DEV void q4_gdn_ldsm4_b(uint32_t (&r)[4], const bf16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = (int)threadIdx.x & 31;
    int lm = lane >> 3, lr = lane & 7;
    const void* p = base + (row_base + (lm >> 1) * 8 + lr) * stride + col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = (int)threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    r[0] = *(const uint32_t*)(base + (row_base + g) * stride + col_base + 2 * t);
    r[1] = *(const uint32_t*)(base + (row_base + g) * stride + col_base + 8 + 2 * t);
    r[2] = *(const uint32_t*)(base + (row_base + 8 + g) * stride + col_base + 2 * t);
    r[3] = *(const uint32_t*)(base + (row_base + 8 + g) * stride + col_base + 8 + 2 * t);
#endif
}

LF_DEV void q4_gdn_ldsm4_bt(uint32_t (&r)[4], const bf16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = (int)threadIdx.x & 31;
    int lm = lane >> 3, lr = lane & 7;
    const void* p = base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = (int)threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    auto p2 = [&](int r0, int c0) {
        __nv_bfloat162 h2 = __floats2bfloat162_rn(lf_bf(base[r0 * stride + c0]), lf_bf(base[(r0 + 1) * stride + c0]));
        return *(const uint32_t*)&h2;
    };
    r[0] = p2(row_base + 2 * t, col_base + g);
    r[1] = p2(row_base + 8 + 2 * t, col_base + g);
    r[2] = p2(row_base + 2 * t, col_base + 8 + g);
    r[3] = p2(row_base + 8 + 2 * t, col_base + 8 + g);
#endif
}

LF_DEV void q4_gdn_hmma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// Chunked `C = 16` Tensor-Core (`HMMA.16816.F32.BF16`) GDN Prefill (`!ring`, `M >= 16`, `d_state == 128`)!
// Exact WY recurrence with FP32 SMEM state persistence (on-the-fly FP32->BF16 B-operand packing, zero `s_S_bf` smem,
// `s_Q`/`s_U` union -> `31.2 KiB` smem -> guaranteed `3 CTAs/SM` = single wave for all 192 CTAs on 84-SM RTX A6000!),
// plus 100%-coalesced V loads / `delta_out` stores and all-128-thread Step-3 output projection!
// `grid = [n_v_heads, 4, 1], block = [128, 1, 1]` (4 CTAs/head x 32 V-rows/CTA = 128 rows/head!).
extern "C" __global__ __launch_bounds__(128, 3) void q4_gdn_chunk16_tc(const __grid_constant__ Q4GdnArgs a) {
    int h = (int)blockIdx.x;
    int chunk = (int)blockIdx.y; // 0..3
    bool seg_mode = (a.frame[3] & 16u) != 0u;
    int seg_off = 0;
    int seg_len = a.m;
    if (seg_mode) {
        int stab = (int)a.frame[2];
        int s = (int)blockIdx.z;
        seg_off = (int)a.frame[stab + 2 * s];
        seg_len = (int)a.frame[stab + 2 * s + 1];
    }
    if (h >= a.n_v_heads || chunk >= 4 || (a.d_state & 0xFFFF) != 128 || seg_len <= 0) return;

    __shared__ __align__(128) float s_S[32][132];       // 16,896 B (16B aligned + bank-conflict-free float2/float4!)
    __shared__ __align__(128) bf16_t s_K[16][136];      //  4,352 B
    __shared__ __align__(128) union {
        bf16_t q[16][136];                              //  4,352 B (live in Steps 1-2)
        bf16_t u[32][24];                               //  1,536 B (live in Steps 3-4)
    } s_qu;
    __shared__ float s_Sk[16][32];                      //  2,048 B (reused for raw `u` between Steps 3b & 3c)
    __shared__ float s_Qs[16][32];                      //  2,048 B
    __shared__ float s_A[16][16];                       //  1,024 B
    __shared__ float s_QK[16][16];                      //  1,024 B
    __shared__ float s_G[16];
    __shared__ float s_beta[16];
    __shared__ float s_exp_end[16];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool fp16_state = (a.d_state & 0x20000) != 0;

    int khead = h % a.n_k_heads;
    int key_dim = a.n_k_heads * 128;
    int val_dim = a.n_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;
    int j_base = chunk * 32;
    int v_head_off = 2 * key_dim + h * 128;
    float scale = rsqrtf(128.f);

    uint32_t src_slot = a.frame[1];
    int64_t snap_stride4 = (int64_t)a.n_gdn * a.n_v_heads * 128 * 32;
    int64_t base4 = (int64_t)src_slot * snap_stride4 + ((int64_t)a.gdn_idx * a.n_v_heads + h) * 128 * 32;

    // 1. Load initial FP32 state `s_S[32][128]` into SMEM once across all `M / 16` chunks!
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int j = wid * 8 + r;
        *(float4*)&s_S[j][lane * 4] = q4_load_st4(a.gdn_state, base4 + (int64_t)(j_base + j) * 32 + lane, fp16_state);
    }
    __syncthreads();

    auto pack4_bf = [](float4 v) -> uint2 {
        __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        return make_uint2(*(const uint32_t*)&lo, *(const uint32_t*)&hi);
    };
    auto load_s_bf2 = [&](int r, int c) -> uint32_t {
        float2 v = *(const float2*)&s_S[r][c];
        __nv_bfloat162 h2 = __floats2bfloat162_rn(v.x, v.y);
        return *(const uint32_t*)&h2;
    };

    for (int t0 = 0; t0 < seg_len; t0 += 16) {
        int c_len = min(16, seg_len - t0);

        // Load `s_qu.q[16][128]` & `s_K[16][128]`, prefix-sum `s_G[0..15]`, `s_beta[0..15]`, and `s_exp_end[0..15]`
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ti = wid * 4 + r;
            if (ti < c_len) {
                const float* row = a.qkv_silu + (int64_t)(seg_off + t0 + ti) * conv_dim;
                float4 qv = __ldg((const float4*)(row + khead * 128 + lane * 4));
                float4 kv = __ldg((const float4*)(row + key_dim + khead * 128 + lane * 4));
                *(uint2*)&s_qu.q[ti][lane * 4] = pack4_bf(qv);
                *(uint2*)&s_K[ti][lane * 4] = pack4_bf(kv);
            } else {
                *(uint2*)&s_qu.q[ti][lane * 4] = make_uint2(0u, 0u);
                *(uint2*)&s_K[ti][lane * 4] = make_uint2(0u, 0u);
            }
        }
        if (wid == 0 && lane < 16) {
            float gv = (lane < c_len) ? a.gb[(int64_t)(seg_off + t0 + lane) * 2 * a.n_v_heads + h] : 0.f;
            float bv = (lane < c_len) ? a.gb[(int64_t)(seg_off + t0 + lane) * 2 * a.n_v_heads + a.n_v_heads + h] : 0.f;
            float scan = gv;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                float prev = __shfl_up_sync(0x0000ffffu, scan, off);
                if (lane >= off) scan += prev;
            }
            float g_end = __shfl_sync(0x0000ffffu, scan, c_len - 1);
            s_G[lane] = scan;
            s_beta[lane] = bv;
            s_exp_end[lane] = (lane < c_len) ? __expf(g_end - scan) : 0.f;
        }
        __syncthreads();

        // 2. 4-warp parallel Tensor Core pass (on-the-fly FP32->BF16 from bank-conflict-free `s_S[32][132]`!):
        //    Warps 0,1: `S_k = K @ S^T`; Warps 2,3: `Q_s = Q @ S^T`
        {
            const bf16_t* a_mat = (wid < 2) ? &s_K[0][0] : &s_qu.q[0][0];
            int v_off = (wid & 1) * 16;
            float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t af[4];
                q4_gdn_ldsm4_a(af, a_mat, 136, 0, ks * 16);
                uint32_t b0 = load_s_bf2(v_off + g,     ks * 16 + 2 * t);
                uint32_t b1 = load_s_bf2(v_off + g,     ks * 16 + 8 + 2 * t);
                uint32_t b2 = load_s_bf2(v_off + 8 + g, ks * 16 + 2 * t);
                uint32_t b3 = load_s_bf2(v_off + 8 + g, ks * 16 + 8 + 2 * t);
                q4_gdn_hmma(d0, af, b0, b1);
                q4_gdn_hmma(d1, af, b2, b3);
            }
            float (*dst_m)[32] = (wid < 2) ? s_Sk : s_Qs;
            float eg0 = __expf(s_G[g]), eg1 = __expf(s_G[g + 8]);
            dst_m[g][v_off + 2 * t + 0]         = d0[0] * eg0;
            dst_m[g][v_off + 2 * t + 1]         = d0[1] * eg0;
            dst_m[g + 8][v_off + 2 * t + 0]     = d0[2] * eg1;
            dst_m[g + 8][v_off + 2 * t + 1]     = d0[3] * eg1;
            dst_m[g][v_off + 8 + 2 * t + 0]     = d1[0] * eg0;
            dst_m[g][v_off + 8 + 2 * t + 1]     = d1[1] * eg0;
            dst_m[g + 8][v_off + 8 + 2 * t + 0] = d1[2] * eg1;
            dst_m[g + 8][v_off + 8 + 2 * t + 1] = d1[3] * eg1;
        }
        //    All 4 warps active on `KK` (`s_A`) and `QK` (`s_QK`)!
        {
            const bf16_t* a_mat = (wid < 2) ? &s_K[0][0] : &s_qu.q[0][0];
            int col_hi = wid & 1;
            float d0[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t af[4], bf[4];
                q4_gdn_ldsm4_a(af, a_mat, 136, 0, ks * 16);
                q4_gdn_ldsm4_b(bf, &s_K[0][0], 136, 0, ks * 16);
                q4_gdn_hmma(d0, af, col_hi ? bf[2] : bf[0], col_hi ? bf[3] : bf[1]);
            }
            int c0 = col_hi * 8 + 2 * t;
            auto store_tri = [&](int row, int col, float val) {
                if (wid < 2) {
                    s_A[row][col] = (col < row) ? (s_beta[row] * __expf(s_G[row] - s_G[col]) * val) : 0.f;
                } else {
                    s_QK[row][col] = (col <= row) ? (__expf(s_G[row] - s_G[col]) * val) : 0.f;
                }
            };
            store_tri(g, c0 + 0, d0[0]);     store_tri(g, c0 + 1, d0[1]);
            store_tri(g + 8, c0 + 0, d0[2]); store_tri(g + 8, c0 + 1, d0[3]);
        }
        __syncthreads(); // all reads of `s_qu.q` complete; safe to write `s_qu.u`!

        // 3a. Coalesced 128-thread V load: `s_Sk[ti][j] = beta[ti] * (V[ti][j] - Sk[ti][j])`
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ti = wid * 4 + r;
            if (ti < c_len) {
                float v_val = __ldg(a.qkv_silu + (int64_t)(seg_off + t0 + ti) * conv_dim + v_head_off + j_base + lane);
                s_Sk[ti][lane] = s_beta[ti] * (v_val - s_Sk[ti][lane]);
            }
        }
        __syncthreads();

        // 3b. Warp 0 (100% 32-lane utilization = all 32 V-rows!) solves exact 16-step causal recurrence!
        if (wid == 0) {
            float u_reg[16];
            for (int ti = 0; ti < c_len; ++ti) {
                float ut = s_Sk[ti][lane];
                for (int r = 0; r < ti; ++r) {
                    ut = fmaf(-s_A[ti][r], u_reg[r], ut);
                }
                u_reg[ti] = ut;
                s_Sk[ti][lane] = ut;
                s_qu.u[lane][ti] = lf_tobf(ut * s_exp_end[ti]);
            }
            for (int ti = c_len; ti < 16; ++ti) s_qu.u[lane][ti] = lf_tobf(0.f);
        }
        __syncthreads();

        // 3c. All 128 threads compute `O[ti][j] = Qs[ti][j] + sum_{r<=ti} QK[ti][r] * u[r][j]` + 100%-coalesced store!
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ti = wid * 4 + r;
            if (ti < c_len) {
                float ot = s_Qs[ti][lane];
                for (int k = 0; k <= ti; ++k) {
                    ot = fmaf(s_QK[ti][k], s_Sk[k][lane], ot);
                }
                a.delta_out[(int64_t)(seg_off + t0 + ti) * val_dim + h * 128 + j_base + lane] = ot * scale;
            }
        }

        // 4. 4-warp parallel Tensor Core state update: `s_S[32][128] = exp(G_end) * s_S + s_qu.u[32][16] @ s_K[16][128]`
        {
            float dec_end = __expf(s_G[c_len - 1]);
            int wv = wid >> 1; // 0..1 (16 V-rows each)
            int wd = wid & 1;  // 0..1 (64 D-cols each)
            uint32_t af[4];
            q4_gdn_ldsm4_a(af, &s_qu.u[0][0], 24, wv * 16, 0);
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                int db = wd * 64 + dp * 16;
                uint32_t bf[4];
                q4_gdn_ldsm4_bt(bf, &s_K[0][0], 136, 0, db);
                float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
                q4_gdn_hmma(d0, af, bf[0], bf[1]);
                q4_gdn_hmma(d1, af, bf[2], bf[3]);
                int r0 = wv * 16 + g, r1 = r0 + 8;
                s_S[r0][db + 2 * t + 0] = fmaf(s_S[r0][db + 2 * t + 0], dec_end, d0[0]);
                s_S[r0][db + 2 * t + 1] = fmaf(s_S[r0][db + 2 * t + 1], dec_end, d0[1]);
                s_S[r1][db + 2 * t + 0] = fmaf(s_S[r1][db + 2 * t + 0], dec_end, d0[2]);
                s_S[r1][db + 2 * t + 1] = fmaf(s_S[r1][db + 2 * t + 1], dec_end, d0[3]);
                s_S[r0][db + 8 + 2 * t + 0] = fmaf(s_S[r0][db + 8 + 2 * t + 0], dec_end, d1[0]);
                s_S[r0][db + 8 + 2 * t + 1] = fmaf(s_S[r0][db + 8 + 2 * t + 1], dec_end, d1[1]);
                s_S[r1][db + 8 + 2 * t + 0] = fmaf(s_S[r1][db + 8 + 2 * t + 0], dec_end, d1[2]);
                s_S[r1][db + 8 + 2 * t + 1] = fmaf(s_S[r1][db + 8 + 2 * t + 1], dec_end, d1[3]);
            }
        }
        __syncthreads();
    }

    // 5. Write final state back to HBM once (skipped in read-only segmented mode)!
    if (seg_mode) return;
    uint32_t dst_slot_c16 = ((a.frame[3] & 2u) != 0u) ? ((src_slot + 1u) % max(a.frame[2], 1u)) : src_slot;
    int64_t dst_base4_c16 = (int64_t)dst_slot_c16 * snap_stride4 + (int64_t)a.gdn_idx * a.n_v_heads * 128 * 32 + (int64_t)h * 128 * 32;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int j = wid * 8 + r;
        q4_store_st4(a.gdn_state, dst_base4_c16 + (int64_t)(j_base + j) * 32 + lane, *(const float4*)&s_S[j][lane * 4], fp16_state);
    }
}

// ============================================================================
// Two-Pass Chunk-32 WY Tensor-Core GDN Prefill (`q4_gdn_wy32_prep` + `q4_gdn_wy32_scan_ns{2,4}`)
// - Pass 1 (`prep`): ALL `(n_v_heads, n_chunks)` chunks run in parallel across all 82 SMs, solving `U` and `W`
//   across 128 active threads/CTA (100% warp utilization, zero idle lanes).
// - Pass 2 (`scan`): Keeps the entire `S[BV][128]` recurrent state in `32` FP32 registers/thread (ZERO FP32 SMEM
//   state copies!), launches `NS = 2` (48/32 heads -> 96/64 CTAs = 1 wave) or `NS = 4` (24/16 heads -> 96/64 CTAs = 1 wave),
//   and accumulates `S_new = dec * S + D^T @ Kw` directly into `s_reg` via `HMMA.16816.F32.BF16`!
// Workspace layout per `(head, chunk)` in `a.out_bf16`: `WY32_REC_BF16 = 9408` bf16s (`18,816 B`, 128B-aligned):
//   [0..4096) U[32][128] bf16 | [4096..8192) W[32][128] bf16 | [8192..9216) P[32][32] bf16 |
//   [9216..9408) float[96]: g_exp_sc[0..31], g_end_exp[32..63], g_dec_end[64].
// ============================================================================
static constexpr int Q4_WY32_REC_BF16 = 9408;

LF_DEV float2 q4_load_st2(const void* gdn_state, int64_t elem_even, bool fp16_state) {
    if (fp16_state) {
        __half2 h2 = __ldg((const __half2*)((const uint16_t*)gdn_state + elem_even));
        return __half22float2(h2);
    }
    return __ldg((const float2*)((const float*)gdn_state + elem_even));
}

LF_DEV void q4_store_st2(void* gdn_state, int64_t elem_even, float2 v, bool fp16_state) {
    if (fp16_state) {
        *(__half2*)((uint16_t*)gdn_state + elem_even) = __float22half2_rn(v);
    } else {
        *(float2*)((float*)gdn_state + elem_even) = v;
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void q4_gdn_wy32_prep(const __grid_constant__ Q4GdnArgs a) {
    int h = (int)blockIdx.x;
    int c = (int)blockIdx.y;
    int n_chunks = (a.m + 31) >> 5;
    if (h >= a.n_v_heads || c >= n_chunks || (a.d_state & 0xFFFF) != 128) return;

    __shared__ __align__(128) bf16_t s_Q[32][136]; // 8,704 B
    __shared__ __align__(128) bf16_t s_K[32][136]; // 8,704 B
    __shared__ float s_A[32][33];                  // 4,224 B
    __shared__ float s_G[32];
    __shared__ float s_beta[32];
    __shared__ float s_expG[32];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5; // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int t0 = c * 32;
    int c_len = min(32, a.m - t0);
    int khead = h % a.n_k_heads;
    int key_dim = a.n_k_heads * 128;
    int val_dim = a.n_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;
    int v_head_off = 2 * key_dim + h * 128;
    float scale = rsqrtf(128.f);

    bf16_t* rec = a.out_bf16 + ((int64_t)h * n_chunks + c) * Q4_WY32_REC_BF16;
    bf16_t* rec_U = rec + 0;
    bf16_t* rec_W = rec + 4096;
    bf16_t* rec_P = rec + 8192;
    float* rec_g  = (float*)(rec + 9216);

    auto pack4_bf = [](float4 v) -> uint2 {
        __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        return make_uint2(*(const uint32_t*)&lo, *(const uint32_t*)&hi);
    };

    // 1. Load Q[32][128], K[32][128] coalesced + 32-lane warp prefix sum of G[0..31] & beta[0..31]
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int ti = wid * 8 + r;
        if (ti < c_len) {
            const float* row = a.qkv_silu + (int64_t)(t0 + ti) * conv_dim;
            float4 qv = __ldg((const float4*)(row + khead * 128 + lane * 4));
            float4 kv = __ldg((const float4*)(row + key_dim + khead * 128 + lane * 4));
            *(uint2*)&s_Q[ti][lane * 4] = pack4_bf(qv);
            *(uint2*)&s_K[ti][lane * 4] = pack4_bf(kv);
        } else {
            *(uint2*)&s_Q[ti][lane * 4] = make_uint2(0u, 0u);
            *(uint2*)&s_K[ti][lane * 4] = make_uint2(0u, 0u);
        }
    }
    if (wid == 0) {
        float gv = (lane < c_len) ? a.gb[(int64_t)(t0 + lane) * 2 * a.n_v_heads + h] : 0.f;
        float bv = (lane < c_len) ? a.gb[(int64_t)(t0 + lane) * 2 * a.n_v_heads + a.n_v_heads + h] : 0.f;
        float scan = gv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += prev;
        }
        s_G[lane] = scan;
        s_beta[lane] = bv;
        s_expG[lane] = (lane < c_len) ? __expf(scan) : 0.f;
    }
    __syncthreads();

    // 2. 4-warp Tensor-Core KK^T (warps 0,1) & QK^T (warps 2,3) -> `s_A[32][33]` & global `rec_P[32][32]`!
    {
        const bf16_t* a_mat = (wid < 2) ? &s_K[0][0] : &s_Q[0][0];
        int r_base = (wid & 1) * 16;
        float acc[4][4] = {{0.f}};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t af[4], bf0[4], bf1[4];
            q4_gdn_ldsm4_a(af, a_mat, 136, r_base, ks * 16);
            q4_gdn_ldsm4_b(bf0, &s_K[0][0], 136, 0, ks * 16);
            q4_gdn_ldsm4_b(bf1, &s_K[0][0], 136, 16, ks * 16);
            q4_gdn_hmma(acc[0], af, bf0[0], bf0[1]);
            q4_gdn_hmma(acc[1], af, bf0[2], bf0[3]);
            q4_gdn_hmma(acc[2], af, bf1[0], bf1[1]);
            q4_gdn_hmma(acc[3], af, bf1[2], bf1[3]);
        }
        auto store_el = [&](int row, int col, float val) {
            if (wid < 2) {
                s_A[row][col] = (col < row && row < c_len)
                    ? (s_beta[row] * __expf(s_G[row] - s_G[col]) * val)
                    : 0.f;
            } else {
                float pv = (col <= row && row < c_len)
                    ? (scale * __expf(s_G[row] - s_G[col]) * val)
                    : 0.f;
                rec_P[row * 32 + col] = lf_tobf(pv);
            }
        };
        int r0 = r_base + g, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = ni * 8 + 2 * t;
            store_el(r0, c0 + 0, acc[ni][0]); store_el(r0, c0 + 1, acc[ni][1]);
            store_el(r1, c0 + 0, acc[ni][2]); store_el(r1, c0 + 1, acc[ni][3]);
        }
    }
    __syncthreads();

    // 3. ALL 128 threads in parallel (100% coalesced, 0 idle lanes!): forward-substitute `U` then `W`!
    {
        float tmp[32];
        // Pass 3a: U = (I + A)^-1 (diag(beta) * V)
        for (int ti = 0; ti < c_len; ++ti) {
            float v_val = __ldg(a.qkv_silu + (int64_t)(t0 + ti) * conv_dim + v_head_off + tid);
            float ut = s_beta[ti] * v_val;
            for (int r = 0; r < ti; ++r) {
                ut = fmaf(-s_A[ti][r], tmp[r], ut);
            }
            tmp[ti] = ut;
            rec_U[ti * 128 + tid] = lf_tobf(ut);
        }
        for (int ti = c_len; ti < 32; ++ti) rec_U[ti * 128 + tid] = lf_tobf(0.f);

        // Pass 3b: W = (I + A)^-1 (diag(beta * exp(G)) * K) — reads K straight from `s_K` in SMEM!
        for (int ti = 0; ti < c_len; ++ti) {
            float k_val = __bfloat162float(s_K[ti][tid]);
            float wt = (s_beta[ti] * s_expG[ti]) * k_val;
            for (int r = 0; r < ti; ++r) {
                wt = fmaf(-s_A[ti][r], tmp[r], wt);
            }
            tmp[ti] = wt;
            rec_W[ti * 128 + tid] = lf_tobf(wt);
        }
        for (int ti = c_len; ti < 32; ++ti) rec_W[ti * 128 + tid] = lf_tobf(0.f);
    }

    if (wid == 0) {
        float g_end = s_G[c_len - 1];
        rec_g[lane] = s_expG[lane] * scale;
        rec_g[32 + lane] = (lane < c_len) ? __expf(g_end - s_G[lane]) : 0.f;
        if (lane == 0) rec_g[64] = __expf(g_end);
    }
}

template <int NS>
LF_DEV void q4_gdn_wy32_scan_impl(const Q4GdnArgs& a) {
    constexpr int BV = 128 / NS;      // 64 (NS=2) or 32 (NS=4)
    constexpr int NW = (BV / 16) * 2; // 8 warps (NS=2) or 4 warps (NS=4)
    constexpr int NT = NW * 32;       // 256 or 128 threads
    constexpr int D_STR = BV + 8;     // 72 or 40 bf16s (bank-conflict-free for ldmatrix.x4!)

    int h = (int)blockIdx.x;
    int blk_v = (int)blockIdx.y;
    if (h >= a.n_v_heads || blk_v >= NS || (a.d_state & 0xFFFF) != 128 || a.m <= 0) return;

    __shared__ __align__(128) bf16_t s_S_bf[BV][136]; // 17,408 B (NS=2) / 8,704 B (NS=4)
    __shared__ __align__(128) bf16_t s_M[32][136];    //  8,704 B (`W`, then `Q`)
    __shared__ __align__(128) bf16_t s_Kw[32][136];   //  8,704 B (`K * exp(G_end - G)`)
    __shared__ __align__(128) bf16_t s_D[32][D_STR];  //  4,608 B (`U`, then `D`)
    __shared__ __align__(128) bf16_t s_Dt[BV][40];    //  5,120 B (`D^T`)
    __shared__ __align__(128) bf16_t s_P[32][40];     //  2,560 B
    __shared__ float s_g[65];                         //    260 B

    int tid = (int)threadIdx.x;
    if (tid >= NT) return;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool fp16_state = (a.d_state & 0x20000) != 0;

    int khead = h % a.n_k_heads;
    int key_dim = a.n_k_heads * 128;
    int val_dim = a.n_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;
    int j_base = blk_v * BV;
    int n_chunks = (a.m + 31) >> 5;

    uint32_t src_slot = a.frame[1];
    int64_t snap_stride_el = (int64_t)a.n_gdn * a.n_v_heads * 128 * 128;
    int64_t st_base = (int64_t)src_slot * snap_stride_el + ((int64_t)a.gdn_idx * a.n_v_heads + h) * 128 * 128;

    // Warp `(wv, wk)` ownership of `S[BV][128]` directly in `HMMA.16816` `D`-fragment layout (`32` FP32 regs/thread)!
    int wv = wid >> 1;  // 0..(BV/16 - 1)
    int wk = wid & 1;   // 0..1 (64 K-cols each)
    int r0 = wv * 16 + g, r1 = r0 + 8;

    // Warp `(wc, wv2)` ownership of `32 x BV` chunk matrices (`D` and `O`)!
    int wc  = (NS == 2) ? (wid >> 2) : (wid >> 1); // 0..1 (`16` chunk tokens each)
    int wv2 = (NS == 2) ? (wid & 3)  : (wid & 1);  // 0..(BV/16 - 1) (`16` V-rows each)

    // 1. Load initial FP32 recurrent state straight into `s_reg[8][4]` ONCE!
    float s_reg[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int c0 = wk * 64 + ni * 8 + 2 * t;
        float2 v0 = q4_load_st2(a.gdn_state, st_base + (int64_t)(j_base + r0) * 128 + c0, fp16_state);
        float2 v1 = q4_load_st2(a.gdn_state, st_base + (int64_t)(j_base + r1) * 128 + c0, fp16_state);
        s_reg[ni][0] = v0.x; s_reg[ni][1] = v0.y;
        s_reg[ni][2] = v1.x; s_reg[ni][3] = v1.y;
    }

    auto pack4_bf = [](float4 v) -> uint2 {
        __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        return make_uint2(*(const uint32_t*)&lo, *(const uint32_t*)&hi);
    };

    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * 32;
        int c_len = min(32, a.m - t0);
        const bf16_t* rec = a.out_bf16 + ((int64_t)h * n_chunks + c) * Q4_WY32_REC_BF16;
        const bf16_t* rec_U = rec + 0;
        const bf16_t* rec_W = rec + 4096;
        const bf16_t* rec_P = rec + 8192;
        const float*  rec_g = (const float*)(rec + 9216);

        // Phase A: Pack `s_reg -> s_S_bf`, load `W -> s_M`, `U -> s_D`, `P -> s_P`, `Kw -> s_Kw`, `rec_g -> s_g`
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = wk * 64 + ni * 8 + 2 * t;
            __nv_bfloat162 p0 = __floats2bfloat162_rn(s_reg[ni][0], s_reg[ni][1]);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(s_reg[ni][2], s_reg[ni][3]);
            *(uint32_t*)&s_S_bf[r0][c0] = *(const uint32_t*)&p0;
            *(uint32_t*)&s_S_bf[r1][c0] = *(const uint32_t*)&p1;
        }
        if (tid < 65) s_g[tid] = __ldg(rec_g + tid);
        // Load `W[32][128]` (`512` uint4s) -> `s_M`
        for (int i = tid; i < 512; i += NT) {
            int tr = i >> 4, col = (i & 15) * 8;
            *(uint4*)&s_M[tr][col] = __ldg((const uint4*)(rec_W + tr * 128 + col));
        }
        // Load `U[32][BV]` (`32 * (BV/8)` uint4s) -> `s_D`
        for (int i = tid; i < 32 * (BV >> 3); i += NT) {
            int tr = i / (BV >> 3), col = (i % (BV >> 3)) * 8;
            *(uint4*)&s_D[tr][col] = __ldg((const uint4*)(rec_U + tr * 128 + j_base + col));
        }
        // Load `P[32][32]` (`128` uint4s) -> `s_P`
        for (int i = tid; i < 128; i += NT) {
            int tr = i >> 2, col = (i & 3) * 8;
            *(uint4*)&s_P[tr][col] = __ldg((const uint4*)(rec_P + tr * 32 + col));
        }
        // Load `K[32][128]` from `qkv_silu` scaled by `g_end_exp` -> `s_Kw` (`1024` float4s)
        for (int i = tid; i < 1024; i += NT) {
            int tr = i >> 5, col = (i & 31) * 4;
            if (tr < c_len) {
                float ge = __ldg(rec_g + 32 + tr);
                float4 kv = __ldg((const float4*)(a.qkv_silu + (int64_t)(t0 + tr) * conv_dim + key_dim + khead * 128 + col));
                kv.x *= ge; kv.y *= ge; kv.z *= ge; kv.w *= ge;
                *(uint2*)&s_Kw[tr][col] = pack4_bf(kv);
            } else {
                *(uint2*)&s_Kw[tr][col] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // Phase B: `D = U - W @ S^T` (`32 x BV`), written to `s_D` & `s_Dt` (disjoint per warp `(wc, wv2)`!)
        {
            float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t af[4], bf[4];
                q4_gdn_ldsm4_a(af, &s_M[0][0], 136, wc * 16, ks * 16);
                q4_gdn_ldsm4_b(bf, &s_S_bf[0][0], 136, wv2 * 16, ks * 16);
                q4_gdn_hmma(d0, af, bf[0], bf[1]);
                q4_gdn_hmma(d1, af, bf[2], bf[3]);
            }
            int tr0 = wc * 16 + g, tr1 = tr0 + 8;
            int vr0 = wv2 * 16 + 2 * t, vr1 = vr0 + 8;
            auto upd_d = [&](int tr, int vr, float w0, float w1) {
                float u0 = __bfloat162float(s_D[tr][vr + 0]) - w0;
                float u1 = __bfloat162float(s_D[tr][vr + 1]) - w1;
                if (tr >= c_len) { u0 = 0.f; u1 = 0.f; }
                __nv_bfloat162 p = __floats2bfloat162_rn(u0, u1);
                *(uint32_t*)&s_D[tr][vr] = *(const uint32_t*)&p;
                s_Dt[vr + 0][tr] = __float2bfloat16_rn(u0);
                s_Dt[vr + 1][tr] = __float2bfloat16_rn(u1);
            };
            upd_d(tr0, vr0, d0[0], d0[1]);
            upd_d(tr1, vr0, d0[2], d0[3]);
            upd_d(tr0, vr1, d1[0], d1[1]);
            upd_d(tr1, vr1, d1[2], d1[3]);
        }
        __syncthreads();

        // Phase C: Load `Q[32][128]` into `s_M[32][136]` (reusing `W` slot!)
        for (int i = tid; i < 1024; i += NT) {
            int tr = i >> 5, col = (i & 31) * 4;
            if (tr < c_len) {
                float4 qv = __ldg((const float4*)(a.qkv_silu + (int64_t)(t0 + tr) * conv_dim + khead * 128 + col));
                *(uint2*)&s_M[tr][col] = pack4_bf(qv);
            } else {
                *(uint2*)&s_M[tr][col] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // Phase D1: `O = g_exp_sc * (Q @ S^T) + P @ D` -> coalesced `float2` stores to `a.delta_out`!
        {
            float o0[4] = {0.f, 0.f, 0.f, 0.f}, o1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t af[4], bf[4];
                q4_gdn_ldsm4_a(af, &s_M[0][0], 136, wc * 16, ks * 16);
                q4_gdn_ldsm4_b(bf, &s_S_bf[0][0], 136, wv2 * 16, ks * 16);
                q4_gdn_hmma(o0, af, bf[0], bf[1]);
                q4_gdn_hmma(o1, af, bf[2], bf[3]);
            }
            int tr0 = wc * 16 + g, tr1 = tr0 + 8;
            float eg0 = s_g[tr0], eg1 = s_g[tr1];
            o0[0] *= eg0; o0[1] *= eg0; o0[2] *= eg1; o0[3] *= eg1;
            o1[0] *= eg0; o1[1] *= eg0; o1[2] *= eg1; o1[3] *= eg1;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t pf[4], df[4];
                q4_gdn_ldsm4_a(pf, &s_P[0][0], 40, wc * 16, ks * 16);
                q4_gdn_ldsm4_bt(df, &s_D[0][0], D_STR, ks * 16, wv2 * 16);
                q4_gdn_hmma(o0, pf, df[0], df[1]);
                q4_gdn_hmma(o1, pf, df[2], df[3]);
            }
            int vr0 = wv2 * 16 + 2 * t, vr1 = vr0 + 8;
            if (tr0 < c_len) {
                float* row0 = a.delta_out + (int64_t)(t0 + tr0) * val_dim + h * 128 + j_base;
                *(float2*)(row0 + vr0) = make_float2(o0[0], o0[1]);
                *(float2*)(row0 + vr1) = make_float2(o1[0], o1[1]);
            }
            if (tr1 < c_len) {
                float* row1 = a.delta_out + (int64_t)(t0 + tr1) * val_dim + h * 128 + j_base;
                *(float2*)(row1 + vr0) = make_float2(o0[2], o0[3]);
                *(float2*)(row1 + vr1) = make_float2(o1[2], o1[3]);
            }
        }

        // Phase D2: `s_reg = g_dec_end * s_reg + s_Dt @ s_Kw` directly in FP32 registers (ZERO `S` SMEM writes!)
        {
            float dec_end = s_g[64];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                s_reg[ni][0] *= dec_end; s_reg[ni][1] *= dec_end;
                s_reg[ni][2] *= dec_end; s_reg[ni][3] *= dec_end;
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t af[4];
                q4_gdn_ldsm4_a(af, &s_Dt[0][0], 40, wv * 16, ks * 16);
#pragma unroll
                for (int dp = 0; dp < 4; ++dp) {
                    uint32_t bf[4];
                    q4_gdn_ldsm4_bt(bf, &s_Kw[0][0], 136, ks * 16, wk * 64 + dp * 16);
                    q4_gdn_hmma(s_reg[2 * dp + 0], af, bf[0], bf[1]);
                    q4_gdn_hmma(s_reg[2 * dp + 1], af, bf[2], bf[3]);
                }
            }
        }
        if (c + 1 < n_chunks) __syncthreads();
    }

    // Store final state from `s_reg[8][4]` back to HBM ONCE!
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int c0 = wk * 64 + ni * 8 + 2 * t;
        q4_store_st2(a.gdn_state, st_base + (int64_t)(j_base + r0) * 128 + c0, make_float2(s_reg[ni][0], s_reg[ni][1]), fp16_state);
        q4_store_st2(a.gdn_state, st_base + (int64_t)(j_base + r1) * 128 + c0, make_float2(s_reg[ni][2], s_reg[ni][3]), fp16_state);
    }
}

extern "C" __global__ LF_LB_SM121(256, 2, 1) void q4_gdn_wy32_scan_ns2(const __grid_constant__ Q4GdnArgs a) { q4_gdn_wy32_scan_impl<2>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void q4_gdn_wy32_scan_ns4(const __grid_constant__ Q4GdnArgs a) { q4_gdn_wy32_scan_impl<4>(a); }

// GDN per-head `RMSNorm(delta_out, ssm_norm) * sigmoid(z)` -> `out_bf16` + `Q8_1_16` `(out_q8, out_ds)`.
// `grid = [n_v_heads, M, 1], block = [128, 1, 1]` (`d_state == 128`).
LF_KERNEL(q4_gdn_norm_gate_q8, Q4GdnArgs) {
    __shared__ float sm[4];
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (h >= a.n_v_heads || m >= a.m || (a.d_state & 0xFFFF) != 128) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int key_dim = a.n_k_heads * 128;
    int val_dim = a.n_v_heads * 128;
    bool split_qkvz = (a.d_state & 0x10000) != 0;
    int conv_dim = 2 * key_dim + val_dim;
    int qkvz_dim = conv_dim + val_dim;

    int64_t d_off = ((int64_t)m * a.n_v_heads + h) * 128;
    float v = a.delta_out[d_off + tid];
    float ss = lf_warp_sum(v * v);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    bool use_silu_gate = (a.eps < 0.f);
    float pos_eps = fabsf(a.eps);
    float sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.f / 128.f) + pos_eps);

    float zv = split_qkvz
        ? a.qkvz[((int64_t)m * a.n_v_heads + h) * 128 + tid]
        : a.qkvz[(int64_t)m * qkvz_dim + conv_dim + h * 128 + tid];
    float gate_val = use_silu_gate ? lf_silu(zv) : lf_sigmoid(zv);
    float y = (v * sc * a.ssm_norm[tid]) * gate_val;
    int64_t ds_off = ((int64_t)m * a.n_v_heads + h) * 8 + wid * 2;
    q4_warp_store_bf16_q8(y, d_off + wid * 32, ds_off, a.out_bf16, a.out_q8, a.out_ds);
}

// ============================================================================
// 4. Qwen Sparse Attention (`hd = 256`, RoPE-64, Lightning Indexer, Split-K)
// ============================================================================

static constexpr uint32_t Q4_IDX_RAW_RING = 4096u;
static constexpr uint32_t Q4_IDX_RAW_MASK = 4095u;

// Read 3D M-RoPE `(pt, py, px)` for token `m + delta` from `frame` without touching `frame[4..]`
// unless `frame[3] & 0x80000000u` is set (preserving 100% compatibility with 16-byte `d_frame` callers!).
LF_DEV uint3 q4_read_mrope_offset(const uint32_t* frame, int m, int delta, uint32_t default_pos) {
    if ((frame[3] & 0x80000000u) == 0u) return make_uint3(default_pos, default_pos, default_pos);
    uint32_t mode = frame[4];
    if (mode == 2u) {
        int idx = m + delta;
        if (idx >= 0) {
            int b = 8 + idx * 3;
            return make_uint3(frame[b], frame[b + 1], frame[b + 2]);
        }
        uint32_t p = (uint32_t)((int)frame[8] + idx);
        return make_uint3(p, p, p);
    }
    if (mode == 1u) {
        uint32_t p = (uint32_t)((int)frame[5] + m + delta);
        return make_uint3(p, p, p);
    }
    return make_uint3(default_pos, default_pos, default_pos);
}

// Partial NeoX / Interleaved 3D M-RoPE (`sections = [11, 11, 10, 0]`, identical to Vulkan `qwen4_qsa.comp`!).
// When `rp.x == rp.y == rp.z`, degenerates bit-identically to 1D partial NeoX RoPE.
LF_DEV float q4_apply_partial_imrope(float v, int tid, uint3 rp, int n_rot, float base, float* sm_rope) {
    if (tid < n_rot) sm_rope[tid] = v;
    __syncthreads();
    float out_v = v;
    if (tid < n_rot) {
        int half_r = n_rot >> 1;
        int pair = (tid < half_r) ? tid : (tid - half_r);
        uint32_t pos = rp.x;
        int rem = pair % 3;
        if (rem == 1 && pair < 33) pos = rp.y;
        else if (rem == 2 && pair < 30) pos = rp.z;
        float freq = powf(base, -2.f * (float)pair / (float)n_rot);
        float ang = (float)pos * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sm_rope[pair];
        float x1 = sm_rope[pair + half_r];
        out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    __syncthreads();
    return out_v;
}

LF_DEV void q4_store_kv_q8(uint32_t* head_dst, float val, int tid, int wid, int lane, float* sm_d) {
    float amax = lf_warp_max(fabsf(val));
    float d_f16 = __half2float(__float2half(amax / 127.f));
    float inv = (d_f16 > 0.f) ? (1.f / d_f16) : 0.f;
    int q = max(-127, min(127, __float2int_rn(val * inv)));
    int q1 = __shfl_xor_sync(0xffffffffu, q, 1);
    int q2 = __shfl_xor_sync(0xffffffffu, q, 2);
    int q3 = __shfl_xor_sync(0xffffffffu, q1, 2);
    if ((lane & 3) == 0) {
        uint32_t packed = ((uint32_t)q & 0xFFu)
                        | (((uint32_t)q1 & 0xFFu) << 8)
                        | (((uint32_t)q2 & 0xFFu) << 16)
                        | (((uint32_t)q3 & 0xFFu) << 24);
        head_dst[4 + wid * 8 + (lane >> 2)] = packed;
    }
    if (lane == 0) sm_d[wid] = d_f16;
    __syncthreads();
    if (tid < 4) {
        head_dst[tid] = q4_pack_half2(sm_d[tid * 2], sm_d[tid * 2 + 1]);
    }
    __syncthreads();
}

LF_DEV float q4_load_kv_elem(const uint32_t* head_src, int tid, int wid, bool kv_q8) {
    if (!kv_q8) {
        float2 p = q4_unpack_half2(head_src[tid >> 1]);
        return ((tid & 1) != 0) ? p.y : p.x;
    }
    float2 ds = q4_unpack_half2(head_src[wid >> 1]);
    float d = ((wid & 1) != 0) ? ds.y : ds.x;
    uint32_t pk = head_src[4 + (tid >> 2)];
    int8_t q = (int8_t)((pk >> (8 * (tid & 3))) & 0xFFu);
    return (float)q * d;
}

// QSA Q/Gate/K/V prep: de-interleave `[q|gate]`, RMSNorm Q & K, partial NeoX RoPE-64, `F16` or `Q8_0` KV cache write.
// `split_k_and_flags`: bit 16 = `kv_q8`, bit 17 = `kv_only`.
// `grid = [n_head + n_kv, M, 1], block = [256, 1, 1]` (`hd == 256`).
LF_KERNEL(q4_qsa_prep, Q4QsaArgs) {
    __shared__ float sm[8];
    // Separate from `sm` (RMSNorm reduction) so warps cannot race into Q8 KV scale staging.
    __shared__ float sm_kv[8];
    __shared__ float sm_rope[64];
    lf_pdl_wait();
    int wg = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (m >= a.m || a.hd != 256) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t sl = a.row_slot ? (uint32_t)__ldg(a.row_slot + m) : a.frame[1];
    bool tree_mode = !a.row_pos && ((a.frame[3] & 8u) != 0u);
    bool seg_mode = !a.row_pos && ((a.frame[3] & 16u) != 0u);
    uint32_t phys_pos = a.row_pos ? (uint32_t)__ldg(a.row_pos + m) : a.frame[0] + (uint32_t)m;
    uint32_t rope_pos = tree_mode ? (a.frame[0] + a.frame[20 + m]) : (seg_mode ? a.frame[4 + m] : phys_pos);
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    bool kv_only = (a.split_k_and_flags & 0x20000) != 0;

    if (wg < a.n_head) {
        if (kv_only) { lf_pdl_launch(); return; }
        int h = wg;
        int64_t in_base = ((int64_t)m * a.n_head + h) * 512;
        int64_t out_base = ((int64_t)m * a.n_head + h) * 256;
        float qv = a.q_gate[in_base + tid];
        a.gate_out[out_base + tid] = a.q_gate[in_base + 256 + tid];
        float ss = lf_warp_sum(qv * qv);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = (lane < 8) ? sm[lane] : 0.f;
        float sc = rsqrtf(lf_warp_sum(tot) * (1.f / 256.f) + a.eps);
        qv = qv * sc * a.qk_norms[tid];
        qv = q4_apply_partial_imrope(qv, tid, q4_read_mrope_offset(a.frame, m, 0, rope_pos), a.n_rot, a.rope_base, sm_rope);
        a.q_out[out_base + tid] = qv;
    } else if (wg < a.n_head + a.n_kv) {
        int h = wg - a.n_head;
        float kv, vv;
        if (a.v_in != nullptr) {
            int64_t in_base = ((int64_t)m * a.n_kv + h) * 256;
            kv = a.k_in[in_base + tid];
            vv = a.v_in[in_base + tid];
        } else {
            int64_t row_base = (int64_t)m * (2 * a.n_kv) * 256;
            kv = a.k_in[row_base + (int64_t)h * 256 + tid];
            vv = a.k_in[row_base + (int64_t)(a.n_kv + h) * 256 + tid];
        }
        float ss = lf_warp_sum(kv * kv);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = (lane < 8) ? sm[lane] : 0.f;
        float sc = rsqrtf(lf_warp_sum(tot) * (1.f / 256.f) + a.eps);
        kv = kv * sc * a.qk_norms[256 + tid];
        kv = q4_apply_partial_imrope(kv, tid, q4_read_mrope_offset(a.frame, m, 0, rope_pos), a.n_rot, a.rope_base, sm_rope);
        if (!kv_q8) {
            float kv_hi = __shfl_xor_sync(0xffffffffu, kv, 1);
            float vv_hi = __shfl_xor_sync(0xffffffffu, vv, 1);
            if ((tid & 1) == 0) {
                int64_t slot_stride = 2LL * a.n_kv * 128;
                int64_t base = ((int64_t)a.layer * a.ctx + phys_pos) * slot_stride + (int64_t)sl * a.kv_slot_stride;
                a.kv_cache[base + (int64_t)h * 128 + (tid >> 1)] = q4_pack_half2(kv, kv_hi);
                a.kv_cache[base + (int64_t)(a.n_kv + h) * 128 + (tid >> 1)] = q4_pack_half2(vv, vv_hi);
            }
        } else {
            int64_t slot_stride = 2LL * a.n_kv * 68;
            int64_t base = ((int64_t)a.layer * a.ctx + phys_pos) * slot_stride + (int64_t)sl * a.kv_slot_stride;
            q4_store_kv_q8(a.kv_cache + base + (int64_t)h * 68, kv, tid, wid, lane, sm_kv);
            q4_store_kv_q8(a.kv_cache + base + (int64_t)(a.n_kv + h) * 68, vv, tid, wid, lane, sm_kv);
        }
    }
    lf_pdl_launch();
}

// Lightning Indexer prep: RMSNorm + RoPE `idx_q`, store raw F16 `idx_k` into `4096`-ring, and pool completed 4-token blocks!
// Wave 4E: Embarrassingly-parallel QSA Lightning Indexer prep (`8 <= a.m <= 2048`, `idx_hd == 128`).
// Eliminates `q4_qsa_idx_prep`'s 5-CTA serial `for (m = 0..M)` bottleneck (`729 us` -> `~15 us` at `m=1024`!).
// Race-free proof: `Q4_IDX_RAW_RING == 4096`, so for `a.m <= 2048` the prior-chunk slots `(pos0 - 3 .. pos0 - 1) & 4095`
// read by the first partial pool block are mathematically disjoint from the trailing slots `(pos0 + m) & 4095` written here.
// `grid = [M, idx_n_head + 1, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 8) void q4_qsa_idx_prep_par(const __grid_constant__ Q4QsaArgs a) {
    lf_pdl_wait();
    __shared__ float sm[4];
    __shared__ float sm_rope[64];
    int m = (int)blockIdx.x;
    int wg = (int)blockIdx.y;
    if (a.idx_hd != 128 || m >= a.m || a.m <= 0 || a.m > 2048) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t pos0 = a.frame[0];
    uint32_t pos = pos0 + (uint32_t)m;
    bool kv_only = (a.split_k_and_flags & 0x20000) != 0;

    if (wg < a.idx_n_head) {
        if (kv_only) { lf_pdl_launch(); return; }
        int64_t off = ((int64_t)m * a.idx_n_head + wg) * 128;
        float qv = a.idx_q[off + tid];
        float ss = lf_warp_sum(qv * qv);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.f / 128.f) + a.eps);
        qv = qv * sc * __ldg(a.idx_norms + tid);
        qv = q4_apply_partial_imrope(qv, tid, q4_read_mrope_offset(a.frame, m, 0, pos), a.n_rot, a.rope_base, sm_rope);
        a.idx_q[off + tid] = qv;
    } else if (wg == a.idx_n_head) {
        int64_t raw_layer_off = (int64_t)a.layer * Q4_IDX_RAW_RING * 64;
        int64_t pool_layer_off = (int64_t)a.layer * (a.ctx >> 2) * 64;
        // 1. Only the trailing `<= 4` tokens need to populate `idx_raw` for the next chunk!
        if (m >= a.m - 4) {
            float kv = a.idx_k_in[(int64_t)m * 128 + tid];
            float kv_hi = __shfl_xor_sync(0xffffffffu, kv, 1);
            if ((tid & 1) == 0) {
                a.idx_raw[raw_layer_off + (pos & Q4_IDX_RAW_MASK) * 64 + (tid >> 1)] = q4_pack_half2(kv, kv_hi);
            }
        }
        // 2. Every completed 4-token pool block `(pos & 3) == 3` pools directly from `idx_k_in` (+ prior `idx_raw` if `mk < 0`)!
        if ((pos & 3u) == 3u) {
            uint32_t b_start = pos - 3u;
            int pair_idx = tid >> 1;
            bool is_hi = (tid & 1) != 0;
            float avg = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int mk = m - 3 + k;
                if (mk >= 0) {
                    // Match `idx_raw` half-precision rounding for bit-exact parity with `q4_qsa_idx_prep`!
                    float kv_f = __half2float(__float2half(a.idx_k_in[(int64_t)mk * 128 + tid]));
                    avg += kv_f;
                } else {
                    float2 p = q4_unpack_half2(a.idx_raw[raw_layer_off + ((b_start + (uint32_t)k) & Q4_IDX_RAW_MASK) * 64 + pair_idx]);
                    avg += is_hi ? p.y : p.x;
                }
            }
            avg *= 0.25f;
            float ss = lf_warp_sum(avg * avg);
            if (lane == 0) sm[wid] = ss;
            __syncthreads();
            float sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.f / 128.f) + a.eps);
            avg = avg * sc * __ldg(a.idx_norms + 128 + tid);
            avg = q4_apply_partial_imrope(avg, tid, q4_read_mrope_offset(a.frame, m, -3, b_start), a.n_rot, a.rope_base, sm_rope);
            float a_hi = __shfl_xor_sync(0xffffffffu, avg, 1);
            if ((tid & 1) == 0) {
                a.idx_pool[pool_layer_off + (b_start >> 2) * 64 + (tid >> 1)] = q4_pack_half2(avg, a_hi);
            }
        }
    }
    lf_pdl_launch();
}

// `grid = [idx_n_head + 1, 1, 1]` single-slot, or `[idx_n_head + 1, B, 1]` with `row_slot`/`row_pos`
// (batched multi-slot decode; `a.kv_slot_stride` carries `n_qsa` layers per slot).
LF_KERNEL(q4_qsa_idx_prep, Q4QsaArgs) {
    __shared__ float sm[4];
    __shared__ float sm_rope[64];
    lf_pdl_wait();
    int wg = (int)blockIdx.x;
    if (a.idx_hd != 128 || a.m <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    bool batched_row = (a.row_slot != nullptr);
    int m_start = batched_row ? (int)blockIdx.y : 0;
    int m_end = batched_row ? (m_start + 1) : a.m;
    if (m_start >= a.m) { lf_pdl_launch(); return; }
    uint32_t pos0 = batched_row ? 0u : a.frame[0];
    bool kv_only = (a.split_k_and_flags & 0x20000) != 0;

    if (wg < a.idx_n_head) {
        if (kv_only) { lf_pdl_launch(); return; }
        if (!batched_row && wg == 0 && (a.split_k_and_flags & 0x40000) != 0 && a.m <= 4) {
            int max_pool = a.ctx >> 2;
            uint32_t* g_sc = (uint32_t*)(a.idx_scores + (int64_t)a.m * max_pool);
            int total_z = a.m * 392;
            for (int zi = tid; zi < total_z; zi += 128) g_sc[zi] = 0u;
        }
        int h = wg;
        for (int m = m_start; m < m_end; ++m) {
            uint32_t pos = batched_row ? (uint32_t)__ldg(a.row_pos + m) : (pos0 + (uint32_t)m);
            int64_t off = ((int64_t)m * a.idx_n_head + h) * 128;
            float qv = a.idx_q[off + tid];
            float ss = lf_warp_sum(qv * qv);
            if (lane == 0) sm[wid] = ss;
            __syncthreads();
            float sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.f / 128.f) + a.eps);
            qv = qv * sc * a.idx_norms[tid];
            qv = q4_apply_partial_imrope(qv, tid, q4_read_mrope_offset(a.frame, m, 0, pos), a.n_rot, a.rope_base, sm_rope);
            a.idx_q[off + tid] = qv;
        }
    } else if (wg == a.idx_n_head) {
        int64_t layer_idx = batched_row ? ((int64_t)__ldg(a.row_slot + m_start) * a.kv_slot_stride + a.layer) : (int64_t)a.layer;
        int64_t raw_layer_off = layer_idx * Q4_IDX_RAW_RING * 64;
        int64_t pool_layer_off = layer_idx * (a.ctx >> 2) * 64;
        for (int m = m_start; m < m_end; ++m) {
            uint32_t pos = batched_row ? (uint32_t)__ldg(a.row_pos + m) : (pos0 + (uint32_t)m);
            float kv = a.idx_k_in[(int64_t)m * 128 + tid];
            float kv_hi = __shfl_xor_sync(0xffffffffu, kv, 1);
            if ((tid & 1) == 0) {
                a.idx_raw[raw_layer_off + (pos & Q4_IDX_RAW_MASK) * 64 + (tid >> 1)] = q4_pack_half2(kv, kv_hi);
            }
            __threadfence_block();
            __syncthreads();
            if ((pos & 3u) == 3u) {
                uint32_t b_start = pos - 3u;
                int pair_idx = tid >> 1;
                bool is_hi = (tid & 1) != 0;
                float avg = 0.f;
#pragma unroll
                for (uint32_t k = 0; k < 4; ++k) {
                    float2 p = q4_unpack_half2(a.idx_raw[raw_layer_off + ((b_start + k) & Q4_IDX_RAW_MASK) * 64 + pair_idx]);
                    avg += is_hi ? p.y : p.x;
                }
                avg *= 0.25f;
                float ss = lf_warp_sum(avg * avg);
                if (lane == 0) sm[wid] = ss;
                __syncthreads();
                float sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.f / 128.f) + a.eps);
                avg = avg * sc * a.idx_norms[128 + tid];
                avg = q4_apply_partial_imrope(avg, tid, q4_read_mrope_offset(a.frame, m, -3, b_start), a.n_rot, a.rope_base, sm_rope);
                float a_hi = __shfl_xor_sync(0xffffffffu, avg, 1);
                if ((tid & 1) == 0) {
                    a.idx_pool[pool_layer_off + (b_start >> 2) * 64 + (tid >> 1)] = q4_pack_half2(avg, a_hi);
                }
                __syncthreads();
            }
        }
    }
    lf_pdl_launch();
}

// Score pooled 4-token blocks across all `M` tokens sharing ONE `idx_pool` load!
// Grid-stride safe (`grid = [min(ceil((ctx / 4) / 8), 328), 1, 1]` single-slot, or `[..., B, 1]` with `row_slot`/`row_pos`).
LF_KERNEL(q4_qsa_idx_score, Q4QsaArgs) {
    lf_pdl_wait();
    if (a.m <= 0 || a.idx_hd != 128) { lf_pdl_launch(); return; }

    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    uint32_t blk_start = (uint32_t)blockIdx.x * 8u + (uint32_t)wid;
    uint32_t blk_step = (uint32_t)gridDim.x * 8u;
    int max_pool = a.ctx >> 2;
    float inv_sqrt_idx = rsqrtf(128.f);

    if (a.row_slot != nullptr) {
        int m = (int)blockIdx.y;
        if (m >= a.m) { lf_pdl_launch(); return; }
        uint32_t pos = (uint32_t)__ldg(a.row_pos + m);
        uint32_t n_pool = (pos + 1u) >> 2;
        if (n_pool <= (uint32_t)a.top_blk) { lf_pdl_launch(); return; }
        int64_t layer_idx = (int64_t)__ldg(a.row_slot + m) * a.kv_slot_stride + a.layer;
        for (uint32_t blk = blk_start; blk < n_pool; blk += blk_step) {
            int64_t k_off = (layer_idx * max_pool + blk) * 64 + lane * 2;
            uint2 kp_u2 = __ldg((const uint2*)(a.idx_pool + k_off));
            float2 kp0 = q4_unpack_half2(kp_u2.x);
            float2 kp1 = q4_unpack_half2(kp_u2.y);
            float score = 0.f;
            for (int h = 0; h < a.idx_n_head; ++h) {
                float4 qv = __ldg((const float4*)(a.idx_q + ((int64_t)m * a.idx_n_head + h) * 128 + lane * 4));
                float d = fmaf(qv.x, kp0.x, fmaf(qv.y, kp0.y, fmaf(qv.z, kp1.x, qv.w * kp1.y)));
                d = lf_warp_sum(d);
                score += fmaxf(d, 0.f);
            }
            if (lane == 0) {
                a.idx_scores[(int64_t)m * max_pool + blk] = score * inv_sqrt_idx;
            }
        }
        lf_pdl_launch();
        return;
    }

    uint32_t pos_max = a.frame[0] + (uint32_t)a.m - 1u;
    uint32_t n_pool_max = (pos_max + 1u) >> 2;
    if (n_pool_max <= (uint32_t)a.top_blk) { lf_pdl_launch(); return; }

    for (uint32_t blk = blk_start; blk < n_pool_max; blk += blk_step) {
        int64_t k_off = ((int64_t)a.layer * max_pool + blk) * 64 + lane * 2;
        uint2 kp_u2 = __ldg((const uint2*)(a.idx_pool + k_off));
        float2 kp0 = q4_unpack_half2(kp_u2.x);
        float2 kp1 = q4_unpack_half2(kp_u2.y);

        for (int m = 0; m < a.m; ++m) {
            uint32_t n_pool = (a.frame[0] + (uint32_t)m + 1u) >> 2;
            if (n_pool > (uint32_t)a.top_blk && blk < n_pool) {
                float score = 0.f;
                for (int h = 0; h < a.idx_n_head; ++h) {
                    float4 qv = __ldg((const float4*)(a.idx_q + ((int64_t)m * a.idx_n_head + h) * 128 + lane * 4));
                    float d = fmaf(qv.x, kp0.x, fmaf(qv.y, kp0.y, fmaf(qv.z, kp1.x, qv.w * kp1.y)));
                    d = lf_warp_sum(d);
                    score += fmaxf(d, 0.f);
                }
                if (lane == 0) {
                    a.idx_scores[(int64_t)m * max_pool + blk] = score * inv_sqrt_idx;
                }
            }
        }
    }
    lf_pdl_launch();
}

// R2-3B: Shared-Q grid-stride `idx_score` storing `uint16_t` FP16 scores + fused coarse radix histogram (`m <= 4, idx_n_head <= 4`).
// `grid = [min(ceil((ctx / 4) / 8), 328), 1, 1], block = [256, 1, 1]`.
// Scratch layout at `(uint32_t*)(a.idx_scores + a.m * max_pool)`, stride 392 u32/token:
//   [0..256) g_hist_hi, [256..384) g_hist_lo, [384] g_wr, [385] g_wr_eq.
extern "C" __global__ __launch_bounds__(256, 4) void q4_qsa_idx_score_fast(const __grid_constant__ Q4QsaArgs a) {
    if (a.m <= 0 || a.m > 4 || a.idx_hd != 128 || a.idx_n_head > 4) return;
    uint32_t pos_max = a.frame[0] + (uint32_t)a.m - 1u;
    uint32_t n_pool_max = (pos_max + 1u) >> 2;
    if (n_pool_max <= (uint32_t)a.top_blk) return;

    __shared__ float4 s_q[4][4][32];
    __shared__ uint32_t s_hist[4][256];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    for (int m = 0; m < a.m; ++m) {
        s_hist[m][tid] = 0u;
    }
    int total_q4 = a.m * a.idx_n_head * 32;
    for (int qi = tid; qi < total_q4; qi += 256) {
        int qm = qi / (a.idx_n_head * 32);
        int rem = qi - qm * (a.idx_n_head * 32);
        int qh = rem >> 5;
        int ql = rem & 31;
        s_q[qm][qh][ql] = __ldg((const float4*)(a.idx_q + ((int64_t)qm * a.idx_n_head + qh) * 128 + ql * 4));
    }
    __syncthreads();

    uint32_t blk_start = (uint32_t)blockIdx.x * 8u + (uint32_t)wid;
    uint32_t blk_step = (uint32_t)gridDim.x * 8u;
    int max_pool = a.ctx >> 2;
    float inv_sqrt_idx = rsqrtf(128.f);
    uint16_t* scores16 = (uint16_t*)a.idx_scores;

    for (uint32_t blk = blk_start; blk < n_pool_max; blk += blk_step) {
        int64_t k_off = ((int64_t)a.layer * max_pool + blk) * 64 + lane * 2;
        uint2 kp_u2;
        asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                     : "=r"(kp_u2.x), "=r"(kp_u2.y)
                     : "l"(a.idx_pool + k_off));
        float2 kp0 = q4_unpack_half2(kp_u2.x);
        float2 kp1 = q4_unpack_half2(kp_u2.y);

        for (int m = 0; m < a.m; ++m) {
            uint32_t n_pool = (a.frame[0] + (uint32_t)m + 1u) >> 2;
            if (n_pool > (uint32_t)a.top_blk && blk < n_pool) {
                float score = 0.f;
                for (int h = 0; h < a.idx_n_head; ++h) {
                    float4 qv = s_q[m][h][lane];
                    float d = fmaf(qv.x, kp0.x, fmaf(qv.y, kp0.y, fmaf(qv.z, kp1.x, qv.w * kp1.y)));
                    d = lf_warp_sum(d);
                    score += fmaxf(d, 0.f);
                }
                if (lane == 0) {
                    uint16_t h16 = __half_as_ushort(__float2half(score * inv_sqrt_idx)) & 0x7FFFu;
                    scores16[(int64_t)m * max_pool + blk] = h16;
                    if (h16 != 0u) atomicAdd(&s_hist[m][h16 >> 7], 1u);
                }
            }
        }
    }
    __syncthreads();

    uint32_t* g_sc = (uint32_t*)(a.idx_scores + (int64_t)a.m * max_pool);
    for (int m = 0; m < a.m; ++m) {
        uint32_t c = s_hist[m][tid];
        if (c != 0u) atomicAdd(&g_sc[m * 392 + tid], c);
    }
}

// R2-3B: Multi-CTA Radix Top-K Stage 1 (`grid = [32, M, 1], block = [256, 1, 1]`):
// Finds coarse `piv_hi`, immediately scatters all `hi > piv_hi` into `idx_sel`, and builds fine `g_hist_lo[128]`.
extern "C" __global__ __launch_bounds__(256, 4) void q4_qsa_idx_topk_stage1(const __grid_constant__ Q4QsaArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.m || a.m > 4) return;
    uint32_t pos = a.frame[0] + (uint32_t)m;
    uint32_t n_pool = (pos + 1u) >> 2;
    uint32_t top_k = (uint32_t)a.top_blk;
    if (n_pool <= top_k) return;

    __shared__ uint32_t sm_h[256];
    __shared__ uint32_t sm_lo[128];
    __shared__ uint32_t sm_piv_hi;

    int tid = (int)threadIdx.x;
    int max_pool = a.ctx >> 2;
    uint32_t* g_sc = (uint32_t*)(a.idx_scores + (int64_t)a.m * max_pool) + m * 392;

    sm_h[tid] = g_sc[tid];
    if (tid < 128) sm_lo[tid] = 0u;
    __syncthreads();

    if (tid == 0) {
        uint32_t nz_tot = 0u;
        for (int i = 0; i < 256; ++i) nz_tot += sm_h[i];
        sm_h[0] += (n_pool - nz_tot);
        uint32_t acc = 0u, piv = 0u;
        for (int i = 255; i >= 0; --i) {
            uint32_t c = sm_h[i];
            if (acc + c >= top_k) { piv = (uint32_t)i; break; }
            acc += c;
        }
        sm_piv_hi = piv;
    }
    __syncthreads();

    uint32_t piv_hi = sm_piv_hi;
    const uint16_t* scores16 = ((const uint16_t*)a.idx_scores) + (int64_t)m * max_pool;
    uint32_t* dst = a.idx_sel + (int64_t)m * top_k;
    uint32_t* g_wr = g_sc + 384;

    uint32_t b_start = (uint32_t)blockIdx.x * 256u + (uint32_t)tid;
    uint32_t b_step = (uint32_t)gridDim.x * 256u;
    for (uint32_t b = b_start; b < n_pool; b += b_step) {
        uint32_t h16 = (uint32_t)__ldg(scores16 + b);
        uint32_t hi = h16 >> 7;
        if (hi > piv_hi) {
            uint32_t idx = atomicAdd(g_wr, 1u);
            if (idx < top_k) dst[idx] = b;
        } else if (h16 != 0u && hi == piv_hi) {
            atomicAdd(&sm_lo[h16 & 127u], 1u);
        }
    }
    __syncthreads();

    if (tid < 128) {
        uint32_t c = sm_lo[tid];
        if (c != 0u) atomicAdd(&g_sc[256 + tid], c);
    }
}

// R2-3B: Multi-CTA Radix Top-K Stage 2 (`grid = [32, M, 1], block = [256, 1, 1]`):
// Finds exact `piv = (piv_hi << 7) | piv_lo` and `n_gt`, scatters `> piv` via `g_wr` and `== piv` via `n_gt + g_wr_eq`.
extern "C" __global__ __launch_bounds__(256, 4) void q4_qsa_idx_topk_stage2(const __grid_constant__ Q4QsaArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.m || a.m > 4) return;
    uint32_t pos = a.frame[0] + (uint32_t)m;
    uint32_t n_pool = (pos + 1u) >> 2;
    uint32_t top_k = (uint32_t)a.top_blk;
    if (n_pool <= top_k) return;

    __shared__ uint32_t sm_h[256];
    __shared__ uint32_t sm_lo[128];
    __shared__ uint32_t sm_piv_hi;
    __shared__ uint32_t sm_piv;
    __shared__ uint32_t sm_ngt;

    int tid = (int)threadIdx.x;
    int max_pool = a.ctx >> 2;
    uint32_t* g_sc = (uint32_t*)(a.idx_scores + (int64_t)a.m * max_pool) + m * 392;

    sm_h[tid] = g_sc[tid];
    if (tid < 128) sm_lo[tid] = g_sc[256 + tid];
    __syncthreads();

    if (tid == 0) {
        uint32_t nz_tot = 0u;
        for (int i = 0; i < 256; ++i) nz_tot += sm_h[i];
        uint32_t z_cnt = n_pool - nz_tot;
        sm_h[0] += z_cnt;
        uint32_t acc_hi = 0u, piv_hi = 0u;
        for (int i = 255; i >= 0; --i) {
            uint32_t c = sm_h[i];
            if (acc_hi + c >= top_k) { piv_hi = (uint32_t)i; break; }
            acc_hi += c;
        }
        uint32_t rem_hi = top_k - acc_hi;
        if (piv_hi == 0u) sm_lo[0] += z_cnt;
        uint32_t acc_lo = 0u, piv_lo = 0u;
        for (int i = 127; i >= 0; --i) {
            uint32_t c = sm_lo[i];
            if (acc_lo + c >= rem_hi) { piv_lo = (uint32_t)i; break; }
            acc_lo += c;
        }
        sm_piv_hi = piv_hi;
        sm_piv = (piv_hi << 7) | piv_lo;
        sm_ngt = acc_hi + acc_lo;
    }
    __syncthreads();

    uint32_t piv_hi = sm_piv_hi;
    uint32_t piv = sm_piv;
    uint32_t n_gt = sm_ngt;
    const uint16_t* scores16 = ((const uint16_t*)a.idx_scores) + (int64_t)m * max_pool;
    uint32_t* dst = a.idx_sel + (int64_t)m * top_k;
    uint32_t* g_wr = g_sc + 384;
    uint32_t* g_wr_eq = g_sc + 385;

    uint32_t b_start = (uint32_t)blockIdx.x * 256u + (uint32_t)tid;
    uint32_t b_step = (uint32_t)gridDim.x * 256u;
    for (uint32_t b = b_start; b < n_pool; b += b_step) {
        uint32_t h16 = (uint32_t)__ldg(scores16 + b);
        if ((h16 >> 7) == piv_hi && h16 > piv) {
            uint32_t idx = atomicAdd(g_wr, 1u);
            if (idx < top_k) dst[idx] = b;
        } else if (h16 == piv) {
            uint32_t idx = n_gt + atomicAdd(g_wr_eq, 1u);
            if (idx < top_k) dst[idx] = b;
        }
    }
}

LF_DEV uint32_t q4_idx_score_bits(float v) {
    return (uint32_t)(__half_as_ushort(__float2half(fmaxf(v, 0.f))) & 0x7FFFu);
}

LF_DEV uint32_t q4_idx_score_bits(uint16_t v) {
    return (uint32_t)v;
}

template <typename Score>
LF_DEV void q4_emit_idx_topk(const Score* scores, uint32_t n_pool, uint32_t top_k,
                             uint32_t piv, uint32_t rem_eq, uint32_t* dst) {
    __shared__ uint32_t sm_wcnt[2][8];
    __shared__ uint32_t sm_eq_cnt[2][8];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t wr = 0u;
    uint32_t eq_seen = 0u;
    uint32_t lane_mask = (1u << lane) - 1u;
    uint32_t chunk = 0u;
    for (uint32_t base = 0u; base < n_pool && wr < top_k; base += 256u, ++chunk) {
        uint32_t b = base + (uint32_t)tid;
        bool in_b = (b < n_pool);
        uint32_t h16 = in_b ? q4_idx_score_bits(scores[b]) : 0u;
        bool is_gt = in_b && (h16 > piv);
        bool is_eq = in_b && (h16 == piv);

        uint32_t buf = chunk & 1u;
        uint32_t eq_m = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) sm_eq_cnt[buf][wid] = __popc(eq_m);
        __syncthreads();
        uint32_t eq_pre = 0u, eq_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t c = sm_eq_cnt[buf][w];
            eq_tot += c;
            eq_pre += (w < wid) ? c : 0u;
        }
        uint32_t eq_rank = eq_seen + eq_pre + (uint32_t)__popc(eq_m & lane_mask);
        bool take = is_gt || (is_eq && eq_rank < rem_eq);

        uint32_t tk_m = __ballot_sync(0xffffffffu, take);
        if (lane == 0) sm_wcnt[buf][wid] = __popc(tk_m);
        __syncthreads();
        uint32_t tk_pre = 0u, tk_tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t c = sm_wcnt[buf][w];
            tk_tot += c;
            tk_pre += (w < wid) ? c : 0u;
        }
        if (take) {
            uint32_t out_idx = wr + tk_pre + (uint32_t)__popc(tk_m & lane_mask);
            if (out_idx < top_k) dst[out_idx] = b;
        }
        wr += tk_tot;
        eq_seen += eq_tot;
    }
}

// O(N) 3-Pass FP16 Radix Top-K block selector (`K = top_blk = 512`), 100% deterministic & strictly ascending!
// `grid = [1, M, 1], block = [256, 1, 1]`.
// Perf: per-warp smem histograms (8x fewer atomic conflicts) + redundant-scan emit (2 barriers/chunk, was 5).
LF_KERNEL(q4_qsa_idx_topk, Q4QsaArgs) {
    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_hist_w[8][256];
    __shared__ uint32_t sm_piv_hi;
    __shared__ uint32_t sm_rem_hi;
    __shared__ uint32_t sm_piv_u16;
    __shared__ uint32_t sm_rem_eq;

    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) { lf_pdl_launch(); return; }
    uint32_t pos = a.row_pos ? (uint32_t)__ldg(a.row_pos + m) : (a.frame[0] + (uint32_t)m);
    uint32_t n_pool = (pos + 1u) >> 2;
    uint32_t top_k = (uint32_t)a.top_blk;
    if (n_pool <= top_k) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int max_pool = a.ctx >> 2;
    const float* scores = a.idx_scores + (int64_t)m * max_pool;

    #pragma unroll
    for (int i = tid; i < 8 * 256; i += 256) ((uint32_t*)sm_hist_w)[i] = 0u;
    __syncthreads();
    #pragma unroll 4
    for (uint32_t b = (uint32_t)tid; b < n_pool; b += 256u) {
        uint16_t h16 = __half_as_ushort(__float2half(fmaxf(scores[b], 0.f))) & 0x7FFFu;
        if (h16 != 0u) {
            atomicAdd(&sm_hist_w[wid][h16 >> 7], 1u);
        }
    }
    __syncthreads();
    if (tid < 256) {
        uint32_t s = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm_hist_w[w][tid];
        sm_hist[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t nz_tot = 0u;
        for (int i = 0; i < 256; ++i) nz_tot += sm_hist[i];
        sm_hist[0] += (n_pool - nz_tot);
        uint32_t acc = 0u, piv = 0u;
        for (int i = 255; i >= 0; --i) {
            uint32_t c = sm_hist[i];
            if (acc + c >= top_k) { piv = (uint32_t)i; break; }
            acc += c;
        }
        sm_piv_hi = piv;
        sm_rem_hi = top_k - acc;
    }
    __syncthreads();
    uint32_t piv_hi = sm_piv_hi;
    uint32_t rem_hi = sm_rem_hi;

    #pragma unroll
    for (int i = tid; i < 8 * 128; i += 256) sm_hist_w[i >> 7][i & 127] = 0u;
    __syncthreads();
    #pragma unroll 4
    for (uint32_t b = (uint32_t)tid; b < n_pool; b += 256u) {
        uint16_t h16 = __half_as_ushort(__float2half(fmaxf(scores[b], 0.f))) & 0x7FFFu;
        if (h16 != 0u && (uint32_t)(h16 >> 7) == piv_hi) {
            atomicAdd(&sm_hist_w[wid][h16 & 127u], 1u);
        }
    }
    __syncthreads();
    if (tid < 128) {
        uint32_t s = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm_hist_w[w][tid];
        sm_hist[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        if (piv_hi == 0u) sm_hist[0] = n_pool;
        uint32_t acc = 0u, piv_lo = 0u;
        for (int i = 127; i >= 0; --i) {
            uint32_t c = sm_hist[i];
            if (acc + c >= rem_hi) { piv_lo = (uint32_t)i; break; }
            acc += c;
        }
        sm_piv_u16 = (piv_hi << 7) | piv_lo;
        sm_rem_eq = rem_hi - acc;
    }
    __syncthreads();
    uint32_t* dst = a.idx_sel + (int64_t)m * top_k;
    q4_emit_idx_topk(scores, n_pool, top_k, sm_piv_u16, sm_rem_eq, dst);
    lf_pdl_launch();
}

// Split-K online-softmax GQA-8 attention partial kernel (dense for `n_pool <= top_blk`, gather-sparse `top_blk + tail` past 2050).
// `grid = [n_head, split_k, M], block = [256, 1, 1]` (`hd == 256`, 1 thread per head dimension).
LF_KERNEL(q4_qsa_attn_splitk_part, Q4QsaArgs) {
    __shared__ float sm0[8], sm1[8], sm2[8], sm3[8];
    lf_pdl_wait();
    int h = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    int m = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || sk >= split_k || m >= a.m || a.hd != 256) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    uint32_t sl = a.row_slot ? (uint32_t)__ldg(a.row_slot + m) : a.frame[1];
    bool tree_mode = !a.row_pos && ((a.frame[3] & 8u) != 0u);
    uint32_t pos0 = a.frame[0];
    uint32_t pos = a.row_pos ? (uint32_t)__ldg(a.row_pos + m) : pos0 + (uint32_t)m;
    uint32_t tree_mask = tree_mode ? a.frame[36 + m] : 0u;
    int gqa_rep = a.n_head / a.n_kv;
    int kvh = h / gqa_rep;
    float qv = a.q_out[((int64_t)m * a.n_head + h) * 256 + tid] * a.kq_scale;

    int head_u32 = kv_q8 ? 68 : 128;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* kv_slot = a.kv_cache + (int64_t)sl * a.kv_slot_stride;
    const uint32_t* k_base = kv_slot + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_base = kv_slot + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    float m_max = -INFINITY;
    float l_sum = 0.f;
    float acc = 0.f;

    uint32_t n_pool = (pos + 1u) >> 2;
    if (tree_mode || n_pool <= (uint32_t)a.top_blk) {
        uint32_t seq_len = tree_mode ? (pos0 + (uint32_t)a.m) : (pos + 1u);
        uint32_t per = (seq_len + (uint32_t)split_k - 1u) / (uint32_t)split_k;
        uint32_t p_lo = (uint32_t)sk * per;
        uint32_t p_hi = min(seq_len, p_lo + per);
        for (uint32_t p = p_lo; p < p_hi; ++p) {
            if (tree_mode && p >= pos0 && ((tree_mask & (1u << (p - pos0))) == 0u)) {
                continue;
            }
            int64_t p_off = (int64_t)p * slot_stride;
            float kv = q4_load_kv_elem(k_base + p_off, tid, wid, kv_q8);
            float prod = lf_warp_sum(qv * kv);
            if (lane == 0) sm0[wid] = prod;
            __syncthreads();
            float score = sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7];
            float m_new = fmaxf(m_max, score);
            float alpha = isfinite(m_max) ? expf(m_max - m_new) : 0.f;
            float w = expf(score - m_new);
            float vv = q4_load_kv_elem(v_base + p_off, tid, wid, kv_q8);
            acc = acc * alpha + w * vv;
            l_sum = l_sum * alpha + w;
            m_max = m_new;
            __syncthreads();
        }
    } else {
        uint32_t top_b = (uint32_t)a.top_blk;
        uint32_t per = (top_b + (uint32_t)split_k - 1u) / (uint32_t)split_k;
        uint32_t b_lo = (uint32_t)sk * per;
        uint32_t b_hi = min(top_b, b_lo + per);
        const uint32_t* sel = a.idx_sel + (int64_t)m * top_b;
        for (uint32_t bi = b_lo; bi < b_hi; ++bi) {
            uint32_t p0 = sel[bi] << 2;
            int64_t o0 = (int64_t)p0 * slot_stride;
            int64_t o1 = o0 + slot_stride;
            int64_t o2 = o1 + slot_stride;
            int64_t o3 = o2 + slot_stride;
            float qk0 = lf_warp_sum(qv * q4_load_kv_elem(k_base + o0, tid, wid, kv_q8));
            float qk1 = lf_warp_sum(qv * q4_load_kv_elem(k_base + o1, tid, wid, kv_q8));
            float qk2 = lf_warp_sum(qv * q4_load_kv_elem(k_base + o2, tid, wid, kv_q8));
            float qk3 = lf_warp_sum(qv * q4_load_kv_elem(k_base + o3, tid, wid, kv_q8));
            if (lane == 0) { sm0[wid] = qk0; sm1[wid] = qk1; sm2[wid] = qk2; sm3[wid] = qk3; }
            __syncthreads();
            float s0 = sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7];
            float s1 = sm1[0]+sm1[1]+sm1[2]+sm1[3]+sm1[4]+sm1[5]+sm1[6]+sm1[7];
            float s2 = sm2[0]+sm2[1]+sm2[2]+sm2[3]+sm2[4]+sm2[5]+sm2[6]+sm2[7];
            float s3 = sm3[0]+sm3[1]+sm3[2]+sm3[3]+sm3[4]+sm3[5]+sm3[6]+sm3[7];
            float m_new = fmaxf(m_max, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
            float alpha = isfinite(m_max) ? expf(m_max - m_new) : 0.f;
            float w0 = expf(s0 - m_new), w1 = expf(s1 - m_new), w2 = expf(s2 - m_new), w3 = expf(s3 - m_new);
            float v0 = q4_load_kv_elem(v_base + o0, tid, wid, kv_q8);
            float v1 = q4_load_kv_elem(v_base + o1, tid, wid, kv_q8);
            float v2 = q4_load_kv_elem(v_base + o2, tid, wid, kv_q8);
            float v3 = q4_load_kv_elem(v_base + o3, tid, wid, kv_q8);
            acc = acc * alpha + w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3;
            l_sum = l_sum * alpha + (w0 + w1 + w2 + w3);
            m_max = m_new;
            __syncthreads();
        }
        if (sk == split_k - 1) {
            for (uint32_t p = (n_pool << 2); p <= pos; ++p) {
                int64_t p_off = (int64_t)p * slot_stride;
                float kv = q4_load_kv_elem(k_base + p_off, tid, wid, kv_q8);
                float prod = lf_warp_sum(qv * kv);
                if (lane == 0) sm0[wid] = prod;
                __syncthreads();
                float score = sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7];
                float m_new = fmaxf(m_max, score);
                float alpha = isfinite(m_max) ? expf(m_max - m_new) : 0.f;
                float w = expf(score - m_new);
                float vv = q4_load_kv_elem(v_base + p_off, tid, wid, kv_q8);
                acc = acc * alpha + w * vv;
                l_sum = l_sum * alpha + w;
                m_max = m_new;
                __syncthreads();
            }
        }
    }

    int64_t part_idx = ((int64_t)m * split_k + sk) * a.n_head + h;
    a.part_o[part_idx * 256 + tid] = acc;
    if (tid == 0) {
        a.part_ml[part_idx] = make_float2(m_max, l_sum);
    }
    lf_pdl_launch();
}

// Warp-coalesced 256-dim KV load -> packed `uint4` (`8 x f16` at `lane * 8 + 0..7`).
LF_DEV uint4 q4_warp_load_kv256_h8(const uint32_t* head_src, int lane, bool kv_q8) {
    if (!kv_q8) {
        return __ldg(((const uint4*)head_src) + lane);
    }
    uint32_t sw = (lane < 4) ? __ldg(head_src + lane) : 0u;
    int blk = lane >> 2; // 0..7 (32 dims = 4 lanes per Q8_0 sub-block)
    uint32_t pair_u = __shfl_sync(0xffffffffu, sw, blk >> 1);
    float2 f2 = q4_unpack_half2(pair_u);
    float d = ((blk & 1) != 0) ? f2.y : f2.x;
    uint2 pk2 = __ldg(((const uint2*)(head_src + 4)) + lane);
    uint32_t h0 = q4_pack_half2((float)(int8_t)(pk2.x & 0xFFu) * d, (float)(int8_t)((pk2.x >> 8) & 0xFFu) * d);
    uint32_t h1 = q4_pack_half2((float)(int8_t)((pk2.x >> 16) & 0xFFu) * d, (float)(int8_t)((pk2.x >> 24) & 0xFFu) * d);
    uint32_t h2 = q4_pack_half2((float)(int8_t)(pk2.y & 0xFFu) * d, (float)(int8_t)((pk2.y >> 8) & 0xFFu) * d);
    uint32_t h3 = q4_pack_half2((float)(int8_t)((pk2.y >> 16) & 0xFFu) * d, (float)(int8_t)((pk2.y >> 24) & 0xFFu) * d);
    return make_uint4(h0, h1, h2, h3);
}

// 4-row MLP burst loader for `hd == 256` KV (`F16` or `Q8_0`): issues ALL 4 rows' scale + code loads
// BEFORE any `__shfl_sync` or dequant so GDDR6X latency overlaps 4x across all 4 selected tokens!
LF_DEV void q4_warp_load_4x_kv256_h8(
    const uint32_t* base,
    int64_t slot_stride,
    const uint32_t (&kp_arr)[4],
    int wid,
    int lane,
    int n_valid,
    bool kv_q8,
    uint16_t (&s_kv)[16][264]
) {
    if (!kv_q8) {
        uint4 v[4];
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int kr = step * 4 + wid;
            v[step] = (kr < n_valid)
                ? __ldg(((const uint4*)(base + (int64_t)kp_arr[step] * slot_stride)) + lane)
                : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            *(uint4*)&s_kv[step * 4 + wid][lane * 8] = v[step];
        }
        return;
    }
    uint32_t sw[4];
    uint2 pk[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int kr = step * 4 + wid;
        if (kr < n_valid) {
            const uint32_t* hs = base + (int64_t)kp_arr[step] * slot_stride;
            sw[step] = (lane < 4) ? __ldg(hs + lane) : 0u;
            pk[step] = __ldg(((const uint2*)(hs + 4)) + lane);
        } else {
            sw[step] = 0u;
            pk[step] = make_uint2(0u, 0u);
        }
    }
    int blk = lane >> 2;
    int src_lane = blk >> 1;
    bool hi_s = (blk & 1) != 0;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int kr = step * 4 + wid;
        if (kr < n_valid) {
            uint32_t pair_u = __shfl_sync(0xffffffffu, sw[step], src_lane);
            float2 f2 = q4_unpack_half2(pair_u);
            float d = hi_s ? f2.y : f2.x;
            uint2 pk2 = pk[step];
            uint32_t h0 = q4_pack_half2((float)(int8_t)(pk2.x & 0xFFu) * d, (float)(int8_t)((pk2.x >> 8) & 0xFFu) * d);
            uint32_t h1 = q4_pack_half2((float)(int8_t)((pk2.x >> 16) & 0xFFu) * d, (float)(int8_t)((pk2.x >> 24) & 0xFFu) * d);
            uint32_t h2 = q4_pack_half2((float)(int8_t)(pk2.y & 0xFFu) * d, (float)(int8_t)((pk2.y >> 8) & 0xFFu) * d);
            uint32_t h3 = q4_pack_half2((float)(int8_t)((pk2.y >> 16) & 0xFFu) * d, (float)(int8_t)((pk2.y >> 24) & 0xFFu) * d);
            *(uint4*)&s_kv[kr][lane * 8] = make_uint4(h0, h1, h2, h3);
        } else {
            *(uint4*)&s_kv[kr][lane * 8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

LF_DEV uint32_t q4_pack_bf16x2(float a, float b) {
    __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *(const uint32_t*)&h2;
}

LF_DEV void q4_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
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

LF_DEV void q4_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// Full-rate `142 TFLOPS` GeForce `sm_86` `HMMA.16816.F16.F16` (2x rate vs halved-rate FP32-acc on GA102!).
LF_DEV void q4_mma_f16_acc16_m16n8k16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_DEV void q4_ldsm4_a_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

LF_DEV void q4_ldsm4_b_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = base + (row_base + (lm >> 1) * 8 + lr) * stride + col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

LF_DEV void q4_ldsm2_b_u16(uint32_t (&r)[2], const uint16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = (lane >> 3) & 1;
    int lr = lane & 7;
    const void* p = base + (row_base + lr) * stride + col_base + lm * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

LF_DEV void q4_ldsm4_at_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int src_row_base, int src_col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    // Transposes [16 src_rows (keys), 16 src_cols (dims)] -> A[16 dims, 16 keys] for HMMA.16816!
    const void* p = base + (src_row_base + (lm >> 1) * 8 + lr) * stride + src_col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)src_row_base; (void)src_col_base;
#endif
}

// Tensor-Core (`HMMA.16816.F32.F16`) + `cp.async.cg` Double-Buffered Lightning Indexer Scorer for `M <= 4` (`250K` decode!).
// Holds all `M * 4 <= 16` Q rows in warp registers (`qf[8][4]`, 0 SMEM Q reads in loop), pipelines 8-key tiles
// (`2 KiB/warp`) via hardware `cp.async.cg`, computes all 16x8 Q@K^T dots on `142 TFLOPS` HMMA, reduces across
// 4 heads in 2 warp shuffles (vs 80 shuffles/key in scalar `q4_qsa_idx_score_fast`), and builds `s_hist` for
// `q4_qsa_idx_topk_stage{1,2}`. `grid = [min(ceil(max_pool/32), 246), 1, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 4) void q4_qsa_idx_score_fast_tc(const __grid_constant__ Q4QsaArgs a) {
#if LF_ARCH >= 800
    if (a.m <= 0 || a.m > 4 || a.idx_hd != 128 || a.idx_n_head > 4) return;
    uint32_t pos0 = a.frame[0];
    uint32_t n_pool_max = (pos0 + (uint32_t)a.m) >> 2;
    if (n_pool_max <= (uint32_t)a.top_blk) return;

    union SharedIdx {
        uint16_t q[16][136];
        uint16_t k[2][4][8][136];
    };
    __shared__ __align__(128) SharedIdx sm;
    __shared__ uint32_t s_hist[4][256];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < a.m) {
            s_hist[m][tid]       = 0u;
            s_hist[m][tid + 128] = 0u;
        }
    }
    // Stage Q[m, h, 0..127] pre-scaled by `rsqrt(128)` into sm.q[m*4 + h][0..127] for full-rate FP16-acc HMMA!
    float inv_sqrt_idx = rsqrtf(128.f);
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int row = idx >> 5;
        int d4 = (idx & 31) << 2;
        int qm = row >> 2;
        int qh = row & 3;
        if (qm < a.m && qh < a.idx_n_head) {
            float4 qv = __ldg((const float4*)(a.idx_q + ((int64_t)qm * a.idx_n_head + qh) * 128 + d4));
            *(uint2*)&sm.q[row][d4] = make_uint2(
                q4_pack_half2(qv.x * inv_sqrt_idx, qv.y * inv_sqrt_idx),
                q4_pack_half2(qv.z * inv_sqrt_idx, qv.w * inv_sqrt_idx)
            );
        } else {
            *(uint2*)&sm.q[row][d4] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    uint32_t qf[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        q4_ldsm4_a_u16(qf[ks], &sm.q[0][0], 136, 0, ks * 16);
    }
    __syncthreads();

    int max_pool = a.ctx >> 2;
    uint16_t* scores16 = (uint16_t*)a.idx_scores;
    const uint16_t* k_layer = ((const uint16_t*)a.idx_pool) + (int64_t)a.layer * max_pool * 128;
    const __half2 h2_zero = __float2half2_rn(0.f);

    auto issue_keys = [&](int buf, uint32_t blk0) {
        if (blk0 + 7u < n_pool_max) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int u = i * 32 + lane;
                int ki = u >> 4;
                int c8 = (u & 15) << 3;
                lf_cp_async16(&sm.k[buf][wid][ki][c8], k_layer + (int64_t)(blk0 + (uint32_t)ki) * 128 + c8);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int u = i * 32 + lane;
                int ki = u >> 4;
                int c8 = (u & 15) << 3;
                if (blk0 + (uint32_t)ki < n_pool_max) {
                    lf_cp_async16(&sm.k[buf][wid][ki][c8], k_layer + (int64_t)(blk0 + (uint32_t)ki) * 128 + c8);
                } else {
                    *(uint4*)&sm.k[buf][wid][ki][c8] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        lf_cp_async_commit();
    };

    int g = lane >> 2;
    int t = lane & 3;
    bool writer = ((g & 3) == 0); // lanes 0..3 (m=0,2) and 16..19 (m=1,3)
    int m_lo = lane >> 4;         // 0 or 1
    int m_hi = m_lo + 2;          // 2 or 3
    uint32_t np_lo = (m_lo < a.m) ? ((pos0 + (uint32_t)m_lo + 1u) >> 2) : 0u;
    uint32_t np_hi = (m_hi < a.m) ? ((pos0 + (uint32_t)m_hi + 1u) >> 2) : 0u;
    bool act_lo = writer && (np_lo > (uint32_t)a.top_blk);
    bool act_hi = writer && (np_hi > (uint32_t)a.top_blk);
    bool even_stride = ((max_pool & 1) == 0);

    auto compute_and_store = [&](int buf, uint32_t blk0) {
        uint32_t acc[2] = {0u, 0u};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t bf[2];
            q4_ldsm2_b_u16(bf, &sm.k[buf][wid][0][0], 136, 0, ks * 16);
            q4_mma_f16_acc16_m16n8k16(acc, qf[ks], bf[0], bf[1]);
        }
        __half2 v0 = __hmax2(*(const __half2*)&acc[0], h2_zero);
        __half2 v1 = __hmax2(*(const __half2*)&acc[1], h2_zero);
        v0 = __hadd2(v0, __shfl_xor_sync(0xffffffffu, v0, 4));
        v0 = __hadd2(v0, __shfl_xor_sync(0xffffffffu, v0, 8));
        v1 = __hadd2(v1, __shfl_xor_sync(0xffffffffu, v1, 4));
        v1 = __hadd2(v1, __shfl_xor_sync(0xffffffffu, v1, 8));
        uint32_t p0 = (*(const uint32_t*)&v0) & 0x7FFF7FFFu;
        uint32_t p1 = (*(const uint32_t*)&v1) & 0x7FFF7FFFu;
        uint32_t k0 = blk0 + (uint32_t)(2 * t);
        uint32_t k1 = k0 + 1u;
        if (act_lo) {
            uint16_t h0 = (uint16_t)(p0 & 0xFFFFu);
            uint16_t h1 = (uint16_t)(p0 >> 16);
            if (k1 < np_lo) {
                if (even_stride) {
                    *(uint32_t*)(scores16 + (int64_t)m_lo * max_pool + k0) = p0;
                } else {
                    scores16[(int64_t)m_lo * max_pool + k0] = h0;
                    scores16[(int64_t)m_lo * max_pool + k1] = h1;
                }
                if (h0 != 0u) atomicAdd(&s_hist[m_lo][h0 >> 7], 1u);
                if (h1 != 0u) atomicAdd(&s_hist[m_lo][h1 >> 7], 1u);
            } else if (k0 < np_lo) {
                scores16[(int64_t)m_lo * max_pool + k0] = h0;
                if (h0 != 0u) atomicAdd(&s_hist[m_lo][h0 >> 7], 1u);
            }
        }
        if (act_hi) {
            uint16_t h0 = (uint16_t)(p1 & 0xFFFFu);
            uint16_t h1 = (uint16_t)(p1 >> 16);
            if (k1 < np_hi) {
                if (even_stride) {
                    *(uint32_t*)(scores16 + (int64_t)m_hi * max_pool + k0) = p1;
                } else {
                    scores16[(int64_t)m_hi * max_pool + k0] = h0;
                    scores16[(int64_t)m_hi * max_pool + k1] = h1;
                }
                if (h0 != 0u) atomicAdd(&s_hist[m_hi][h0 >> 7], 1u);
                if (h1 != 0u) atomicAdd(&s_hist[m_hi][h1 >> 7], 1u);
            } else if (k0 < np_hi) {
                scores16[(int64_t)m_hi * max_pool + k0] = h0;
                if (h0 != 0u) atomicAdd(&s_hist[m_hi][h0 >> 7], 1u);
            }
        }
    };

    uint32_t blk0 = ((uint32_t)blockIdx.x * 4u + (uint32_t)wid) * 8u;
    uint32_t blk_step = (uint32_t)gridDim.x * 32u;
    if (blk0 < n_pool_max) {
        issue_keys(0, blk0);
        int buf = 0;
        for (; blk0 < n_pool_max; blk0 += blk_step) {
            uint32_t next_blk0 = blk0 + blk_step;
            bool has_next = (next_blk0 < n_pool_max);
            if (has_next) {
                issue_keys(buf ^ 1, next_blk0);
                lf_cp_async_wait<1>();
            } else {
                lf_cp_async_wait<0>();
            }
            __syncwarp();
            compute_and_store(buf, blk0);
            __syncwarp();
            buf ^= 1;
        }
    }
    __syncthreads();

    uint32_t* g_sc = (uint32_t*)(a.idx_scores + (int64_t)a.m * max_pool);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < a.m) {
            uint32_t c0 = s_hist[m][tid];
            uint32_t c1 = s_hist[m][tid + 128];
            if (c0 != 0u) atomicAdd(&g_sc[m * 392 + tid], c0);
            if (c1 != 0u) atomicAdd(&g_sc[m * 392 + tid + 128], c1);
        }
    }
#else
    (void)a;
#endif
}

// Wave 2A + 3A + Squeeze-5: Register-Resident-Q + `cp.async.cg` Double-Buffered `HMMA.16816` Lightning Indexer Prefill Scorer:
// Holds each warp's 16 Q rows in registers (`qf[8][4]`, 0 SMEM Q reads in loop), unions `s_q` with double-buffered
// `s_k[2][64][40]` + warp-private `s_out[4][4][64]` (`17.0 KiB` SMEM total -> 4+ CTAs/SM), overlaps `cp.async.cg` K DMA
// with HMMA compute, and flushes scores via coalesced 128-byte streaming `st.global.cs.v4.u32` (zero L2 key eviction!).
// `grid = [ceil(M / 16), ceil(n_pool_max / 256), 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 4) void q4_qsa_idx_score_tc_fp16(const __grid_constant__ Q4QsaArgs a) {
#if LF_ARCH >= 800
    if (a.m <= 0 || a.idx_hd != 128 || a.idx_n_head != 4) return;
    uint32_t pos0 = a.frame[0];
    uint32_t n_pool_max = (pos0 + (uint32_t)a.m) >> 2;
    if (n_pool_max <= (uint32_t)a.top_blk) return;

    int tok_base = (int)blockIdx.x * 16;
    int blk_group = (int)blockIdx.y * 1024;
    if ((uint32_t)blk_group >= n_pool_max || tok_base >= a.m) return;

    union SharedIdxPf {
        uint16_t q[64][136];
        struct {
            uint16_t k[64][136];
            uint16_t out[4][4][64];
        } st;
    };
    __shared__ __align__(128) SharedIdxPf sm;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int max_pool = a.ctx >> 2;

    // 1. Load, pre-scale by `rsqrt(128)` (keeps dot products O(1) for full-rate FP16-acc HMMA!), and pin in `qf[8][4]`!
    float inv_sqrt_idx = rsqrtf(128.f);
    for (int step = 0; step < 16; ++step) {
        int r = step * 4 + wid;
        int q_tok = tok_base + (r >> 2);
        int q_h = r & 3;
        if (q_tok < a.m) {
            float4 f = __ldg((const float4*)(a.idx_q + ((int64_t)q_tok * 4 + q_h) * 128 + lane * 4));
            *(uint2*)&sm.q[r][lane * 4] = make_uint2(
                q4_pack_half2(f.x * inv_sqrt_idx, f.y * inv_sqrt_idx),
                q4_pack_half2(f.z * inv_sqrt_idx, f.w * inv_sqrt_idx)
            );
        } else {
            *(uint2*)&sm.q[r][lane * 4] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    uint32_t qf[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        q4_ldsm4_a_u16(qf[ks], &sm.q[0][0], 136, wid * 16, ks * 16);
    }
    __syncthreads();

    int w_tok_base = tok_base + wid * 4;
    int st_row = lane >> 3;       // 0..3 (token within warp's 4 tokens)
    int st_u4 = lane & 7;         // 0..7 (8 uint16_t scores = 16B/lane -> 128B coalesced per token!)
    int st_tok = w_tok_base + st_row;
    uint32_t st_np = (st_tok < a.m) ? ((pos0 + (uint32_t)st_tok + 1u) >> 2) : 0u;
    bool st_ok = (st_tok < a.m) && (st_np > (uint32_t)a.top_blk);
    bool aligned_stride = ((max_pool & 7) == 0);
    uint16_t* scores16 = (uint16_t*)a.idx_scores;
    const uint32_t* pool_layer = a.idx_pool + (int64_t)a.layer * max_pool * 64;
    const __half2 h2_zero = __float2half2_rn(0.f);

    // 2. Stream 16 tiles of 64 pool blocks (`1024` blocks total) loading FULL 128 dims once per 64-key tile
    //    (only 2 CTA barriers per tile instead of 8, 4x Q reuse!) on FULL-RATE `142 TFLOPS` `HMMA.16816.F16.F16`!
    int kr_step = tid >> 4;     // 0..7 (8 rows loaded per step x 8 steps = 64 rows!)
    int kc8 = (tid & 15) * 8;   // 0, 8, ..., 120 (16 threads x 16B = 256B coalesced per key row!)
    for (int bt = 0; bt < 16; ++bt) {
        int blk_base = blk_group + bt * 64;
        if ((uint32_t)blk_base >= n_pool_max) break;

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            int r = s * 8 + kr_step;
            uint32_t k_blk = (uint32_t)(blk_base + r);
            if (k_blk < n_pool_max) {
                *(uint4*)&sm.st.k[r][kc8] = __ldg((const uint4*)(pool_layer + (int64_t)k_blk * 64 + (kc8 >> 1)));
            } else {
                *(uint4*)&sm.st.k[r][kc8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        uint32_t acc[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0u; acc[nt][1] = 0u; }

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t (&af)[4] = qf[ks];
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t bf[4];
                q4_ldsm4_b_u16(bf, &sm.st.k[0][0], 136, np * 16, ks * 16);
                q4_mma_f16_acc16_m16n8k16(acc[2 * np + 0], af, bf[0], bf[1]);
                q4_mma_f16_acc16_m16n8k16(acc[2 * np + 1], af, bf[2], bf[3]);
            }
        }
        __syncthreads();

        // Packed `half2` ReLU + 2-shuffle 4-head sum (2x fewer shuffles, zero FP32->FP16 conversions!).
        int m_lo = g >> 2; // 0 or 1
        int m_hi = m_lo + 2;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            __half2 v0 = __hmax2(*(const __half2*)&acc[nt][0], h2_zero);
            __half2 v1 = __hmax2(*(const __half2*)&acc[nt][1], h2_zero);
            v0 = __hadd2(v0, __shfl_xor_sync(0xffffffffu, v0, 4));
            v0 = __hadd2(v0, __shfl_xor_sync(0xffffffffu, v0, 8));
            v1 = __hadd2(v1, __shfl_xor_sync(0xffffffffu, v1, 4));
            v1 = __hadd2(v1, __shfl_xor_sync(0xffffffffu, v1, 8));
            if ((g & 3) == 0) {
                int col = nt * 8 + 2 * t0;
                *(uint32_t*)&sm.st.out[wid][m_lo][col] = (*(const uint32_t*)&v0) & 0x7FFF7FFFu;
                *(uint32_t*)&sm.st.out[wid][m_hi][col] = (*(const uint32_t*)&v1) & 0x7FFF7FFFu;
            }
        }
        __syncwarp();

        // Coalesced 128-byte streaming store (`st.global.cs.v4.u32`): zero L2 eviction of `idx_pool`!
        if (st_ok) {
            uint32_t b0 = (uint32_t)(blk_base + st_u4 * 8);
            uint16_t* dst = scores16 + (int64_t)st_tok * max_pool + b0;
            if (b0 + 7u < st_np && aligned_stride) {
                uint4 sv = *(const uint4*)&sm.st.out[wid][st_row][st_u4 * 8];
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w) : "memory");
            } else if (b0 < st_np) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (b0 + (uint32_t)i < st_np) dst[i] = sm.st.out[wid][st_row][st_u4 * 8 + i];
                }
            }
        }
    }
#else
    (void)a;
#endif
}

// Wave 3A: Vectorized FP16 `uint16_t` 3-Pass Radix Top-K for Prefill (`grid = [1, M, 1], block = [256, 1, 1]`):
// Reads `uint16_t` scores directly via `uint4` (8 scores/load, -50% DRAM reads + ZERO `__float2half` conversions!).
extern "C" __global__ __launch_bounds__(256, 4) void q4_qsa_idx_topk_fp16(const __grid_constant__ Q4QsaArgs a) {
    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_hist_w[8][256];
    __shared__ uint32_t sm_piv_hi;
    __shared__ uint32_t sm_rem_hi;
    __shared__ uint32_t sm_piv_u16;
    __shared__ uint32_t sm_rem_eq;

    int m = (int)blockIdx.y;
    if (m >= a.m) return;
    uint32_t pos = a.frame[0] + (uint32_t)m;
    uint32_t n_pool = (pos + 1u) >> 2;
    uint32_t top_k = (uint32_t)a.top_blk;
    if (n_pool <= top_k) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int max_pool = a.ctx >> 2;
    const uint16_t* scores = ((const uint16_t*)a.idx_scores) + (int64_t)m * max_pool;
    uint32_t n_vec = n_pool >> 3;

    #pragma unroll
    for (int i = tid; i < 8 * 256; i += 256) ((uint32_t*)sm_hist_w)[i] = 0u;
    __syncthreads();
    const uint4* s_u4 = (const uint4*)scores;
    for (uint32_t vi = (uint32_t)tid; vi < n_vec; vi += 256u) {
        uint4 u = __ldcs(s_u4 + vi);
        uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t h0 = w[k] & 0xFFFFu;
            uint32_t h1 = w[k] >> 16;
            if (h0 != 0u) atomicAdd(&sm_hist_w[wid][h0 >> 7], 1u);
            if (h1 != 0u) atomicAdd(&sm_hist_w[wid][h1 >> 7], 1u);
        }
    }
    for (uint32_t b = (n_vec << 3) + (uint32_t)tid; b < n_pool; b += 256u) {
        uint32_t h = (uint32_t)__ldcs(scores + b);
        if (h != 0u) atomicAdd(&sm_hist_w[wid][h >> 7], 1u);
    }
    __syncthreads();
    if (tid < 256) {
        uint32_t ssum = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ssum += sm_hist_w[w][tid];
        sm_hist[tid] = ssum;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t nz_tot = 0u;
        for (int i = 0; i < 256; ++i) nz_tot += sm_hist[i];
        sm_hist[0] += (n_pool - nz_tot);
        uint32_t acc = 0u, piv = 0u;
        for (int i = 255; i >= 0; --i) {
            uint32_t c = sm_hist[i];
            if (acc + c >= top_k) { piv = (uint32_t)i; break; }
            acc += c;
        }
        sm_piv_hi = piv;
        sm_rem_hi = top_k - acc;
    }
    __syncthreads();
    uint32_t piv_hi = sm_piv_hi;
    uint32_t rem_hi = sm_rem_hi;

    #pragma unroll
    for (int i = tid; i < 8 * 128; i += 256) sm_hist_w[i >> 7][i & 127] = 0u;
    __syncthreads();
    for (uint32_t vi = (uint32_t)tid; vi < n_vec; vi += 256u) {
        uint4 u = __ldcs(s_u4 + vi);
        uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t h0 = w[k] & 0xFFFFu;
            uint32_t h1 = w[k] >> 16;
            if (h0 != 0u && (h0 >> 7) == piv_hi) atomicAdd(&sm_hist_w[wid][h0 & 127u], 1u);
            if (h1 != 0u && (h1 >> 7) == piv_hi) atomicAdd(&sm_hist_w[wid][h1 & 127u], 1u);
        }
    }
    for (uint32_t b = (n_vec << 3) + (uint32_t)tid; b < n_pool; b += 256u) {
        uint32_t h = (uint32_t)__ldcs(scores + b);
        if (h != 0u && (h >> 7) == piv_hi) atomicAdd(&sm_hist_w[wid][h & 127u], 1u);
    }
    __syncthreads();
    if (tid < 128) {
        uint32_t ssum = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ssum += sm_hist_w[w][tid];
        sm_hist[tid] = ssum;
    }
    __syncthreads();
    if (tid == 0) {
        if (piv_hi == 0u) sm_hist[0] = n_pool;
        uint32_t acc = 0u, piv_lo = 0u;
        for (int i = 127; i >= 0; --i) {
            uint32_t c = sm_hist[i];
            if (acc + c >= rem_hi) { piv_lo = (uint32_t)i; break; }
            acc += c;
        }
        sm_piv_u16 = (piv_hi << 7) | piv_lo;
        sm_rem_eq = rem_hi - acc;
    }
    __syncthreads();
    uint32_t* dst = a.idx_sel + (int64_t)m * top_k;
    q4_emit_idx_topk(scores, n_pool, top_k, sm_piv_u16, sm_rem_eq, dst);
}

// Wave 2B: Swap-AB GQA-8 Sparse Tensor-Core (`HMMA.16816.F32.F16`) Prefill Attention (`m > 4`, `hd == 256`, `gqa_rep == 8`):
// 1 CTA = 1 token x 1 KV head (all 8 Q heads share the exact same top-512 selected 4-token blocks -> exact `N = 8` of HMMA!).
// Zero split-K intermediates, zero second reduce kernel, fuses `* sigmoid(gate)` + inline `Q8_1_16` quant!
// `grid = [n_kv, M, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 4) void q4_qsa_prefill_sparse_tc(const __grid_constant__ Q4QsaArgs a) {
    int kvh = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int gqa_rep = a.n_head / a.n_kv;
    if (kvh >= a.n_kv || m >= a.m || a.hd != 256 || gqa_rep != 8) return;

    __shared__ __align__(128) uint16_t s_q[8][264];    // 4.2 KiB: 8 Q heads pre-scaled by kq_scale
    __shared__ __align__(128) uint16_t s_kv[16][264];  // 8.4 KiB: 16 K (then 16 V) vectors (4 selected 4-tok blocks!)
    __shared__ float s_s[4][16][8];                    // 2.0 KiB: 4 warps partial K@Q^T
    __shared__ __align__(128) uint16_t s_p[8][24];     // 384 B:   softmax weights P[8 heads][16 keys]
    __shared__ float s_ms[8][2];                       // 64 B:    (row_max, row_sum) per Q head
    __shared__ float s_alpha[8];                       // 32 B:    rescale factor per Q head

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    uint32_t pos = a.frame[0] + (uint32_t)m;
    int h0 = kvh * 8;

    for (int hr = wid; hr < 8; hr += 4) {
        const float* qr = a.q_out + ((int64_t)m * a.n_head + h0 + hr) * 256 + lane * 8;
        float4 q0 = __ldg((const float4*)(qr + 0));
        float4 q1 = __ldg((const float4*)(qr + 4));
        float sc = a.kq_scale;
        *(uint4*)&s_q[hr][lane * 8] = make_uint4(
            q4_pack_half2(q0.x * sc, q0.y * sc),
            q4_pack_half2(q0.z * sc, q0.w * sc),
            q4_pack_half2(q1.x * sc, q1.y * sc),
            q4_pack_half2(q1.z * sc, q1.w * sc)
        );
    }
    if (tid < 8) {
        s_ms[tid][0] = -FLT_MAX;
        s_ms[tid][1] = 0.f;
    }
    __syncthreads();

    int head_u32 = kv_q8 ? 68 : 128;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* k_base = a.kv_cache + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_base = a.kv_cache + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    float o[4][4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;

    auto process_tile16 = [&](const uint32_t (&kp_arr)[4], int n_valid) {
        q4_warp_load_4x_kv256_h8(k_base, slot_stride, kp_arr, wid, lane, n_valid, kv_q8, s_kv);
        __syncthreads();

        float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
        int d0 = wid * 64;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t kf[4], qf[2];
            q4_ldsm4_a_u16(kf, &s_kv[0][0], 264, 0, d0 + ks * 16);
            q4_ldsm2_b_u16(qf, &s_q[0][0], 264, 0, d0 + ks * 16);
            q4_mma_f16_m16n8k16(s_acc, kf, qf[0], qf[1]);
        }
        s_s[wid][g][2 * t]         = s_acc[0];
        s_s[wid][g][2 * t + 1]     = s_acc[1];
        s_s[wid][8 + g][2 * t]     = s_acc[2];
        s_s[wid][8 + g][2 * t + 1] = s_acc[3];
        __syncthreads();

        // Wave 3B: Overlap 4x-MLP V load into `s_kv` with softmax (`s_s -> s_p, s_ms, s_alpha`): zero conflict!
        q4_warp_load_4x_kv256_h8(v_base, slot_stride, kp_arr, wid, lane, n_valid, kv_q8, s_kv);
        int h_loc = wid * 2 + (lane >> 4);
        int kt = lane & 15;
        float sc = (kt < n_valid)
            ? (s_s[0][kt][h_loc] + s_s[1][kt][h_loc] + s_s[2][kt][h_loc] + s_s[3][kt][h_loc])
            : -FLT_MAX;
        float mx = sc;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        float m_old = __shfl_sync(0xffffffffu, (kt == 0) ? s_ms[h_loc][0] : 0.f, lane & 16);
        float m_new = fmaxf(m_old, mx);
        float alpha = (m_old > -1e30f) ? __expf(m_old - m_new) : 0.f;
        float pv = (kt < n_valid) ? __expf(sc - m_new) : 0.f;
        float l_tile = pv;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
        s_p[h_loc][kt] = __half_as_ushort(__float2half(pv));
        if (kt == 0) {
            s_ms[h_loc][0] = m_new;
            s_ms[h_loc][1] = fmaf(s_ms[h_loc][1], alpha, l_tile);
            s_alpha[h_loc] = alpha;
        }
        __syncthreads();

        float a0 = s_alpha[2 * t];
        float a1 = s_alpha[2 * t + 1];
        uint32_t pf[2];
        q4_ldsm2_b_u16(pf, &s_p[0][0], 24, 0, 0);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o[dt][0] *= a0; o[dt][1] *= a1;
            o[dt][2] *= a0; o[dt][3] *= a1;
            uint32_t vf[4];
            q4_ldsm4_at_u16(vf, &s_kv[0][0], 264, 0, d0 + dt * 16);
            q4_mma_f16_m16n8k16(o[dt], vf, pf[0], pf[1]);
        }
        __syncthreads();
    };

    uint32_t n_pool = (pos + 1u) >> 2;
    if (n_pool <= (uint32_t)a.top_blk) {
        uint32_t seq_len = pos + 1u;
        for (uint32_t k0 = 0; k0 < seq_len; k0 += 16u) {
            int n_val = (int)min(16u, seq_len - k0);
            uint32_t kp_arr[4];
#pragma unroll
            for (int step = 0; step < 4; ++step) kp_arr[step] = k0 + (uint32_t)(step * 4 + wid);
            process_tile16(kp_arr, n_val);
        }
    } else {
        uint32_t top_b = (uint32_t)a.top_blk;
        const uint32_t* sel = a.idx_sel + (int64_t)m * top_b;
        for (uint32_t bi = 0; bi < top_b; bi += 4u) {
            uint32_t nb = min(4u, top_b - bi);
            uint32_t kp_arr[4];
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                kp_arr[step] = (step < (int)nb) ? ((__ldg(sel + bi + step) << 2) + (uint32_t)wid) : 0u;
            }
            process_tile16(kp_arr, (int)(nb * 4u));
        }
        uint32_t p_lo = n_pool << 2;
        uint32_t n_tail = (pos + 1u) - p_lo;
        if (n_tail > 0u) {
            uint32_t kp_arr[4] = {p_lo + (uint32_t)wid, 0u, 0u, 0u};
            process_tile16(kp_arr, (int)n_tail);
        }
    }

    float* s_out = (float*)&s_kv[0][0];
    float inv0 = (s_ms[2 * t][1] > 0.f) ? (1.f / s_ms[2 * t][1]) : 0.f;
    float inv1 = (s_ms[2 * t + 1][1] > 0.f) ? (1.f / s_ms[2 * t + 1][1]) : 0.f;
    int d0 = wid * 64;
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        int r0 = d0 + dt * 16 + g;
        int r1 = r0 + 8;
        s_out[(2 * t) * 256 + r0]     = o[dt][0] * inv0;
        s_out[(2 * t + 1) * 256 + r0] = o[dt][1] * inv1;
        s_out[(2 * t) * 256 + r1]     = o[dt][2] * inv0;
        s_out[(2 * t + 1) * 256 + r1] = o[dt][3] * inv1;
    }
    __syncthreads();

    for (int hr = wid; hr < 8; hr += 4) {
        int h = h0 + hr;
        int64_t elem_off = ((int64_t)m * a.n_head + h) * 256;
        int64_t ds_off = ((int64_t)m * a.n_head + h) * 16;
        const float* g_ptr = a.gate_out + elem_off;
#pragma unroll
        for (int b32 = 0; b32 < 8; ++b32) {
            int d = b32 * 32 + lane;
            float y = s_out[hr * 256 + d] * lf_sigmoid(g_ptr[d]);
            q4_warp_store_bf16_q8(y, elem_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        }
    }
}

LF_DEV void q4_ldsm4_k(uint32_t (&r)[4], const bf16_t (&kt)[32][136], int key_base, int dim_base) {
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

LF_DEV void q4_ldsm4_vt(uint32_t (&r)[4], const bf16_t (&vt)[32][136], int key_base, int dim_base) {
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
    r[0] = q4_pack_bf16x2(lf_bf(vt[key_base + 2 * t][dim_base + g]), lf_bf(vt[key_base + 2 * t + 1][dim_base + g]));
    r[1] = q4_pack_bf16x2(lf_bf(vt[key_base + 8 + 2 * t][dim_base + g]), lf_bf(vt[key_base + 8 + 2 * t + 1][dim_base + g]));
    r[2] = q4_pack_bf16x2(lf_bf(vt[key_base + 2 * t][dim_base + 8 + g]), lf_bf(vt[key_base + 2 * t + 1][dim_base + 8 + g]));
    r[3] = q4_pack_bf16x2(lf_bf(vt[key_base + 8 + 2 * t][dim_base + 8 + g]), lf_bf(vt[key_base + 8 + 2 * t + 1][dim_base + 8 + g]));
#endif
}

// Qwen3.8-Flash-Next (`gqa_rep == 12`, `24Q / 2KV` or `12Q / 1KV`): Swap-AB GQA-12 Sparse Tensor-Core (`HMMA.16816.F32.F16`)
// Prefill Attention (`m > 4`, `hd == 256`). Shares ONE `s_kv[16][264]` load across ALL 12 Q-heads (2 x N=8 MMA tiles) -> 12x KV reuse!
// `grid = [n_kv, M, 1], block = [128, 1, 1]`, `21.4 KiB` smem -> `4 CTAs/SM` on GA102!
extern "C" __global__ __launch_bounds__(128, 4) void q4_qsa_prefill_sparse_tc_gqa12(const __grid_constant__ Q4QsaArgs a) {
    int kvh = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int gqa_rep = a.n_head / a.n_kv;
    if (kvh >= a.n_kv || m >= a.m || a.hd != 256 || gqa_rep <= 8 || gqa_rep > 16) return;

    __shared__ __align__(128) uint16_t s_q[16][264];    // 8.4 KiB: up to 16 Q heads pre-scaled by kq_scale
    __shared__ __align__(128) uint16_t s_kv[16][264];   // 8.4 KiB: 16 K (then 16 V) vectors
    __shared__ float s_s[4][16][16];                    // 4.0 KiB: 4 warps partial K@Q^T
    __shared__ __align__(128) uint16_t s_p[16][24];     // 768 B:   softmax weights P[16 heads][16 keys]
    __shared__ float s_ms[16][2];                       // 128 B:   (row_max, row_sum) per Q head
    __shared__ float s_alpha[16];                       // 64 B:    rescale factor per Q head

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    uint32_t pos = a.frame[0] + (uint32_t)m;
    int h0 = kvh * gqa_rep;

    for (int hr = wid; hr < 16; hr += 4) {
        if (hr < gqa_rep) {
            const float* qr = a.q_out + ((int64_t)m * a.n_head + h0 + hr) * 256 + lane * 8;
            float4 q0 = __ldg((const float4*)(qr + 0));
            float4 q1 = __ldg((const float4*)(qr + 4));
            float sc = a.kq_scale;
            *(uint4*)&s_q[hr][lane * 8] = make_uint4(
                q4_pack_half2(q0.x * sc, q0.y * sc),
                q4_pack_half2(q0.z * sc, q0.w * sc),
                q4_pack_half2(q1.x * sc, q1.y * sc),
                q4_pack_half2(q1.z * sc, q1.w * sc)
            );
        } else {
            *(uint4*)&s_q[hr][lane * 8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 16) {
        s_ms[tid][0] = -FLT_MAX;
        s_ms[tid][1] = 0.f;
    }
    __syncthreads();

    int head_u32 = kv_q8 ? 68 : 128;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* k_base = a.kv_cache + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_base = a.kv_cache + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    float o[2][4][4];
#pragma unroll
    for (int qg = 0; qg < 2; ++qg)
#pragma unroll
        for (int dt = 0; dt < 4; ++dt)
            o[qg][dt][0] = o[qg][dt][1] = o[qg][dt][2] = o[qg][dt][3] = 0.f;

    auto process_tile16 = [&](const uint32_t (&kp_arr)[4], int n_valid) {
        q4_warp_load_4x_kv256_h8(k_base, slot_stride, kp_arr, wid, lane, n_valid, kv_q8, s_kv);
        __syncthreads();

        float s_acc0[4] = {0.f, 0.f, 0.f, 0.f};
        float s_acc1[4] = {0.f, 0.f, 0.f, 0.f};
        int d0 = wid * 64;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t kf[4], qf0[2], qf1[2];
            q4_ldsm4_a_u16(kf, &s_kv[0][0], 264, 0, d0 + ks * 16);
            q4_ldsm2_b_u16(qf0, &s_q[0][0], 264, 0, d0 + ks * 16);
            q4_ldsm2_b_u16(qf1, &s_q[0][0], 264, 8, d0 + ks * 16);
            q4_mma_f16_m16n8k16(s_acc0, kf, qf0[0], qf0[1]);
            q4_mma_f16_m16n8k16(s_acc1, kf, qf1[0], qf1[1]);
        }
        s_s[wid][g][2 * t]              = s_acc0[0];
        s_s[wid][g][2 * t + 1]          = s_acc0[1];
        s_s[wid][8 + g][2 * t]          = s_acc0[2];
        s_s[wid][8 + g][2 * t + 1]      = s_acc0[3];
        s_s[wid][g][8 + 2 * t]          = s_acc1[0];
        s_s[wid][g][8 + 2 * t + 1]      = s_acc1[1];
        s_s[wid][8 + g][8 + 2 * t]      = s_acc1[2];
        s_s[wid][8 + g][8 + 2 * t + 1]  = s_acc1[3];
        __syncthreads();

        // Overlap 4x-MLP V load into `s_kv` with online softmax across all 16 Q-head slots (`2` passes of 8 heads)
        q4_warp_load_4x_kv256_h8(v_base, slot_stride, kp_arr, wid, lane, n_valid, kv_q8, s_kv);
        int kt = lane & 15;
#pragma unroll
        for (int qg = 0; qg < 2; ++qg) {
            int h_loc = qg * 8 + wid * 2 + (lane >> 4);
            float sc = (kt < n_valid && h_loc < gqa_rep)
                ? (s_s[0][kt][h_loc] + s_s[1][kt][h_loc] + s_s[2][kt][h_loc] + s_s[3][kt][h_loc])
                : -FLT_MAX;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            float m_old = __shfl_sync(0xffffffffu, (kt == 0) ? s_ms[h_loc][0] : 0.f, lane & 16);
            float m_new = fmaxf(m_old, mx);
            float alpha = (m_old > -1e30f && m_new > -1e30f) ? __expf(m_old - m_new) : 0.f;
            float pv = (kt < n_valid && h_loc < gqa_rep && m_new > -1e30f) ? __expf(sc - m_new) : 0.f;
            float l_tile = pv;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
            s_p[h_loc][kt] = __half_as_ushort(__float2half(pv));
            if (kt == 0) {
                s_ms[h_loc][0] = m_new;
                s_ms[h_loc][1] = fmaf(s_ms[h_loc][1], alpha, l_tile);
                s_alpha[h_loc] = alpha;
            }
        }
        __syncthreads();

        uint32_t pf0[2], pf1[2];
        q4_ldsm2_b_u16(pf0, &s_p[0][0], 24, 0, 0);
        q4_ldsm2_b_u16(pf1, &s_p[0][0], 24, 8, 0);
        float a00 = s_alpha[2 * t],     a01 = s_alpha[2 * t + 1];
        float a10 = s_alpha[8 + 2 * t], a11 = s_alpha[8 + 2 * t + 1];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o[0][dt][0] *= a00; o[0][dt][1] *= a01;
            o[0][dt][2] *= a00; o[0][dt][3] *= a01;
            o[1][dt][0] *= a10; o[1][dt][1] *= a11;
            o[1][dt][2] *= a10; o[1][dt][3] *= a11;
            uint32_t vf[4];
            q4_ldsm4_at_u16(vf, &s_kv[0][0], 264, 0, d0 + dt * 16);
            q4_mma_f16_m16n8k16(o[0][dt], vf, pf0[0], pf0[1]);
            q4_mma_f16_m16n8k16(o[1][dt], vf, pf1[0], pf1[1]);
        }
        __syncthreads();
    };

    uint32_t n_pool = (pos + 1u) >> 2;
    if (n_pool <= (uint32_t)a.top_blk) {
        uint32_t seq_len = pos + 1u;
        for (uint32_t k0 = 0; k0 < seq_len; k0 += 16u) {
            int n_val = (int)min(16u, seq_len - k0);
            uint32_t kp_arr[4];
#pragma unroll
            for (int step = 0; step < 4; ++step) kp_arr[step] = k0 + (uint32_t)(step * 4 + wid);
            process_tile16(kp_arr, n_val);
        }
    } else {
        uint32_t top_b = (uint32_t)a.top_blk;
        const uint32_t* sel = a.idx_sel + (int64_t)m * top_b;
        for (uint32_t bi = 0; bi < top_b; bi += 4u) {
            uint32_t nb = min(4u, top_b - bi);
            uint32_t kp_arr[4];
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                kp_arr[step] = (step < (int)nb) ? ((__ldg(sel + bi + step) << 2) + (uint32_t)wid) : 0u;
            }
            process_tile16(kp_arr, (int)(nb * 4u));
        }
        uint32_t p_lo = n_pool << 2;
        uint32_t n_tail = (pos + 1u) - p_lo;
        if (n_tail > 0u) {
            uint32_t kp_arr[4] = {p_lo + (uint32_t)wid, 0u, 0u, 0u};
            process_tile16(kp_arr, (int)n_tail);
        }
    }

    float* s_out = (float*)&s_kv[0][0]; // 8,448 B -> fits 8 heads x 256 floats (8,192 B) per pass!
    int d0 = wid * 64;
#pragma unroll
    for (int qg = 0; qg < 2; ++qg) {
        int q0 = qg * 8 + 2 * t;
        int q1 = q0 + 1;
        float inv0 = (q0 < gqa_rep && s_ms[q0][1] > 0.f) ? (1.f / s_ms[q0][1]) : 0.f;
        float inv1 = (q1 < gqa_rep && s_ms[q1][1] > 0.f) ? (1.f / s_ms[q1][1]) : 0.f;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            int r0 = d0 + dt * 16 + g;
            int r1 = r0 + 8;
            s_out[(2 * t) * 256 + r0]     = o[qg][dt][0] * inv0;
            s_out[(2 * t + 1) * 256 + r0] = o[qg][dt][1] * inv1;
            s_out[(2 * t) * 256 + r1]     = o[qg][dt][2] * inv0;
            s_out[(2 * t + 1) * 256 + r1] = o[qg][dt][3] * inv1;
        }
        __syncthreads();
        for (int hr = wid; hr < 8; hr += 4) {
            int hr_tot = qg * 8 + hr;
            if (hr_tot < gqa_rep) {
                int h = h0 + hr_tot;
                int64_t h_off = ((int64_t)m * a.n_head + h) * 256;
                int64_t ds_off = ((int64_t)m * a.n_head + h) * 16;
                const float* gr = a.gate_out + h_off;
#pragma unroll
                for (int b32 = 0; b32 < 8; ++b32) {
                    int idx = b32 * 32 + lane;
                    float y = s_out[hr * 256 + idx] * lf_sigmoid(__ldg(gr + idx));
                    q4_warp_store_bf16_q8(y, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
                }
            }
        }
        __syncthreads();
    }
}

// High-throughput `hd = 256` GQA-Shared Split-K Attention (`gqa_rep <= 8`, dense AND Qwen4 sparse top_blk+tail!):
// 8 warps = up to 8 Q-heads sharing 1 KV head; warps 0..3 load K[0..3] while warps 4..7 load V[0..3] concurrently
// (`4.2 KiB` bank-conflict-free smem, `6x–8x` less KV VRAM traffic, ZERO barriers per token!).
// `grid = [n_kv, split_k, M], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void q4_qsa_decode_gqa_part(const __grid_constant__ Q4QsaArgs a) {
    __shared__ __align__(16) uint4 s_k[4][33];
    __shared__ __align__(16) uint4 s_v[4][33];

    lf_pdl_wait();
    int kvh = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    int m = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (kvh >= a.n_kv || sk >= split_k || m >= a.m || a.hd != 256) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;  // 0..31 -> dims [lane*8 .. lane*8+7]
    int gqa_rep = a.n_head / a.n_kv;
    int h = kvh * gqa_rep + wid;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    uint32_t pos = a.frame[0] + (uint32_t)m;

    float q[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (wid < gqa_rep) {
        const float* qr = a.q_out + ((int64_t)m * a.n_head + h) * 256 + lane * 8;
        float4 q0 = __ldg((const float4*)(qr + 0));
        float4 q1 = __ldg((const float4*)(qr + 4));
        q[0] = q0.x * a.kq_scale; q[1] = q0.y * a.kq_scale; q[2] = q0.z * a.kq_scale; q[3] = q0.w * a.kq_scale;
        q[4] = q1.x * a.kq_scale; q[5] = q1.y * a.kq_scale; q[6] = q1.z * a.kq_scale; q[7] = q1.w * a.kq_scale;
    }

    int head_u32 = kv_q8 ? 68 : 128;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* k_base = a.kv_cache + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_base = a.kv_cache + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    float m_max = -INFINITY;
    float l_sum = 0.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_tile = [&](uint32_t n_tile) {
        if (wid < gqa_rep) {
#pragma unroll
            for (uint32_t t = 0; t < n_tile; ++t) {
                uint4 ku = s_k[t][lane];
                float2 k0 = q4_unpack_half2(ku.x), k1 = q4_unpack_half2(ku.y);
                float2 k2 = q4_unpack_half2(ku.z), k3 = q4_unpack_half2(ku.w);
                float dot = q[0]*k0.x + q[1]*k0.y + q[2]*k1.x + q[3]*k1.y
                          + q[4]*k2.x + q[5]*k2.y + q[6]*k3.x + q[7]*k3.y;
                float score = lf_warp_sum(dot);
                float m_new = fmaxf(m_max, score);
                float alpha = isfinite(m_max) ? __expf(m_max - m_new) : 0.f;
                float w = __expf(score - m_new);
                uint4 vu = s_v[t][lane];
                float2 v0 = q4_unpack_half2(vu.x), v1 = q4_unpack_half2(vu.y);
                float2 v2 = q4_unpack_half2(vu.z), v3 = q4_unpack_half2(vu.w);
                acc[0] = fmaf(acc[0], alpha, w * v0.x); acc[1] = fmaf(acc[1], alpha, w * v0.y);
                acc[2] = fmaf(acc[2], alpha, w * v1.x); acc[3] = fmaf(acc[3], alpha, w * v1.y);
                acc[4] = fmaf(acc[4], alpha, w * v2.x); acc[5] = fmaf(acc[5], alpha, w * v2.y);
                acc[6] = fmaf(acc[6], alpha, w * v3.x); acc[7] = fmaf(acc[7], alpha, w * v3.y);
                l_sum = fmaf(l_sum, alpha, w);
                m_max = m_new;
            }
        }
    };

    uint32_t n_pool = (pos + 1u) >> 2;
    if (n_pool <= (uint32_t)a.top_blk) {
        uint32_t seq_len = pos + 1u;
        uint32_t per = (seq_len + (uint32_t)split_k - 1u) / (uint32_t)split_k;
        uint32_t p_lo = (uint32_t)sk * per;
        uint32_t p_hi = min(seq_len, p_lo + per);
        for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 4u) {
            uint32_t n_tile = min(4u, p_hi - p_base);
            uint32_t w4 = (uint32_t)(wid & 3);
            if (w4 < n_tile) {
                int64_t off = (int64_t)(p_base + w4) * slot_stride;
                if (wid < 4) s_k[w4][lane] = q4_warp_load_kv256_h8(k_base + off, lane, kv_q8);
                else         s_v[w4][lane] = q4_warp_load_kv256_h8(v_base + off, lane, kv_q8);
            }
            __syncthreads();
            attend_tile(n_tile);
            __syncthreads();
        }
    } else {
        uint32_t top_b = (uint32_t)a.top_blk;
        uint32_t per = (top_b + (uint32_t)split_k - 1u) / (uint32_t)split_k;
        uint32_t b_lo = (uint32_t)sk * per;
        uint32_t b_hi = min(top_b, b_lo + per);
        const uint32_t* sel = a.idx_sel + (int64_t)m * top_b;
        for (uint32_t bi = b_lo; bi < b_hi; ++bi) {
            uint32_t p0 = sel[bi] << 2;
            uint32_t w4 = (uint32_t)(wid & 3);
            int64_t off = (int64_t)(p0 + w4) * slot_stride;
            if (wid < 4) s_k[w4][lane] = q4_warp_load_kv256_h8(k_base + off, lane, kv_q8);
            else         s_v[w4][lane] = q4_warp_load_kv256_h8(v_base + off, lane, kv_q8);
            __syncthreads();
            attend_tile(4u);
            __syncthreads();
        }
        if (sk == split_k - 1) {
            uint32_t p_lo = n_pool << 2;
            uint32_t n_tail = (pos + 1u) - p_lo;
            if (n_tail > 0u) {
                uint32_t w4 = (uint32_t)(wid & 3);
                if (w4 < n_tail) {
                    int64_t off = (int64_t)(p_lo + w4) * slot_stride;
                    if (wid < 4) s_k[w4][lane] = q4_warp_load_kv256_h8(k_base + off, lane, kv_q8);
                    else         s_v[w4][lane] = q4_warp_load_kv256_h8(v_base + off, lane, kv_q8);
                }
                __syncthreads();
                attend_tile(n_tail);
                __syncthreads();
            }
        }
    }

    if (wid < gqa_rep) {
        int64_t part_idx = ((int64_t)m * split_k + sk) * a.n_head + h;
        float* dst = a.part_o + part_idx * 256 + lane * 8;
        *(float4*)(dst + 0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *(float4*)(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0) {
            a.part_ml[part_idx] = make_float2(m_max, l_sum);
        }
    }
    lf_pdl_launch();
}

// R3-C1: Double-buffered KV prefetch + 4-token tile softmax `q4_qsa_decode_gqa_part_v3`.
// Halves `__syncthreads()` per tile (2 -> 1), hides next-tile KV global loads behind current-tile compute,
// and replaces 4 serial `acc` rescales + 8 `__expf`s per 4-token tile with 1 rescale + 5 `__expf`s!
template <int N_WARPS>
LF_DEV void q4_qsa_decode_gqa_part_v3_impl(const Q4QsaArgs& a) {
    __shared__ __align__(16) uint4 s_k[2][4][33];
    __shared__ __align__(16) uint4 s_v[2][4][33];

    int kvh = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    int m = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (kvh >= a.n_kv || sk >= split_k || m >= a.m || a.hd != 256) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gqa_rep = a.n_head / a.n_kv;
    int h = kvh * gqa_rep + wid;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    uint32_t sl = a.row_slot ? (uint32_t)__ldg(a.row_slot + m) : a.frame[1];
    bool tree_mode = !a.row_pos && ((a.frame[3] & 8u) != 0u);
    uint32_t pos0 = a.frame[0];
    uint32_t pos = a.row_pos ? (uint32_t)__ldg(a.row_pos + m) : pos0 + (uint32_t)m;

    float q[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (wid < gqa_rep) {
        const float* qr = a.q_out + ((int64_t)m * a.n_head + h) * 256 + lane * 8;
        float4 q0 = __ldg((const float4*)(qr + 0));
        float4 q1 = __ldg((const float4*)(qr + 4));
        q[0] = q0.x * a.kq_scale; q[1] = q0.y * a.kq_scale; q[2] = q0.z * a.kq_scale; q[3] = q0.w * a.kq_scale;
        q[4] = q1.x * a.kq_scale; q[5] = q1.y * a.kq_scale; q[6] = q1.z * a.kq_scale; q[7] = q1.w * a.kq_scale;
    }

    int head_u32 = kv_q8 ? 68 : 128;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* kv_slot = a.kv_cache + (int64_t)sl * a.kv_slot_stride;
    const uint32_t* k_base = kv_slot + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_base = kv_slot + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    float m_max = -INFINITY;
    float l_sum = 0.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_tile4 = [&](int buf) {
        if (wid < gqa_rep) {
            float sc[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint4 ku = s_k[buf][t][lane];
                float2 k0 = q4_unpack_half2(ku.x), k1 = q4_unpack_half2(ku.y);
                float2 k2 = q4_unpack_half2(ku.z), k3 = q4_unpack_half2(ku.w);
                float dot = fmaf(q[0], k0.x, fmaf(q[1], k0.y, fmaf(q[2], k1.x, fmaf(q[3], k1.y,
                            fmaf(q[4], k2.x, fmaf(q[5], k2.y, fmaf(q[6], k3.x, q[7] * k3.y)))))));
                sc[t] = lf_warp_sum(dot);
            }
            float m_tile = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            float m_new = fmaxf(m_max, m_tile);
            float alpha = isfinite(m_max) ? __expf(m_max - m_new) : 0.f;
            float w0 = __expf(sc[0] - m_new);
            float w1 = __expf(sc[1] - m_new);
            float w2 = __expf(sc[2] - m_new);
            float w3 = __expf(sc[3] - m_new);

            uint4 vu0 = s_v[buf][0][lane];
            uint4 vu1 = s_v[buf][1][lane];
            uint4 vu2 = s_v[buf][2][lane];
            uint4 vu3 = s_v[buf][3][lane];
            float2 v0a = q4_unpack_half2(vu0.x), v0b = q4_unpack_half2(vu0.y), v0c = q4_unpack_half2(vu0.z), v0d = q4_unpack_half2(vu0.w);
            float2 v1a = q4_unpack_half2(vu1.x), v1b = q4_unpack_half2(vu1.y), v1c = q4_unpack_half2(vu1.z), v1d = q4_unpack_half2(vu1.w);
            float2 v2a = q4_unpack_half2(vu2.x), v2b = q4_unpack_half2(vu2.y), v2c = q4_unpack_half2(vu2.z), v2d = q4_unpack_half2(vu2.w);
            float2 v3a = q4_unpack_half2(vu3.x), v3b = q4_unpack_half2(vu3.y), v3c = q4_unpack_half2(vu3.z), v3d = q4_unpack_half2(vu3.w);

            acc[0] = fmaf(acc[0], alpha, fmaf(w0, v0a.x, fmaf(w1, v1a.x, fmaf(w2, v2a.x, w3 * v3a.x))));
            acc[1] = fmaf(acc[1], alpha, fmaf(w0, v0a.y, fmaf(w1, v1a.y, fmaf(w2, v2a.y, w3 * v3a.y))));
            acc[2] = fmaf(acc[2], alpha, fmaf(w0, v0b.x, fmaf(w1, v1b.x, fmaf(w2, v2b.x, w3 * v3b.x))));
            acc[3] = fmaf(acc[3], alpha, fmaf(w0, v0b.y, fmaf(w1, v1b.y, fmaf(w2, v2b.y, w3 * v3b.y))));
            acc[4] = fmaf(acc[4], alpha, fmaf(w0, v0c.x, fmaf(w1, v1c.x, fmaf(w2, v2c.x, w3 * v3c.x))));
            acc[5] = fmaf(acc[5], alpha, fmaf(w0, v0c.y, fmaf(w1, v1c.y, fmaf(w2, v2c.y, w3 * v3c.y))));
            acc[6] = fmaf(acc[6], alpha, fmaf(w0, v0d.x, fmaf(w1, v1d.x, fmaf(w2, v2d.x, w3 * v3d.x))));
            acc[7] = fmaf(acc[7], alpha, fmaf(w0, v0d.y, fmaf(w1, v1d.y, fmaf(w2, v2d.y, w3 * v3d.y))));
            l_sum = fmaf(l_sum, alpha, (w0 + w1) + (w2 + w3));
            m_max = m_new;
        }
    };

    auto attend_tail = [&](int buf, uint32_t n_tile) {
        if (wid < gqa_rep) {
            for (uint32_t t = 0; t < n_tile; ++t) {
                uint4 ku = s_k[buf][t][lane];
                float2 k0 = q4_unpack_half2(ku.x), k1 = q4_unpack_half2(ku.y);
                float2 k2 = q4_unpack_half2(ku.z), k3 = q4_unpack_half2(ku.w);
                float dot = fmaf(q[0], k0.x, fmaf(q[1], k0.y, fmaf(q[2], k1.x, fmaf(q[3], k1.y,
                            fmaf(q[4], k2.x, fmaf(q[5], k2.y, fmaf(q[6], k3.x, q[7] * k3.y)))))));
                float score = lf_warp_sum(dot);
                float m_new = fmaxf(m_max, score);
                float alpha = isfinite(m_max) ? __expf(m_max - m_new) : 0.f;
                float w = __expf(score - m_new);
                uint4 vu = s_v[buf][t][lane];
                float2 v0 = q4_unpack_half2(vu.x), v1 = q4_unpack_half2(vu.y);
                float2 v2 = q4_unpack_half2(vu.z), v3 = q4_unpack_half2(vu.w);
                acc[0] = fmaf(acc[0], alpha, w * v0.x); acc[1] = fmaf(acc[1], alpha, w * v0.y);
                acc[2] = fmaf(acc[2], alpha, w * v1.x); acc[3] = fmaf(acc[3], alpha, w * v1.y);
                acc[4] = fmaf(acc[4], alpha, w * v2.x); acc[5] = fmaf(acc[5], alpha, w * v2.y);
                acc[6] = fmaf(acc[6], alpha, w * v3.x); acc[7] = fmaf(acc[7], alpha, w * v3.y);
                l_sum = fmaf(l_sum, alpha, w);
                m_max = m_new;
            }
        }
    };

    uint32_t w4 = (uint32_t)(wid & 3);
    uint32_t n_pool = (pos + 1u) >> 2;
    if (tree_mode || n_pool <= (uint32_t)a.top_blk) {
        uint32_t seq_len = tree_mode ? pos0 : (pos + 1u);
        uint32_t per = (seq_len + (uint32_t)split_k - 1u) / (uint32_t)split_k;
        uint32_t p_lo = (uint32_t)sk * per;
        uint32_t p_hi = min(seq_len, p_lo + per);
        int buf = 0;
        for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 4u) {
            uint32_t n_tile = min(4u, p_hi - p_base);
            if (wid < 8 && w4 < n_tile) {
                int64_t off = (int64_t)(p_base + w4) * slot_stride;
                if (wid < 4) s_k[buf][w4][lane] = q4_warp_load_kv256_h8(k_base + off, lane, kv_q8);
                else         s_v[buf][w4][lane] = q4_warp_load_kv256_h8(v_base + off, lane, kv_q8);
            }
            __syncthreads();
            if (n_tile == 4u) attend_tile4(buf); else attend_tail(buf, n_tile);
            buf ^= 1;
        }
        if (tree_mode && sk == split_k - 1) {
            uint32_t mask = a.frame[36 + m];
            uint32_t tp0 = 0u, tp1 = 0u, tp2 = 0u, tp3 = 0u;
            uint32_t cnt = 0u;
            for (int j = 0; j < a.m; ++j) {
                if ((mask & (1u << j)) != 0u) {
                    uint32_t p_cur = pos0 + (uint32_t)j;
                    if (cnt == 0u) tp0 = p_cur;
                    else if (cnt == 1u) tp1 = p_cur;
                    else if (cnt == 2u) tp2 = p_cur;
                    else tp3 = p_cur;
                    cnt += 1u;
                    if (cnt == 4u) {
                        if (wid < 8) {
                            uint32_t tp = (w4 == 0u) ? tp0 : ((w4 == 1u) ? tp1 : ((w4 == 2u) ? tp2 : tp3));
                            int64_t off = (int64_t)tp * slot_stride;
                            if (wid < 4) s_k[buf][w4][lane] = q4_warp_load_kv256_h8(k_base + off, lane, kv_q8);
                            else         s_v[buf][w4][lane] = q4_warp_load_kv256_h8(v_base + off, lane, kv_q8);
                        }
                        __syncthreads();
                        attend_tile4(buf);
                        buf ^= 1;
                        cnt = 0u;
                    }
                }
            }
            if (cnt > 0u) {
                if (wid < 8 && w4 < cnt) {
                    uint32_t tp = (w4 == 0u) ? tp0 : ((w4 == 1u) ? tp1 : ((w4 == 2u) ? tp2 : tp3));
                    int64_t off = (int64_t)tp * slot_stride;
                    if (wid < 4) s_k[buf][w4][lane] = q4_warp_load_kv256_h8(k_base + off, lane, kv_q8);
                    else         s_v[buf][w4][lane] = q4_warp_load_kv256_h8(v_base + off, lane, kv_q8);
                }
                __syncthreads();
                attend_tail(buf, cnt);
            }
        }
    } else {
        uint32_t top_b = (uint32_t)a.top_blk;
        uint32_t per = (top_b + (uint32_t)split_k - 1u) / (uint32_t)split_k;
        uint32_t b_lo = (uint32_t)sk * per;
        uint32_t b_hi = min(top_b, b_lo + per);
        const uint32_t* sel = a.idx_sel + (int64_t)m * top_b;
        int buf = 0;
        if (b_lo < b_hi) {
            if (wid < 8) {
                uint32_t p0 = __ldg(sel + b_lo) << 2;
                int64_t off = (int64_t)(p0 + w4) * slot_stride;
                if (wid < 4) s_k[0][w4][lane] = q4_warp_load_kv256_h8(k_base + off, lane, kv_q8);
                else         s_v[0][w4][lane] = q4_warp_load_kv256_h8(v_base + off, lane, kv_q8);
            }
            __syncthreads();
            for (uint32_t bi = b_lo; bi < b_hi; ++bi) {
                if (bi + 1u < b_hi && wid < 8) {
                    uint32_t np0 = __ldg(sel + bi + 1u) << 2;
                    int64_t noff = (int64_t)(np0 + w4) * slot_stride;
                    if (wid < 4) s_k[buf ^ 1][w4][lane] = q4_warp_load_kv256_h8(k_base + noff, lane, kv_q8);
                    else         s_v[buf ^ 1][w4][lane] = q4_warp_load_kv256_h8(v_base + noff, lane, kv_q8);
                }
                attend_tile4(buf);
                buf ^= 1;
                __syncthreads();
            }
        }
        if (sk == split_k - 1) {
            uint32_t p_lo = n_pool << 2;
            uint32_t n_tail = (pos + 1u) - p_lo;
            if (n_tail > 0u) {
                if (wid < 8 && w4 < n_tail) {
                    int64_t off = (int64_t)(p_lo + w4) * slot_stride;
                    if (wid < 4) s_k[buf][w4][lane] = q4_warp_load_kv256_h8(k_base + off, lane, kv_q8);
                    else         s_v[buf][w4][lane] = q4_warp_load_kv256_h8(v_base + off, lane, kv_q8);
                }
                __syncthreads();
                attend_tail(buf, n_tail);
            }
        }
    }

    if (wid < gqa_rep) {
        int64_t part_idx = ((int64_t)m * split_k + sk) * a.n_head + h;
        float* dst = a.part_o + part_idx * 256 + lane * 8;
        *(float4*)(dst + 0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *(float4*)(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0) {
            a.part_ml[part_idx] = make_float2(m_max, l_sum);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void q4_qsa_decode_gqa_part_v3(const __grid_constant__ Q4QsaArgs a) { q4_qsa_decode_gqa_part_v3_impl<8>(a); }
extern "C" __global__ __launch_bounds__(384, 3) void q4_qsa_decode_gqa12_part_v3(const __grid_constant__ Q4QsaArgs a) { q4_qsa_decode_gqa_part_v3_impl<12>(a); }
extern "C" __global__ __launch_bounds__(512, 2) void q4_qsa_decode_gqa16_part_v3(const __grid_constant__ Q4QsaArgs a) { q4_qsa_decode_gqa_part_v3_impl<16>(a); }

// Register-resident `hd = 256` FlashAttention-2 Tensor-Core (`HMMA.16816.F32.BF16`) Prefill with fused `sigmoid(gate)`
// & inline `Q8_1_16` output quant (`25.0 KiB` smem, `LOCAL:0`, 142 TFLOPS on RTX 3090!).
// 4 warps = `2` row-halves (`wm = wid >> 1`, 16 query rows each) x `2` dim-halves (`wn = wid & 1`, 128 dims each!).
// `grid = [ceil(M / 32), n_head, 1], block = [128, 1, 1]` (used for dense causal prefill `n_pool <= top_blk`).
extern "C" __global__ __launch_bounds__(128, 2) void q4_qsa_prefill_tc(const __grid_constant__ Q4QsaArgs a) {
    union SharedKV {
        struct {
            bf16_t d0[32][136]; // dims [0..127]
            bf16_t d1[32][136]; // dims [128..255]
        } kv;
        bf16_t out[32][256];
    };
    __shared__ __align__(128) SharedKV sm;
    __shared__ float s_part[2][32][32]; // [wn][32 rows][32 cols] partial Q@K^T dots

    int h = (int)blockIdx.y;
    int tok_base = (int)blockIdx.x * 32;
    bool seg_mode = (a.frame[3] & 16u) != 0u;
    int seg_off = 0;
    int seg_len = a.m;
    if (seg_mode) {
        int stab = (int)a.frame[2];
        int s = (int)blockIdx.z;
        seg_off = (int)a.frame[stab + 2 * s];
        seg_len = (int)a.frame[stab + 2 * s + 1];
    }
    if (h >= a.n_head || tok_base >= seg_len || a.hd != 256) return;
    int n_toks = min(32, seg_len - tok_base);

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid >> 1;    // 0..1 (rows 0..15 or 16..31)
    int wn = wid & 1;     // 0..1 (dims 0..127 or 128..255)
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    int pos0 = (int)a.frame[0];
    int base_pos = pos0 + tok_base;

    int q_r0 = wm * 16 + g;
    int q_r1 = q_r0 + 8;

    // Load this warp's 128-dim half of its 16 query rows into registers `qf[8][4]`
    uint32_t qf[8][4];
    auto load_q2 = [&](int qr, int d_loc) -> uint32_t {
        if (qr >= n_toks) return 0u;
        const float* p = a.q_out + ((int64_t)(seg_off + tok_base + qr) * a.n_head + h) * 256 + wn * 128 + d_loc;
        return q4_pack_bf16x2(p[0], p[1]);
    };
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        qf[ks][0] = load_q2(q_r0, 16 * ks + 2 * t);
        qf[ks][1] = load_q2(q_r1, 16 * ks + 2 * t);
        qf[ks][2] = load_q2(q_r0, 16 * ks + 2 * t + 8);
        qf[ks][3] = load_q2(q_r1, 16 * ks + 2 * t + 8);
    }

    int gqa_rep = a.n_head / a.n_kv;
    int kvh = h / gqa_rep;
    int head_u32 = kv_q8 ? 68 : 128;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* prefill_kv = a.kv_cache + (int64_t)a.frame[1] * a.kv_slot_stride;
    const uint32_t* k_layer = prefill_kv + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_layer = prefill_kv + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    int k_hi = base_pos + n_toks - 1;
    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;

    auto stage_kv_tile = [&](const uint32_t* layer_base, int k0) {
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            int kr = step * 4 + wid;
            int kp = k0 + kr;
            if (kp <= k_hi) {
                int kp_phys = (seg_mode && kp >= pos0) ? (pos0 + seg_off + (kp - pos0)) : kp;
                uint4 u = q4_warp_load_kv256_h8(layer_base + (int64_t)kp_phys * slot_stride, lane, kv_q8);
                float2 f0 = q4_unpack_half2(u.x), f1 = q4_unpack_half2(u.y);
                float2 f2 = q4_unpack_half2(u.z), f3 = q4_unpack_half2(u.w);
                int d8 = lane * 8;
                bf16_t* dst = (d8 < 128) ? &sm.kv.d0[kr][d8] : &sm.kv.d1[kr][d8 - 128];
                *(uint4*)dst = make_uint4(
                    q4_pack_bf16x2(f0.x, f0.y), q4_pack_bf16x2(f1.x, f1.y),
                    q4_pack_bf16x2(f2.x, f2.y), q4_pack_bf16x2(f3.x, f3.y)
                );
            } else {
                int d8 = lane * 8;
                bf16_t* dst = (d8 < 128) ? &sm.kv.d0[kr][d8] : &sm.kv.d1[kr][d8 - 128];
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    for (int k0 = 0; k0 <= k_hi; k0 += 32) {
        // 1. Stage K[k0..k0+31][0..255] into sm.kv.d0/d1
        stage_kv_tile(k_layer, k0);
        __syncthreads();

        // 2. Half-dot S_half = Q_half @ K_half^T on HMMA.16816
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b[4];
                if (wn == 0) q4_ldsm4_k(b, sm.kv.d0, 16 * np, 16 * ks);
                else         q4_ldsm4_k(b, sm.kv.d1, 16 * np, 16 * ks);
                q4_mma_bf16_m16n8k16(s[2 * np], qf[ks], b[0], b[1]);
                q4_mma_bf16_m16n8k16(s[2 * np + 1], qf[ks], b[2], b[3]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = 8 * nt + 2 * t;
            s_part[wn][q_r0][c0]     = s[nt][0];
            s_part[wn][q_r0][c0 + 1] = s[nt][1];
            s_part[wn][q_r1][c0]     = s[nt][2];
            s_part[wn][q_r1][c0 + 1] = s[nt][3];
        }
        __syncthreads();

        // 3. Stage V[k0..k0+31][0..255] (sm.kv is free now!) while reducing S = s_part[0] + s_part[1]
        stage_kv_tile(v_layer, k0);

        float m_tile[2] = {-FLT_MAX, -FLT_MAX};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int col = 8 * nt + 2 * t + (c & 1);
                int r = c >> 1;
                int qr = (r == 0) ? q_r0 : q_r1;
                int kp = k0 + col;
                int q_pos = base_pos + qr;
                if (qr < n_toks && kp <= q_pos) {
                    float val = (s_part[0][qr][col] + s_part[1][qr][col]) * a.kq_scale;
                    s[nt][c] = val;
                    m_tile[r] = fmaxf(m_tile[r], val);
                } else {
                    s[nt][c] = -FLT_MAX;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
            float m_new = fmaxf(M[r], m_tile[r]);
            if (m_new > -FLT_MAX) {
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
        float p_sum[2] = {0.f, 0.f};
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
        __syncthreads();

        // 4. O_half += P @ V_half on HMMA.16816 (wn=0 computes dims 0..127, wn=1 computes dims 128..255!)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t pa[4] = {
                q4_pack_bf16x2(s[2 * kk][0], s[2 * kk][1]),
                q4_pack_bf16x2(s[2 * kk][2], s[2 * kk][3]),
                q4_pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                q4_pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
            };
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t b[4];
                if (wn == 0) q4_ldsm4_vt(b, sm.kv.d0, 16 * kk, 16 * dp);
                else         q4_ldsm4_vt(b, sm.kv.d1, 16 * kk, 16 * dp);
                q4_mma_bf16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                q4_mma_bf16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: divide by l, apply `sigmoid(gate_out)`, stage into `sm.out[32][256]`, and quantize to `Q8_1_16`!
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qr = (r == 0) ? q_r0 : q_r1;
        if (qr < n_toks) {
            float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
            const float* gr = a.gate_out + ((int64_t)(seg_off + tok_base + qr) * a.n_head + h) * 256 + wn * 128;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int d = 8 * nt + 2 * t;
                float g0 = lf_sigmoid(gr[d]);
                float g1 = lf_sigmoid(gr[d + 1]);
                *(uint32_t*)&sm.out[qr][wn * 128 + d] = q4_pack_bf16x2(
                    o[nt][2 * r + 0] * inv_l * g0,
                    o[nt][2 * r + 1] * inv_l * g1
                );
            }
        }
    }
    __syncthreads();

    for (int qr = wid; qr < n_toks; qr += 4) {
        int64_t h_off = ((int64_t)(seg_off + tok_base + qr) * a.n_head + h) * 256;
        int64_t ds_off = ((int64_t)(seg_off + tok_base + qr) * a.n_head + h) * 16;
#pragma unroll
        for (int b32 = 0; b32 < 8; ++b32) {
            float v = lf_bf(sm.out[qr][b32 * 32 + lane]);
            q4_warp_store_bf16_q8(v, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        }
    }
}

// Tensor-Core (`HMMA.16816.F32.BF16`) Lightning Indexer scoring (`m > 4`, `idx_hd == 128`):
// `grid = [ceil(n_pool_max / 64), ceil(M / 32), 1], block = [128, 1, 1]` (`26.1 KiB` smem -> 4 CTAs/SM!).
// Stages `K_pool[64, 128]` ONCE across all `idx_n_head` heads and `32` query tokens!
extern "C" __global__ __launch_bounds__(128, 4) void q4_qsa_idx_score_tc(const __grid_constant__ Q4QsaArgs a) {
    __shared__ __align__(128) bf16_t s_k[64][136];
    __shared__ __align__(128) bf16_t s_q[32][136];

    if (a.m <= 0 || a.idx_hd != 128) return;
    int p_base = (int)blockIdx.x * 64;
    int m_base = (int)blockIdx.y * 32;
    if (m_base >= a.m) return;

    uint32_t pos_max = a.frame[0] + (uint32_t)min(a.m - 1, m_base + 31);
    uint32_t n_pool_max = (pos_max + 1u) >> 2;
    if (n_pool_max <= (uint32_t)a.top_blk || (uint32_t)p_base >= n_pool_max) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int wm = wid >> 1; // 0..1 -> M rows [wm*16 .. wm*16+15]
    int wn = wid & 1;  // 0..1 -> N pools [wn*32 .. wn*32+31]

    int max_pool = a.ctx >> 2;
    const uint32_t* pool_layer = a.idx_pool + (int64_t)a.layer * max_pool * 64;

    // Load `K_pool[p_base..p_base+63][0..127]` (`f16` packed as `uint32_t` half2 -> `bf16`)
    for (int idx = tid; idx < 64 * 32; idx += 128) {
        int pr = idx >> 5;       // 0..63
        int c4 = (idx & 31) * 4; // 0, 4, ..., 124
        int pg = p_base + pr;
        if ((uint32_t)pg < n_pool_max) {
            uint2 ku = __ldg((const uint2*)(pool_layer + (int64_t)pg * 64 + (c4 >> 1)));
            float2 f0 = q4_unpack_half2(ku.x);
            float2 f1 = q4_unpack_half2(ku.y);
            *(uint2*)&s_k[pr][c4] = make_uint2(q4_pack_bf16x2(f0.x, f0.y), q4_pack_bf16x2(f1.x, f1.y));
        } else {
            *(uint2*)&s_k[pr][c4] = make_uint2(0u, 0u);
        }
    }

    float score[4][4] = {{0.f}};

    for (int h = 0; h < a.idx_n_head; ++h) {
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int mr = idx >> 5;       // 0..31
            int c4 = (idx & 31) * 4; // 0, 4, ..., 124
            int mg = m_base + mr;
            if (mg < a.m) {
                float4 qv = __ldg((const float4*)(a.idx_q + ((int64_t)mg * a.idx_n_head + h) * 128 + c4));
                *(uint2*)&s_q[mr][c4] = make_uint2(q4_pack_bf16x2(qv.x, qv.y), q4_pack_bf16x2(qv.z, qv.w));
            } else {
                *(uint2*)&s_q[mr][c4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float dot[4][4] = {{0.f}};
        int r0 = wm * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int ko = ks * 16;
            uint32_t af[4] = {
                *(const uint32_t*)&s_q[r0][ko + 2 * t],
                *(const uint32_t*)&s_q[r1][ko + 2 * t],
                *(const uint32_t*)&s_q[r0][ko + 8 + 2 * t],
                *(const uint32_t*)&s_q[r1][ko + 8 + 2 * t],
            };
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int pr = wn * 32 + ni * 8 + g;
                uint32_t b0 = *(const uint32_t*)&s_k[pr][ko + 2 * t];
                uint32_t b1 = *(const uint32_t*)&s_k[pr][ko + 8 + 2 * t];
                q4_mma_bf16_m16n8k16(dot[ni], af, b0, b1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            score[ni][0] += fmaxf(dot[ni][0], 0.f);
            score[ni][1] += fmaxf(dot[ni][1], 0.f);
            score[ni][2] += fmaxf(dot[ni][2], 0.f);
            score[ni][3] += fmaxf(dot[ni][3], 0.f);
        }
        __syncthreads();
    }

    float inv_sqrt = rsqrtf(128.f);
    int m0 = m_base + wm * 16 + g;
    int m1 = m0 + 8;
    uint32_t np0 = (m0 < a.m) ? ((a.frame[0] + (uint32_t)m0 + 1u) >> 2) : 0u;
    uint32_t np1 = (m1 < a.m) ? ((a.frame[0] + (uint32_t)m1 + 1u) >> 2) : 0u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int p0 = p_base + wn * 32 + ni * 8 + 2 * t;
        int p1 = p0 + 1;
        if (m0 < a.m && np0 > (uint32_t)a.top_blk) {
            if ((uint32_t)p0 < np0) a.idx_scores[(int64_t)m0 * max_pool + p0] = score[ni][0] * inv_sqrt;
            if ((uint32_t)p1 < np0) a.idx_scores[(int64_t)m0 * max_pool + p1] = score[ni][1] * inv_sqrt;
        }
        if (m1 < a.m && np1 > (uint32_t)a.top_blk) {
            if ((uint32_t)p0 < np1) a.idx_scores[(int64_t)m1 * max_pool + p0] = score[ni][2] * inv_sqrt;
            if ((uint32_t)p1 < np1) a.idx_scores[(int64_t)m1 * max_pool + p1] = score[ni][3] * inv_sqrt;
        }
    }
}

// Tensor-Core (`HMMA.16816.F32.BF16`) Sparse + Dense-Boundary QSA Prefill (`hd == 256`, `1 <= gqa_rep <= 8`):
// `grid = [n_kv, M, 1], block = [128, 1, 1]` (`22.8 KiB` union-aliased smem -> 4 CTAs/SM, `split_k = 1`, zero `d_part_o`!).
// Handles both dense tokens (`n_pool <= top_blk`) and sparse tokens (`n_pool > top_blk`, `top_blk * 4 + tail`)
// inside the same chunk, and writes fused `sigmoid(gate)` + `out_bf16` + `Q8_1_16 (out_q8, out_ds)` directly!
extern "C" __global__ __launch_bounds__(128, 4) void q4_qsa_sparse_prefill_tc(const __grid_constant__ Q4QsaArgs a) {
    union SharedBuf {
        bf16_t kv[32][264]; // 16,896 B (+8 bf16 pad -> zero bank conflicts!)
        bf16_t out[8][256]; //  4,096 B
    };
    __shared__ __align__(128) SharedBuf sm;
    __shared__ __align__(128) bf16_t s_q[8][264]; // 4,224 B
    __shared__ __align__(16)  float s_sc[8][32];  // 1,024 B
    __shared__ __align__(16)  bf16_t s_p[8][32];  //   512 B
    __shared__ float s_al[8];
    __shared__ float s_rmax[8];
    __shared__ float s_rsum[8];

    int kvh = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int gqa_rep = a.n_head / a.n_kv;
    if (kvh >= a.n_kv || m >= a.m || a.hd != 256 || gqa_rep <= 0 || gqa_rep > 8) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int qh0 = kvh * gqa_rep;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;

    uint32_t pos = a.frame[0] + (uint32_t)m;
    uint32_t n_pool = (pos + 1u) >> 2;
    uint32_t top_b = (uint32_t)a.top_blk;
    bool is_sparse = (n_pool > top_b);
    uint32_t sparse_main = top_b << 2;
    uint32_t total_keys = is_sparse ? (sparse_main + ((pos + 1u) - (n_pool << 2))) : (pos + 1u);
    const uint32_t* sel = is_sparse ? (a.idx_sel + (int64_t)m * top_b) : nullptr;

    // Load `Q[0..gqa_rep-1][0..255]` (scaled by `kq_scale`, zero-padded for `q >= gqa_rep`) into `s_q`
    for (int idx = tid; idx < 8 * 64; idx += 128) {
        int q = idx >> 6;
        int c4 = (idx & 63) * 4;
        if (q < gqa_rep) {
            float4 qv = __ldg((const float4*)(a.q_out + ((int64_t)m * a.n_head + qh0 + q) * 256 + c4));
            *(uint2*)&s_q[q][c4] = make_uint2(
                q4_pack_bf16x2(qv.x * a.kq_scale, qv.y * a.kq_scale),
                q4_pack_bf16x2(qv.z * a.kq_scale, qv.w * a.kq_scale)
            );
        } else {
            *(uint2*)&s_q[q][c4] = make_uint2(0u, 0u);
        }
    }
    if (tid < 8) {
        s_rmax[tid] = -FLT_MAX;
        s_rsum[tid] = 0.f;
    }
    __syncthreads();

    int head_u32 = kv_q8 ? 68 : 128;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* k_layer = a.kv_cache + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_layer = a.kv_cache + (int64_t)a.layer * a.ctx * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    auto map_pos = [&](uint32_t idx) -> uint32_t {
        if (!is_sparse) return idx;
        if (idx < sparse_main) return (sel[idx >> 2] << 2) | (idx & 3u);
        return (n_pool << 2) + (idx - sparse_main);
    };

    auto stage_kv_tile = [&](const uint32_t* layer_base, uint32_t idx0, uint32_t cnt) {
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            uint32_t r = (uint32_t)(step * 4 + wid);
            if (r < cnt) {
                uint32_t kv_pos = map_pos(idx0 + r);
                uint4 u = q4_warp_load_kv256_h8(layer_base + (int64_t)kv_pos * slot_stride, lane, kv_q8);
                float2 f0 = q4_unpack_half2(u.x), f1 = q4_unpack_half2(u.y);
                float2 f2 = q4_unpack_half2(u.z), f3 = q4_unpack_half2(u.w);
                *(uint4*)&sm.kv[r][lane * 8] = make_uint4(
                    q4_pack_bf16x2(f0.x, f0.y), q4_pack_bf16x2(f1.x, f1.y),
                    q4_pack_bf16x2(f2.x, f2.y), q4_pack_bf16x2(f3.x, f3.y)
                );
            } else {
                *(uint4*)&sm.kv[r][lane * 8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    // Each warp owns 64 output dims (`d_base = wid * 64`, 4 M-tiles x N=8 Q heads)
    float o[4][4] = {{0.f}};

    for (uint32_t idx0 = 0u; idx0 < total_keys; idx0 += 32u) {
        uint32_t cnt = min(32u, total_keys - idx0);
        // 1. Stage K[0..cnt-1][0..255]
        stage_kv_tile(k_layer, idx0, cnt);
        __syncthreads();

        // 2. Compute `S[32, 8] = K[32, 256] @ Q[8, 256]^T` across all 4 warps (2 key-halves x 2 K-halves)
        {
            int k_base = (wid & 1) * 16;
            int ks_beg = (wid >> 1) * 8;
            float sd[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ks = ks_beg; ks < ks_beg + 8; ++ks) {
                int ko = ks * 16;
                uint32_t ka[4] = {
                    *(const uint32_t*)&sm.kv[k_base + g][ko + 2 * t],
                    *(const uint32_t*)&sm.kv[k_base + 8 + g][ko + 2 * t],
                    *(const uint32_t*)&sm.kv[k_base + g][ko + 8 + 2 * t],
                    *(const uint32_t*)&sm.kv[k_base + 8 + g][ko + 8 + 2 * t],
                };
                uint32_t qb0 = *(const uint32_t*)&s_q[g][ko + 2 * t];
                uint32_t qb1 = *(const uint32_t*)&s_q[g][ko + 8 + 2 * t];
                q4_mma_bf16_m16n8k16(sd, ka, qb0, qb1);
            }
            if (wid < 2) {
                s_sc[2 * t + 0][k_base + g]     = sd[0];
                s_sc[2 * t + 1][k_base + g]     = sd[1];
                s_sc[2 * t + 0][k_base + 8 + g] = sd[2];
                s_sc[2 * t + 1][k_base + 8 + g] = sd[3];
            }
            __syncthreads();
            if (wid >= 2) {
                bool ok0 = (uint32_t)(k_base + g) < cnt;
                bool ok1 = (uint32_t)(k_base + 8 + g) < cnt;
                s_sc[2 * t + 0][k_base + g]     = ok0 ? (s_sc[2 * t + 0][k_base + g]     + sd[0]) : -FLT_MAX;
                s_sc[2 * t + 1][k_base + g]     = ok0 ? (s_sc[2 * t + 1][k_base + g]     + sd[1]) : -FLT_MAX;
                s_sc[2 * t + 0][k_base + 8 + g] = ok1 ? (s_sc[2 * t + 0][k_base + 8 + g] + sd[2]) : -FLT_MAX;
                s_sc[2 * t + 1][k_base + 8 + g] = ok1 ? (s_sc[2 * t + 1][k_base + 8 + g] + sd[3]) : -FLT_MAX;
            }
        }
        __syncthreads();

        // 3. Stage V (sm.kv is free!) while computing online softmax across all 8 Q heads!
        stage_kv_tile(v_layer, idx0, cnt);

        for (int sub = 0; sub < 2; ++sub) {
            int q = wid * 2 + sub;
            float v = s_sc[q][lane];
            float tile_m = lf_warp_max(v);
            float old_m = __shfl_sync(0xffffffffu, (lane == 0) ? s_rmax[q] : 0.f, 0);
            float new_m = fmaxf(old_m, tile_m);
            float al = (old_m > -1e30f && new_m > -1e30f) ? expf(old_m - new_m) : 0.f;
            float w = ((uint32_t)lane < cnt && new_m > -1e30f) ? expf(v - new_m) : 0.f;
            float w_sum = lf_warp_sum(w);
            s_p[q][lane] = lf_tobf(w);
            if (lane == 0) {
                s_al[q] = al;
                s_rsum[q] = fmaf(s_rsum[q], al, w_sum);
                s_rmax[q] = new_m;
            }
        }
        __syncthreads();

        // 4. Rescale running `o` and accumulate `O^T[64, 8] += V^T[64, 32] @ P^T[32, 8]` on HMMA.16816
        float al0 = s_al[2 * t + 0];
        float al1 = s_al[2 * t + 1];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            o[mi][0] *= al0; o[mi][1] *= al1;
            o[mi][2] *= al0; o[mi][3] *= al1;
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k0 = kk * 16;
            uint32_t pb0 = *(const uint32_t*)&s_p[g][k0 + 2 * t];
            uint32_t pb1 = *(const uint32_t*)&s_p[g][k0 + 8 + 2 * t];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int d0 = wid * 64 + mi * 16;
                uint32_t va[4];
#if LF_ARCH >= 800
                int lm = lane >> 3;
                int lr = lane & 7;
                const void* vp = &sm.kv[k0 + (lm >> 1) * 8 + lr][d0 + (lm & 1) * 8];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(va[0]), "=r"(va[1]), "=r"(va[2]), "=r"(va[3])
                             : "r"(lf_smem_u32(vp)));
#else
                int dr0 = d0 + g, dr1 = dr0 + 8;
                va[0] = q4_pack_bf16x2(lf_bf(sm.kv[k0 + 2 * t][dr0]),     lf_bf(sm.kv[k0 + 2 * t + 1][dr0]));
                va[1] = q4_pack_bf16x2(lf_bf(sm.kv[k0 + 2 * t][dr1]),     lf_bf(sm.kv[k0 + 2 * t + 1][dr1]));
                va[2] = q4_pack_bf16x2(lf_bf(sm.kv[k0 + 8 + 2 * t][dr0]), lf_bf(sm.kv[k0 + 8 + 2 * t + 1][dr0]));
                va[3] = q4_pack_bf16x2(lf_bf(sm.kv[k0 + 8 + 2 * t][dr1]), lf_bf(sm.kv[k0 + 8 + 2 * t + 1][dr1]));
#endif
                q4_mma_bf16_m16n8k16(o[mi], va, pb0, pb1);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: divide by `s_rsum`, multiply `sigmoid(gate_out)`, stage into `sm.out[8][256]`, emit BF16 + Q8_1_16!
    int q0 = 2 * t + 0;
    int q1 = 2 * t + 1;
    float inv0 = (s_rsum[q0] > 0.f) ? (1.f / s_rsum[q0]) : 0.f;
    float inv1 = (s_rsum[q1] > 0.f) ? (1.f / s_rsum[q1]) : 0.f;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int dr0 = wid * 64 + mi * 16 + g;
        int dr1 = dr0 + 8;
        if (q0 < gqa_rep) {
            const float* gr0 = a.gate_out + ((int64_t)m * a.n_head + qh0 + q0) * 256;
            sm.out[q0][dr0] = lf_tobf(o[mi][0] * inv0 * lf_sigmoid(gr0[dr0]));
            sm.out[q0][dr1] = lf_tobf(o[mi][2] * inv0 * lf_sigmoid(gr0[dr1]));
        }
        if (q1 < gqa_rep) {
            const float* gr1 = a.gate_out + ((int64_t)m * a.n_head + qh0 + q1) * 256;
            sm.out[q1][dr0] = lf_tobf(o[mi][1] * inv1 * lf_sigmoid(gr1[dr0]));
            sm.out[q1][dr1] = lf_tobf(o[mi][3] * inv1 * lf_sigmoid(gr1[dr1]));
        }
    }
    __syncthreads();

    for (int sub = 0; sub < 2; ++sub) {
        int q = wid * 2 + sub;
        if (q < gqa_rep) {
            int64_t h_off = ((int64_t)m * a.n_head + qh0 + q) * 256;
            int64_t ds_off = ((int64_t)m * a.n_head + qh0 + q) * 16;
#pragma unroll
            for (int b32 = 0; b32 < 8; ++b32) {
                float v = lf_bf(sm.out[q][b32 * 32 + lane]);
                q4_warp_store_bf16_q8(v, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void q4_qsa_attn_reduce_gate_q8_fast(const __grid_constant__ Q4QsaArgs a) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || m >= a.m || a.hd != 256 || split_k <= 0 || split_k > 64) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_wmax[2];
    __shared__ float s_wsum[2];
    __shared__ int s_wcnt[2];
    __shared__ int s_idx[64];
    __shared__ float s_wt[64];

    float2 ml = make_float2(-INFINITY, 0.f);
    int active = 0;
    uint32_t amask = 0u;
    if (wid < 2) {
        if (tid < split_k) {
            ml = a.part_ml[((int64_t)m * split_k + tid) * a.n_head + h];
        }
        active = (tid < split_k && ml.y > 0.f) ? 1 : 0;
        float wmax = lf_warp_max(active ? ml.x : -INFINITY);
        amask = __ballot_sync(0xffffffffu, active);
        if (lane == 0) {
            s_wmax[wid] = wmax;
            s_wcnt[wid] = __popc(amask);
        }
    }
    __syncthreads();

    if (wid < 2) {
        float m_max = fmaxf(s_wmax[0], s_wmax[1]);
        float w = active ? __expf(ml.x - m_max) : 0.f;
        float wsum = lf_warp_sum(active ? (ml.y * w) : 0.f);
        if (lane == 0) s_wsum[wid] = wsum;
        if (active) {
            int dst = (wid == 0 ? 0 : s_wcnt[0]) + __popc(amask & ((1u << lane) - 1u));
            s_idx[dst] = tid;
            s_wt[dst] = w;
        }
    }
    __syncthreads();

    int n_act = s_wcnt[0] + s_wcnt[1];
    float l_tot = s_wsum[0] + s_wsum[1];
    float o_acc = 0.f;
    int64_t base_pidx = (int64_t)m * split_k * a.n_head + h;
    int64_t sk_stride = (int64_t)a.n_head * 256;
    const float* po_base = a.part_o + base_pidx * 256 + tid;
    for (int k = 0; k < n_act; ++k) {
        o_acc = fmaf(po_base[(int64_t)s_idx[k] * sk_stride], s_wt[k], o_acc);
    }
    int64_t h_off = ((int64_t)m * a.n_head + h) * 256;
    float gv = a.gate_out[h_off + tid];
    float out_v = ((l_tot > 0.f) ? (o_acc / l_tot) : 0.f) * lf_sigmoid(gv);
    q4_warp_store_bf16_q8(out_v, h_off + wid * 32, ((int64_t)m * a.n_head + h) * 16 + wid * 2, a.out_bf16, a.out_q8, a.out_ds);
}

// Merge `split_k` online-softmax partials, apply `sigmoid(gate)`, and write `out_bf16` + `Q8_1_16` `(out_q8, out_ds)`.
// `grid = [n_head, M, 1], block = [256, 1, 1]`.
LF_KERNEL(q4_qsa_attn_reduce_gate_q8, Q4QsaArgs) {
    lf_pdl_wait();
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || m >= a.m || a.hd != 256) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    float m_max = -INFINITY;
    for (int sk = 0; sk < split_k; ++sk) {
        float2 ml = a.part_ml[((int64_t)m * split_k + sk) * a.n_head + h];
        if (ml.y > 0.f) m_max = fmaxf(m_max, ml.x);
    }
    float l_tot = 0.f;
    float o_acc = 0.f;
    for (int sk = 0; sk < split_k; ++sk) {
        int64_t pidx = ((int64_t)m * split_k + sk) * a.n_head + h;
        float2 ml = a.part_ml[pidx];
        if (ml.y > 0.f) {
            float w = expf(ml.x - m_max);
            l_tot += ml.y * w;
            o_acc += a.part_o[pidx * 256 + tid] * w;
        }
    }
    int64_t h_off = ((int64_t)m * a.n_head + h) * 256;
    float gv = a.gate_out[h_off + tid];
    float out_v = ((l_tot > 0.f) ? (o_acc / l_tot) : 0.f) * lf_sigmoid(gv);
    q4_warp_store_bf16_q8(out_v, h_off + wid * 32, ((int64_t)m * a.n_head + h) * 16 + wid * 2, a.out_bf16, a.out_q8, a.out_ds);
    lf_pdl_launch();
}

// ============================================================================
// 5. 256-Expert Softmax Top-8 Router, Shared-Expert SwiGLU,Combine & Argmax
// ============================================================================

// Single-CTA 256-expert Softmax top-K (`top_k <= 8`) router + prefix-scan `expert_offsets` & `dst2src` builder!
// `grid = [1, 1, 1], block = [256, 1, 1]` (8 warps process `M` tokens in parallel, then build `expert_offsets[0..=n_experts]` + `dst2src`).
LF_KERNEL(q4_router_top8_softmax, Q4MoeArgs) {
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cursor[256];

    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ne = a.n_experts;
    int k_sel = a.top_k;
    if (ne > 256 || k_sel <= 0 || k_sel > 8 || a.m <= 0) { lf_pdl_launch(); return; }

    // Ultra-fast `M == 1, ne == 256, k_sel == 8` path: uses ALL 256 threads (1 thread per expert,
    // 1 `expf`/thread instead of 8, zero `atomicAdd`s, 1-shot coalesced `expert_offsets` store)!
    if (a.m == 1 && ne == 256 && k_sel == 8) {
        float* s_wmax = (float*)s_counts;          // [8]
        float* s_wsum = s_wmax + 8;                // [8]
        float* s_cand_v = s_wmax + 16;             // [64]
        int32_t* s_cand_e = s_counts + 80;         // [64]
        int32_t* s_sel_e = s_counts + 144;         // [8]

        float v = __ldg(a.router_logits + tid);
        float bv = v;
        int be = tid;
        // 15-shuffle in-register warp bitonic sort descending by (val desc, id asc):
        // lanes 0..7 hold the warp's exact top-8 AND lane 0 holds `wmx`!
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, j);
                int oe = __shfl_xor_sync(0xffffffffu, be, j);
                bool desc = ((lane & k) == 0);
                bool o_better = (ov > bv) || (ov == bv && oe < be);
                bool swap = (lane < (lane ^ j)) ? (desc ? o_better : !o_better) : (desc ? !o_better : o_better);
                if (swap) { bv = ov; be = oe; }
            }
        }
        if (lane == 0) s_wmax[wid] = bv;
        if (lane < 8) {
            s_cand_v[wid * 8 + lane] = bv;
            s_cand_e[wid * 8 + lane] = be;
        }
        __syncthreads();

        float mx = (lane < 8) ? s_wmax[lane] : -INFINITY;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        mx = __shfl_sync(0xffffffffu, mx, 0);

        float p = expf(v - mx);
        float wsm = lf_warp_sum(p);
        if (lane == 0) s_wsum[wid] = wsm;
        __syncthreads();

        if (wid == 0) {
            float tot_e = (lane < 8) ? s_wsum[lane] : 0.f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot_e += __shfl_xor_sync(0xffffffffu, tot_e, off);
            tot_e = __shfl_sync(0xffffffffu, tot_e, 0);
            float inv_e = 1.f / tot_e;

            float cp0 = expf(s_cand_v[lane] - mx) * inv_e;
            float cp1 = expf(s_cand_v[lane + 32] - mx) * inv_e;
            int   ce0 = s_cand_e[lane];
            int   ce1 = s_cand_e[lane + 32];
            float my_sel_w = 0.f;
            float wsum = 0.f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float bp = cp0;
                int se = ce0;
                if (cp1 > bp || (cp1 == bp && ce1 < se)) {
                    bp = cp1;
                    se = ce1;
                }
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    float op = __shfl_xor_sync(0xffffffffu, bp, mask);
                    int oe = __shfl_xor_sync(0xffffffffu, se, mask);
                    if (op > bp || (op == bp && oe < se)) {
                        bp = op;
                        se = oe;
                    }
                }
                if (ce0 == se) cp0 = -1.f;
                if (ce1 == se) cp1 = -1.f;
                if (lane == r) {
                    my_sel_w = bp;
                    int safe_e = (se >= 0 && se < 256) ? se : 0;
                    s_sel_e[r] = safe_e;
                    a.out_ids[r] = safe_e;
                    a.expert_offsets[257 + r] = safe_e;
                }
                wsum += bp;
            }
            if (lane < 8) {
                float inv = a.route_scale / fmaxf(wsum, 6.103515625e-5f);
                a.out_weights[lane] = my_sel_w * inv;
            }
        }
        __syncthreads();

        int e0 = s_sel_e[0], e1 = s_sel_e[1], e2 = s_sel_e[2], e3 = s_sel_e[3];
        int e4 = s_sel_e[4], e5 = s_sel_e[5], e6 = s_sel_e[6], e7 = s_sel_e[7];
        int excl = (int)(e0 < tid) + (int)(e1 < tid) + (int)(e2 < tid) + (int)(e3 < tid)
                 + (int)(e4 < tid) + (int)(e5 < tid) + (int)(e6 < tid) + (int)(e7 < tid);
        a.expert_offsets[tid] = excl;
        if (tid < 8) {
            int me = s_sel_e[tid];
            int pos = (int)(e0 < me) + (int)(e1 < me) + (int)(e2 < me) + (int)(e3 < me)
                    + (int)(e4 < me) + (int)(e5 < me) + (int)(e6 < me) + (int)(e7 < me);
            a.dst2src[pos] = tid;
            if (tid == 0) a.expert_offsets[256] = 8;
        }
        lf_pdl_launch();
        return;
    }

    s_counts[tid] = 0;
    __syncthreads();

    for (int m = wid; m < a.m; m += 8) {
        const float* rl = a.router_logits + (int64_t)m * ne;
        float lv[8];
        float mx = -INFINITY;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            float v = (ei < ne) ? rl[ei] : -INFINITY;
            lv[q] = v;
            mx = fmaxf(mx, v);
        }
        mx = lf_warp_max(mx);

        float pv[8];
        float lsum = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            pv[q] = (ei < ne) ? expf(lv[q] - mx) : 0.f;
            lsum += pv[q];
        }
        float inv_e = 1.f / lf_warp_sum(lsum);
        float sv[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            pv[q] *= inv_e;
            sv[q] = (ei < ne) ? pv[q] : -1.f;
        }

        float my_sel_w = 0.f;
        float wsum = 0.f;
        for (int r = 0; r < k_sel; ++r) {
            float best_p = -1.f;
            int best_e = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int ei = lane + 32 * q;
                if (sv[q] > best_p || (sv[q] == best_p && ei < best_e)) {
                    best_p = sv[q];
                    best_e = ei;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float op = __shfl_xor_sync(0xffffffffu, best_p, mask);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                if (op > best_p || (op == best_p && oe < best_e)) {
                    best_p = op;
                    best_e = oe;
                }
            }
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (best_e == lane + 32 * q) sv[q] = -1.f;
            }
            if (lane == r) my_sel_w = best_p;
            wsum += best_p;
            if (lane == 0) {
                int safe_e = (best_e >= 0 && best_e < ne) ? best_e : 0;
                a.out_ids[(int64_t)m * k_sel + r] = safe_e;
                if (a.m == 1) a.expert_offsets[ne + 1 + r] = safe_e;
                atomicAdd(&s_counts[safe_e], 1);
            }
        }
        if (lane < k_sel) {
            float inv = a.route_scale / fmaxf(wsum, 6.103515625e-5f);
            a.out_weights[(int64_t)m * k_sel + lane] = my_sel_w * inv;
        }
    }
    __syncthreads();

    // Parallel 8-warp exclusive prefix sum over `s_counts[0..ne]` + parallel 4-warp LPT active-expert compaction!
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_pcnt[4];
    __shared__ int32_t s_plpt[4][128];
    {
        int cnt = (tid < ne) ? s_counts[tid] : 0;
        int scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += n;
        }
        if (lane == 31) s_wsum[wid] = scan;

        // Warps 4..7 (4 warps in parallel!) compact LPT buckets `pass = 0..3` (`cnt >= 4, 3, 2, 1`) into `s_plpt[pass]`!
        if (a.m > 1 && wid >= 4 && wid < 8) {
            int pass = wid - 4;
            int loc_n = 0;
            for (int base_e = 0; base_e < ne; base_e += 32) {
                int ex = base_e + lane;
                int c = (ex < ne) ? s_counts[ex] : 0;
                int active = (pass == 0) ? (c >= 4) : (c == (4 - pass));
                uint32_t mask = __ballot_sync(0xffffffffu, active);
                if (active) {
                    int pos = loc_n + __popc(mask & ((1u << lane) - 1u));
                    if (pos < 128) s_plpt[pass][pos] = ex;
                }
                loc_n += __popc(mask);
            }
            if (lane == 0) s_pcnt[pass] = loc_n;
        }
        __syncthreads();

        int w_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) w_off += s_wsum[w];
        }
        int excl = w_off + scan - cnt;
        if (tid < ne) {
            a.expert_offsets[tid] = excl;
            s_cursor[tid] = excl;
        }
        if (tid == 0) {
            int tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wsum[w];
            a.expert_offsets[ne] = tot;
        }
        if (a.m > 1 && wid < 4) {
            int c0 = s_pcnt[0], c1 = s_pcnt[1], c2 = s_pcnt[2], c3 = s_pcnt[3];
            int p_off = (wid == 0) ? 0 : ((wid == 1) ? c0 : ((wid == 2) ? (c0 + c1) : (c0 + c1 + c2)));
            int p_cnt = s_pcnt[wid];
            for (int k = lane; k < p_cnt; k += 32) {
                if (p_off + k < 128) {
                    a.expert_offsets[ne + 2 + p_off + k] = s_plpt[wid][k];
                }
            }
            if (wid == 0 && lane == 0) {
                int n_act = c0 + c1 + c2 + c3;
                a.expert_offsets[ne + 1] = (n_act < 128) ? n_act : 128;
            }
        }
    }
    __syncthreads();

    int total_pairs = a.m * k_sel;
    for (int i = tid; i < total_pairs; i += 256) {
        int ex = a.out_ids[i];
        int pos = atomicAdd(&s_cursor[ex], 1);
        a.dst2src[pos] = i;
    }
    lf_pdl_launch();
}

// 2-Stage Parallel 256-expert Softmax top-K router for prefill (`M > 8`) -> 10x faster than single-CTA!
// Stage 1: `grid = [ceil(M / 8), 1, 1], block = [256, 1, 1]` (1 warp/token -> writes `out_ids` & `out_weights`).
LF_KERNEL(q4_router_top8_stage1, Q4MoeArgs) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int m = (int)blockIdx.x * 8 + wid;
    int ne = a.n_experts;
    int k_sel = a.top_k;
    if (m >= a.m || ne > 256 || k_sel <= 0 || k_sel > 8) return;

    const float* rl = a.router_logits + (int64_t)m * ne;
    float lv[8];
    float mx = -INFINITY;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        int ei = lane + 32 * q;
        float v = (ei < ne) ? rl[ei] : -INFINITY;
        lv[q] = v;
        mx = fmaxf(mx, v);
    }
    mx = lf_warp_max(mx);

    float pv[8];
    float lsum = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        int ei = lane + 32 * q;
        pv[q] = (ei < ne) ? expf(lv[q] - mx) : 0.f;
        lsum += pv[q];
    }
    float inv_s = 1.f / lf_warp_sum(lsum);
    float sv[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        int ei = lane + 32 * q;
        sv[q] = (ei < ne) ? (pv[q] * inv_s) : -1.f;
    }

    float sel_w[8];
    float wsum = 0.f;
    for (int r = 0; r < k_sel; ++r) {
        float best_p = -1.f;
        int best_e = 0x7fffffff;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            if (sv[q] > best_p || (sv[q] == best_p && ei < best_e)) {
                best_p = sv[q];
                best_e = ei;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float op = __shfl_xor_sync(0xffffffffu, best_p, mask);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
            if (op > best_p || (op == best_p && oe < best_e)) {
                best_p = op;
                best_e = oe;
            }
        }
        best_e = min(best_e, ne - 1);
        if ((best_e & 31) == lane) sv[best_e >> 5] = -1.f;
        if (lane == 0) {
            a.out_ids[(int64_t)m * k_sel + r] = best_e;
            sel_w[r] = best_p;
            wsum += best_p;
        }
    }
    if (lane == 0) {
        float inv = a.route_scale / fmaxf(wsum, 6.103515625e-5f);
        for (int r = 0; r < k_sel; ++r) {
            a.out_weights[(int64_t)m * k_sel + r] = sel_w[r] * inv;
        }
    }
}

// Stage 2: histogram + prefix sum + scatter `dst2src` (`grid = [1, 1, 1], block = [256, 1, 1]`).
LF_KERNEL(q4_router_top8_stage2, Q4MoeArgs) {
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cursor[256];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ne = a.n_experts;
    int total_pairs = a.m * a.top_k;
    if (ne > 256 || total_pairs <= 0) return;

    s_counts[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total_pairs; i += 256) {
        atomicAdd(&s_counts[a.out_ids[i]], 1);
    }
    __syncthreads();

    if (wid == 0) {
        int running = 0;
        for (int base_e = 0; base_e < ne; base_e += 32) {
            int ex = base_e + lane;
            int cnt = (ex < ne) ? s_counts[ex] : 0;
            int scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            int excl = running + scan - cnt;
            if (ex < ne) {
                a.expert_offsets[ex] = excl;
                s_cursor[ex] = excl;
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) a.expert_offsets[ne] = running;
    } else if (wid == 1 && total_pairs <= 128 && a.m > 1) {
        int n_act = 0;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            for (int base_e = 0; base_e < ne; base_e += 32) {
                int ex = base_e + lane;
                int cnt = (ex < ne) ? s_counts[ex] : 0;
                int active = (pass == 0) ? (cnt >= 4) : (cnt == (4 - pass));
                uint32_t mask = __ballot_sync(0xffffffffu, active);
                if (active) {
                    int pos = n_act + __popc(mask & ((1u << lane) - 1u));
                    if (pos < 128) a.expert_offsets[ne + 2 + pos] = ex;
                }
                n_act += __popc(mask);
            }
        }
        if (lane == 0) {
            a.expert_offsets[ne + 1] = (n_act < 128) ? n_act : 128;
        }
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        int ex = a.out_ids[i];
        int pos = atomicAdd(&s_cursor[ex], 1);
        a.dst2src[pos] = i;
    }
}

// Qwen3.8-Flash-Next (`ne <= 512`, `1 <= top_k <= 16`): Softmax top-K router + histogram + prefix sum + LPT compaction.
// `grid = [1, 1, 1], block = [256, 1, 1]` (decode / MTP verify `M <= 8`).
LF_KERNEL(q4_router_top16_softmax, Q4MoeArgs) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];
    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ne = a.n_experts;
    int k_sel = a.top_k;
    if (ne <= 0 || ne > 512 || k_sel <= 0 || k_sel > 16 || a.m <= 0) { lf_pdl_launch(); return; }

    s_counts[tid] = 0;
    s_counts[tid + 256] = 0;
    __syncthreads();

    for (int m = wid; m < a.m; m += 8) {
        const float* rl = a.router_logits + (int64_t)m * ne;
        float lv[16];
        float mx = -INFINITY;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            int ei = lane + 32 * q;
            float v = (ei < ne) ? rl[ei] : -INFINITY;
            lv[q] = v;
            mx = fmaxf(mx, v);
        }
        mx = lf_warp_max(mx);

        float lsum = 0.f;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            int ei = lane + 32 * q;
            lv[q] = (ei < ne) ? expf(lv[q] - mx) : 0.f;
            lsum += lv[q];
        }
        float inv_e = 1.f / lf_warp_sum(lsum);
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            int ei = lane + 32 * q;
            lv[q] = (ei < ne) ? (lv[q] * inv_e) : -1.f;
        }

        float my_sel_w = 0.f;
        float wsum = 0.f;
        for (int r = 0; r < k_sel; ++r) {
            float best_p = -1.f;
            int best_e = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                int ei = lane + 32 * q;
                if (lv[q] > best_p || (lv[q] == best_p && ei < best_e)) {
                    best_p = lv[q];
                    best_e = ei;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float op = __shfl_xor_sync(0xffffffffu, best_p, mask);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                if (op > best_p || (op == best_p && oe < best_e)) {
                    best_p = op;
                    best_e = oe;
                }
            }
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                if (best_e == lane + 32 * q) lv[q] = -1.f;
            }
            if (lane == r) my_sel_w = best_p;
            wsum += best_p;
            if (lane == 0) {
                int safe_e = (best_e >= 0 && best_e < ne) ? best_e : 0;
                a.out_ids[(int64_t)m * k_sel + r] = safe_e;
                if (a.m == 1) a.expert_offsets[ne + 1 + r] = safe_e;
                atomicAdd(&s_counts[safe_e], 1);
            }
        }
        if (lane < k_sel) {
            float inv = a.route_scale / fmaxf(wsum, 6.103515625e-5f);
            a.out_weights[(int64_t)m * k_sel + lane] = my_sel_w * inv;
        }
    }
    __syncthreads();

    if (wid == 0) {
        int running = 0;
        for (int base_e = 0; base_e < ne; base_e += 32) {
            int ex = base_e + lane;
            int cnt = (ex < ne) ? s_counts[ex] : 0;
            int scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            int excl = running + scan - cnt;
            if (ex < ne) {
                a.expert_offsets[ex] = excl;
                s_cursor[ex] = excl;
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) a.expert_offsets[ne] = running;
    } else if (wid == 1 && a.m > 1) {
        int n_act = 0;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            for (int base_e = 0; base_e < ne; base_e += 32) {
                int ex = base_e + lane;
                int cnt = (ex < ne) ? s_counts[ex] : 0;
                int active = (pass == 0) ? (cnt >= 4) : (cnt == (4 - pass));
                uint32_t mask = __ballot_sync(0xffffffffu, active);
                if (active) {
                    int pos = n_act + __popc(mask & ((1u << lane) - 1u));
                    if (pos < 256) a.expert_offsets[ne + 2 + pos] = ex;
                }
                n_act += __popc(mask);
            }
        }
        if (lane == 0) a.expert_offsets[ne + 1] = (n_act < 256) ? n_act : 256;
    }
    __syncthreads();

    int total_pairs = a.m * k_sel;
    for (int i = tid; i < total_pairs; i += 256) {
        int ex = a.out_ids[i];
        int pos = atomicAdd(&s_cursor[ex], 1);
        a.dst2src[pos] = i;
    }
    lf_pdl_launch();
}

// 2-Stage Parallel 512-expert Softmax top-K router (`ne <= 512`, `1 <= top_k <= 16`) for prefill (`M > 8`).
LF_KERNEL(q4_router_top16_stage1, Q4MoeArgs) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int m = (int)blockIdx.x * 8 + wid;
    int ne = a.n_experts;
    int k_sel = a.top_k;
    if (m >= a.m || ne <= 0 || ne > 512 || k_sel <= 0 || k_sel > 16) return;

    const float* rl = a.router_logits + (int64_t)m * ne;
    float lv[16];
    float mx = -INFINITY;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        int ei = lane + 32 * q;
        float v = (ei < ne) ? rl[ei] : -INFINITY;
        lv[q] = v;
        mx = fmaxf(mx, v);
    }
    mx = lf_warp_max(mx);

    float lsum = 0.f;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        int ei = lane + 32 * q;
        lv[q] = (ei < ne) ? expf(lv[q] - mx) : 0.f;
        lsum += lv[q];
    }
    float inv_s = 1.f / lf_warp_sum(lsum);
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        int ei = lane + 32 * q;
        lv[q] = (ei < ne) ? (lv[q] * inv_s) : -1.f;
    }

    float my_sel_w = 0.f;
    float wsum = 0.f;
    for (int r = 0; r < k_sel; ++r) {
        float best_p = -1.f;
        int best_e = 0x7fffffff;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            int ei = lane + 32 * q;
            if (lv[q] > best_p || (lv[q] == best_p && ei < best_e)) {
                best_p = lv[q];
                best_e = ei;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float op = __shfl_xor_sync(0xffffffffu, best_p, mask);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
            if (op > best_p || (op == best_p && oe < best_e)) {
                best_p = op;
                best_e = oe;
            }
        }
        best_e = min(best_e, ne - 1);
        if ((best_e & 31) == lane) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                if (lane + 32 * q == best_e) lv[q] = -1.f;
            }
        }
        if (lane == r) my_sel_w = best_p;
        wsum += best_p;
        if (lane == 0) a.out_ids[(int64_t)m * k_sel + r] = best_e;
    }
    if (lane < k_sel) {
        float inv = a.route_scale / fmaxf(wsum, 6.103515625e-5f);
        a.out_weights[(int64_t)m * k_sel + lane] = my_sel_w * inv;
    }
}

LF_KERNEL(q4_router_top16_stage2, Q4MoeArgs) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ne = a.n_experts;
    int total_pairs = a.m * a.top_k;
    if (ne <= 0 || ne > 512 || total_pairs <= 0) return;

    s_counts[tid] = 0;
    s_counts[tid + 256] = 0;
    __syncthreads();
    for (int i = tid; i < total_pairs; i += 256) {
        atomicAdd(&s_counts[a.out_ids[i]], 1);
    }
    __syncthreads();

    if (wid == 0) {
        int running = 0;
        for (int base_e = 0; base_e < ne; base_e += 32) {
            int ex = base_e + lane;
            int cnt = (ex < ne) ? s_counts[ex] : 0;
            int scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            int excl = running + scan - cnt;
            if (ex < ne) {
                a.expert_offsets[ex] = excl;
                s_cursor[ex] = excl;
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) a.expert_offsets[ne] = running;
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        int ex = a.out_ids[i];
        int pos = atomicAdd(&s_cursor[ex], 1);
        a.dst2src[pos] = i;
    }
}

// Shared-expert SwiGLU: `silu(sh_gate) * sh_up` -> `sh_bf16` + `Q8_1_16` `(sh_q8, sh_ds)`.
// `grid = [ceil(sh_inter / 256), M, 1], block = [256, 1, 1]`.
LF_KERNEL(q4_swiglu_q8, Q4MoeArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) { lf_pdl_launch(); return; }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_blk32 = a.sh_inter >> 5;
    int b32 = (int)blockIdx.x * 8 + wid;
    if (b32 >= n_blk32) { lf_pdl_launch(); return; }

    int i = b32 * 32 + lane;
    int64_t off = (int64_t)m * a.sh_inter;
    float gv, uv;
    if (a.sh_up != nullptr) {
        gv = a.sh_gate[off + i];
        uv = a.sh_up[off + i];
    } else {
        int64_t row_off = (int64_t)m * (2 * a.sh_inter);
        gv = a.sh_gate[row_off + i];
        uv = a.sh_gate[row_off + a.sh_inter + i];
    }
    float y = lf_silu(gv) * uv;
    q4_warp_store_bf16_q8(y, off + b32 * 32, (int64_t)m * (a.sh_inter >> 4) + b32 * 2, a.sh_bf16, a.sh_q8, a.sh_ds);
    lf_pdl_launch();
}

// Fused shared-expert sigmoid gate + MoE `top_k` partial reduction + either:
// - `write_bf16_partial == 0` (`TP=1`): direct HC scatter `res_hc[m, s, i] += acc * inject_w[m, s]`, OR
// - `write_bf16_partial != 0` (`TP=2`): write `bf16_t partial_out[m, i]` for `tp2_push_sum_bf16` AllReduce!
// Supports dynamic `gridDim.x >= 1` and `blockDim.x` (e.g. `[4, m, 1] x [128, 1, 1]` on 170-SM RTX 5090!).
LF_KERNEL(q4_moe_shexp_combine, Q4MoeArgs) {
    __shared__ float sm[32];
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = (int)blockDim.x >> 5;
    int n = a.n_embd;
    int n4 = n >> 2;
    int64_t cbase = (int64_t)m * n;

    const float4* cur4 = (const float4*)(a.cur_f32 + cbase);
    const float4* gw4 = (const float4*)a.shexp_gate_w;
    float gdot = 0.f;
    for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
        float4 c = __ldg(cur4 + i4);
        float4 g = __ldg(gw4 + i4);
        gdot = fmaf(c.x, g.x, fmaf(c.y, g.y, fmaf(c.z, g.z, fmaf(c.w, g.w, gdot))));
    }
    gdot = lf_warp_sum(gdot);
    if (lane == 0) sm[wid] = gdot;
    __syncthreads();
    float gt = (lane < n_warps) ? sm[lane] : 0.f;
    float sh_g = lf_sigmoid(lf_warp_sum(gt));

    const float4* sh4 = (const float4*)(a.sh_down + cbase);
    const float4* ep4 = (const float4*)(a.exp_partials + (int64_t)m * a.top_k * n);
    int i4_start = (int)blockIdx.x * (int)blockDim.x + tid;
    int i4_step = (int)gridDim.x * (int)blockDim.x;
    if (a.write_bf16_partial != 0) {
        uint2* dst2 = (uint2*)(((bf16_t*)a.res_hc_or_bf16) + cbase);
        for (int i4 = i4_start; i4 < n4; i4 += i4_step) {
            float4 s = __ldg(sh4 + i4);
            float4 acc = make_float4(sh_g * s.x, sh_g * s.y, sh_g * s.z, sh_g * s.w);
            for (int k = 0; k < a.top_k; ++k) {
                float4 e = __ldg(ep4 + (int64_t)k * n4 + i4);
                acc.x += e.x; acc.y += e.y; acc.z += e.z; acc.w += e.w;
            }
            __nv_bfloat162 lo = __floats2bfloat162_rn(acc.x, acc.y);
            __nv_bfloat162 hi = __floats2bfloat162_rn(acc.z, acc.w);
            dst2[i4] = make_uint2(*(const uint32_t*)&lo, *(const uint32_t*)&hi);
        }
    } else {
        float4* rhc4 = (float4*)(((float*)a.res_hc_or_bf16) + (int64_t)m * a.hc * n);
        float iw0 = a.inject_w[(int64_t)m * a.hc + 0];
        float iw1 = (a.hc > 1) ? a.inject_w[(int64_t)m * a.hc + 1] : 0.f;
        float iw2 = (a.hc > 2) ? a.inject_w[(int64_t)m * a.hc + 2] : 0.f;
        float iw3 = (a.hc > 3) ? a.inject_w[(int64_t)m * a.hc + 3] : 0.f;
        for (int i4 = i4_start; i4 < n4; i4 += i4_step) {
            float4 s = __ldg(sh4 + i4);
            float4 acc = make_float4(sh_g * s.x, sh_g * s.y, sh_g * s.z, sh_g * s.w);
            for (int k = 0; k < a.top_k; ++k) {
                float4 e = __ldg(ep4 + (int64_t)k * n4 + i4);
                acc.x += e.x; acc.y += e.y; acc.z += e.z; acc.w += e.w;
            }
            auto add_hc = [&](int s_idx, float iw) {
                float4 cur = rhc4[(int64_t)s_idx * n4 + i4];
                cur.x = fmaf(acc.x, iw, cur.x);
                cur.y = fmaf(acc.y, iw, cur.y);
                cur.z = fmaf(acc.z, iw, cur.z);
                cur.w = fmaf(acc.w, iw, cur.w);
                rhc4[(int64_t)s_idx * n4 + i4] = cur;
            };
            add_hc(0, iw0);
            if (a.hc > 1) add_hc(1, iw1);
            if (a.hc > 2) add_hc(2, iw2);
            if (a.hc > 3) add_hc(3, iw3);
        }
    }
    lf_pdl_launch();
}

// 2-stage F32 greedy argmax (`tie -> lower token ID`):
// Stage 1: `grid = [num_parts, M, 1], block = [256, 1, 1]` (`num_parts <= 64`).
LF_KERNEL(q4_argmax_stage1, Q4ArgmaxArgs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    lf_pdl_wait();
    int part = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (part >= a.num_parts || m >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int per = (a.vocab + a.num_parts - 1) / a.num_parts;
    int c_lo = part * per;
    int c_hi = min(a.vocab, c_lo + per);
    const float* lrow = a.logits + (int64_t)m * a.vocab;

    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;
    for (int c = c_lo + tid; c < c_hi; c += 256) {
        float v = lrow[c];
        if (v > best_v || (v == best_v && c < best_i)) {
            best_v = v;
            best_i = c;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            a.part_vals[(int64_t)m * a.num_parts + part] = bv;
            a.part_idxs[(int64_t)m * a.num_parts + part] = bi;
        }
    }
    lf_pdl_launch();
}

// Stage 2: `grid = [1, M, 1], block = [64, 1, 1]` (`num_parts <= 64`).
LF_KERNEL(q4_argmax_stage2, Q4ArgmaxArgs) {
    __shared__ float s_val[2];
    __shared__ int32_t s_idx[2];
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float bv = (tid < a.num_parts) ? a.part_vals[(int64_t)m * a.num_parts + tid] : -INFINITY;
    int32_t bi = (tid < a.num_parts) ? a.part_idxs[(int64_t)m * a.num_parts + tid] : 0x7fffffff;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float v0 = s_val[0], v1 = s_val[1];
        int32_t i0 = s_idx[0], i1 = s_idx[1];
        int32_t out_i = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
        if (out_i < 0 || (a.vocab > 0 && out_i >= a.vocab)) out_i = 0;
        a.out_toks[m] = out_i;
    }
    lf_pdl_launch();
}

// Compact winning tree path KV slots `pos0 + path[r] -> pos0 + r` (`r = 1..a.m`, `path[r] >= r` strictly increasing)
// across all `a.layer` (= `n_qsa_layers`) layers in ONE launch (`grid = [n_qsa_layers, 1, 1]`, `block = [256, 1, 1]`).
// `a.frame[0] = pos0`, `a.frame[1] = live_slot`, `a.row_slot = const int32_t* path[0..a.m]`.
LF_KERNEL(q4_qsa_commit_tree_kv, Q4QsaArgs) {
    lf_pdl_wait();
    int il = (int)blockIdx.x;
    if (il >= a.layer || a.m <= 1) { lf_pdl_launch(); return; }
    int tid = (int)threadIdx.x;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    int head_u32 = kv_q8 ? 68 : 128;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    uint32_t pos0 = a.frame[0];
    uint32_t sl = a.frame[1];
    uint32_t* base = a.kv_cache + (int64_t)sl * a.kv_slot_stride + (int64_t)il * a.ctx * slot_stride;
    for (int r = 1; r < a.m; ++r) {
        int src_node = a.row_slot[r];
        if (src_node != r) {
            const uint32_t* sp = base + (int64_t)(pos0 + (uint32_t)src_node) * slot_stride;
            uint32_t* dp = base + (int64_t)(pos0 + (uint32_t)r) * slot_stride;
            for (int64_t i = tid; i < slot_stride; i += 256) {
                dp[i] = sp[i];
            }
            __syncthreads();
        }
    }
    lf_pdl_launch();
}

// Gather winning tree path `path[0..a.m]` rows from `d_replay_qkv` (`a.qkvz`) -> `d_qkv` (`a.qkv_silu`)
// and `d_replay_ba` (`a.ba`) -> `d_ba` (`a.gb`) in ONE launch per GDN layer (`grid = [a.m, 1, 1], block = [256, 1, 1]`).
// `a.row_slot = const int32_t* path`, `a.gdn_idx = max_b`, `a.d_state = qkv_row_floats | (split_ba ? 0x10000 : 0)`.
LF_KERNEL(q4_gdn_gather_replay_path, Q4GdnArgs) {
    lf_pdl_wait();
    int r = (int)blockIdx.x;
    if (r >= a.m) { lf_pdl_launch(); return; }
    int tid = (int)threadIdx.x;
    int node = a.row_slot[r];
    int qkv_floats = a.d_state & 0xFFFF;
    bool split_ba = (a.d_state & 0x10000) != 0;
    int max_b = a.gdn_idx;
    int nv = a.n_v_heads;

    const float* qkv_src = a.qkvz + (int64_t)node * qkv_floats;
    float* qkv_dst = a.qkv_silu + (int64_t)r * qkv_floats;
    for (int i = tid; i < qkv_floats; i += 256) {
        qkv_dst[i] = qkv_src[i];
    }
    if (split_ba) {
        const float* b_src = a.ba + (int64_t)node * nv;
        const float* a_src = a.ba + (int64_t)(max_b + node) * nv;
        float* b_dst = a.gb + (int64_t)r * nv;
        float* a_dst = a.gb + (int64_t)(a.m + r) * nv;
        for (int i = tid; i < nv; i += 256) {
            b_dst[i] = b_src[i];
            a_dst[i] = a_src[i];
        }
    } else {
        int ba_floats = 2 * nv;
        const float* ba_src = a.ba + (int64_t)node * ba_floats;
        float* ba_dst = a.gb + (int64_t)r * ba_floats;
        for (int i = tid; i < ba_floats; i += 256) {
            ba_dst[i] = ba_src[i];
        }
    }
    lf_pdl_launch();
}
