// Native CUDA kernels for GLM-5.3-Flash (`glm5_next`):
//   - 4-stream mHC (Sinkhorn-20 + unweighted mean HyperHead)
//   - KDA linear attention (causal depthwise conv1d + SiLU, per-k_dim exponential decay, sigmoid-gated RMSNorm)
//   - NoPE MLA (absorbed Q/V projections, sparse/dense MQA over 512-d latent KV)
//   - DSA indexer with 4-token learned key-pool compression (`index_kpool=4`) + persistent tail
//   - Clamped SwiGLU (`swiglu_limit=10.0`) & FP32 sigmoid MoE router with `e_score_correction_bias`

#include "inkling2_common.cuh"

// ============================================================================
// ABI-verified C mirror structs (must match `crates/cuda/src/params.rs`)
// ============================================================================

struct Glm5EmbedArgs {
    const int32_t* tokens;
    const bf16_t* embed_w;
    bf16_t* streams_out;
    int32_t num_tokens;
    int32_t dim;
    int32_t vocab_size;
    int32_t _pad;
};
static_assert(sizeof(Glm5EmbedArgs) == 40, "Glm5EmbedArgs layout");

struct Glm5NormArgs {
    const bf16_t* inp;
    const bf16_t* weight;
    const bf16_t* bias;
    bf16_t* out;
    int32_t rows;
    int32_t dim;
    float eps;
    int32_t _pad;
};
static_assert(sizeof(Glm5NormArgs) == 48, "Glm5NormArgs layout");

struct Glm5KvWriteArgs {
    const bf16_t* src;
    bf16_t* cache;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t kv_rank;
    int32_t _pad;
};
static_assert(sizeof(Glm5KvWriteArgs) == 40, "Glm5KvWriteArgs layout");

struct Glm5RouterLogitsArgs {
    const bf16_t* x;
    const float* router_w;
    float* logits_out;
    int32_t num_tokens;
    int32_t n_experts;
    int32_t dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5RouterLogitsArgs) == 40, "Glm5RouterLogitsArgs layout");

struct Glm5MoeGateUpArgs {
    const bf16_t* x;
    const int32_t* topk_idx;
    const uint8_t* gate_codes;
    const uint8_t* gate_params;
    const float* gate_scales;
    const uint8_t* up_codes;
    const uint8_t* up_params;
    const float* up_scales;
    bf16_t* mid_out;
    int32_t num_tokens;
    int32_t top_k;
    int32_t dim;
    int32_t inter_local;
    int32_t is_nvfp4;
    float limit;
};
static_assert(sizeof(Glm5MoeGateUpArgs) == 96, "Glm5MoeGateUpArgs layout");

struct Glm5MoeDownArgs {
    const bf16_t* mid;
    const int32_t* topk_idx;
    const float* topk_w;
    const uint8_t* down_codes;
    const uint8_t* down_params;
    const float* down_scales;
    const bf16_t* shared_out;
    bf16_t* out;
    int32_t num_tokens;
    int32_t top_k;
    int32_t dim;
    int32_t inter_local;
    int32_t is_nvfp4;
    int32_t _pad;
};
static_assert(sizeof(Glm5MoeDownArgs) == 88, "Glm5MoeDownArgs layout");

struct Glm5ArgmaxArgs {
    const float* logits;
    float* out_val;
    int32_t* out_idx;
    int32_t vocab_local;
    int32_t vocab_start;
};
static_assert(sizeof(Glm5ArgmaxArgs) == 32, "Glm5ArgmaxArgs layout");

struct Glm5MhcPrepArgs {
    const bf16_t* streams;
    const float* fn_w;
    const float* base;
    const float* scale;
    const bf16_t* ln_w;
    float* post_out;
    float* comb_out;
    bf16_t* normed_out;
    int32_t num_tokens;
    int32_t dim;
    int32_t sinkhorn_iters;
    int32_t _pad;
    float hc_eps;
    float rms_eps;
};
static_assert(sizeof(Glm5MhcPrepArgs) == 88, "Glm5MhcPrepArgs layout");

struct Glm5MhcCombineArgs {
    bf16_t* streams;
    const bf16_t* sub_out;
    const float* post;
    const float* comb;
    int32_t num_tokens;
    int32_t dim;
};
static_assert(sizeof(Glm5MhcCombineArgs) == 40, "Glm5MhcCombineArgs layout");

struct Glm5MhcHeadArgs {
    const bf16_t* streams;
    const bf16_t* norm_w;
    bf16_t* out;
    int32_t num_tokens;
    int32_t dim;
    float eps;
    int32_t _pad;
};
static_assert(sizeof(Glm5MhcHeadArgs) == 40, "Glm5MhcHeadArgs layout");

struct Glm5KdaConvArgs {
    const bf16_t* q_in;
    const bf16_t* k_in;
    const bf16_t* v_in;
    const float* conv_w;
    float* conv_state;
    float* q_out;
    float* k_out;
    float* v_out;
    int32_t num_tokens;
    int32_t qkv_local;
};
static_assert(sizeof(Glm5KdaConvArgs) == 72, "Glm5KdaConvArgs layout");

struct Glm5KdaForgetArgs {
    const bf16_t* fb_in;
    const float* dt_bias;
    const float* a_log;
    const bf16_t* b_in;
    float* g_out;
    float* beta_out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    float lower_bound;
};
static_assert(sizeof(Glm5KdaForgetArgs) == 64, "Glm5KdaForgetArgs layout");

struct Glm5KdaRecurArgs {
    const float* q;
    const float* k;
    const float* v;
    const float* g;
    const float* beta;
    float* state;
    float* out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5KdaRecurArgs) == 72, "Glm5KdaRecurArgs layout");

struct Glm5KdaOutNormArgs {
    const float* x;
    const bf16_t* gate;
    const float* norm_w;
    bf16_t* out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    float eps;
};
static_assert(sizeof(Glm5KdaOutNormArgs) == 48, "Glm5KdaOutNormArgs layout");

struct Glm5KpoolCompressArgs {
    const bf16_t* k_in;
    const bf16_t* gate_in;
    const float* ape;
    float* tail_k;
    float* tail_g;
    bf16_t* k_pool;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t head_dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5KpoolCompressArgs) == 72, "Glm5KpoolCompressArgs layout");

struct Glm5DsaScoreTopkArgs {
    const bf16_t* q_idx;
    const bf16_t* weights_in;
    const bf16_t* k_pool;
    float* scores_scratch;
    int32_t* topk_out;
    int32_t* sel_counts;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    int32_t topk_tokens;
    int32_t max_groups;
    int32_t always_select_tail;
    int32_t _pad;
};
static_assert(sizeof(Glm5DsaScoreTopkArgs) == 88, "Glm5DsaScoreTopkArgs layout");

struct Glm5MlaAbsorbArgs {
    const bf16_t* inp;
    const bf16_t* w;
    bf16_t* out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t in_dim;
    int32_t out_dim;
};
static_assert(sizeof(Glm5MlaAbsorbArgs) == 40, "Glm5MlaAbsorbArgs layout");

struct Glm5MlaAttnArgs {
    const bf16_t* q_abs;
    const bf16_t* c_kv;
    const int32_t* topk_idx;
    const int32_t* sel_counts;
    bf16_t* out_lat;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t kv_rank;
    int32_t max_sel;
    float scale;
};
static_assert(sizeof(Glm5MlaAttnArgs) == 72, "Glm5MlaAttnArgs layout");

struct Glm5ClampedSwigluArgs {
    const bf16_t* gate;
    const bf16_t* up;
    bf16_t* out;
    int32_t n_elems;
    float limit;
};
static_assert(sizeof(Glm5ClampedSwigluArgs) == 32, "Glm5ClampedSwigluArgs layout");

struct Glm5MoeRouterArgs {
    const float* logits;
    const float* bias;
    int32_t* topk_idx;
    float* topk_w;
    int32_t num_tokens;
    int32_t n_experts;
    int32_t top_k;
    int32_t norm_topk_prob;
    float scaling_factor;
    int32_t _pad;
};
static_assert(sizeof(Glm5MoeRouterArgs) == 56, "Glm5MoeRouterArgs layout");

struct Glm5MhcNormArgs {
    const bf16_t* streams;
    bf16_t* flat_out;
    int32_t num_tokens;
    int32_t flat_dim;
    float rms_eps;
    int32_t _pad;
};
static_assert(sizeof(Glm5MhcNormArgs) == 32, "Glm5MhcNormArgs layout");

struct Glm5MhcFinishArgs {
    const bf16_t* streams;
    const float* proj_in;
    const float* base;
    const float* scale;
    const bf16_t* ln_w;
    float* post_out;
    float* comb_out;
    bf16_t* normed_out;
    int32_t num_tokens;
    int32_t dim;
    int32_t sinkhorn_iters;
    int32_t _pad;
    float hc_eps;
    float rms_eps;
};
static_assert(sizeof(Glm5MhcFinishArgs) == 88, "Glm5MhcFinishArgs layout");

struct Glm5MoeTileArgs {
    const int32_t* topk_idx;
    int32_t* sorted_pairs;
    int32_t* tile_exp;
    int32_t* tile_start;
    int32_t* tile_cnt;
    int32_t* num_tiles_out;
    int32_t total_pairs;
    int32_t n_experts;
};
static_assert(sizeof(Glm5MoeTileArgs) == 56, "Glm5MoeTileArgs layout");

struct Glm5MoeGroupedGuArgs {
    const bf16_t* x;
    const int32_t* sorted_pairs;
    const int32_t* tile_exp;
    const int32_t* tile_start;
    const int32_t* tile_cnt;
    const int32_t* num_tiles;
    const uint8_t* gate_codes;
    const uint8_t* gate_params;
    const float* gate_scales;
    const uint8_t* up_codes;
    const uint8_t* up_params;
    const float* up_scales;
    bf16_t* mid_out;
    int32_t top_k;
    int32_t dim;
    int32_t inter_local;
    float limit;
};
static_assert(sizeof(Glm5MoeGroupedGuArgs) == 120, "Glm5MoeGroupedGuArgs layout");

struct Glm5MoeGroupedDnArgs {
    const bf16_t* mid;
    const float* topk_w;
    const int32_t* sorted_pairs;
    const int32_t* tile_exp;
    const int32_t* tile_start;
    const int32_t* tile_cnt;
    const int32_t* num_tiles;
    const uint8_t* down_codes;
    const uint8_t* down_params;
    const float* down_scales;
    float* acc_f32;
    int32_t top_k;
    int32_t dim;
    int32_t inter_local;
    int32_t _pad;
};
static_assert(sizeof(Glm5MoeGroupedDnArgs) == 104, "Glm5MoeGroupedDnArgs layout");

struct Glm5CastArgs {
    const void* src;
    void* dst;
    int32_t n_elems;
    int32_t _pad;
};
static_assert(sizeof(Glm5CastArgs) == 24, "Glm5CastArgs layout");

struct Glm5MlaSplitkArgs {
    const bf16_t* q_abs;
    const bf16_t* c_kv;
    const int32_t* topk_idx;
    const int32_t* sel_counts;
    float* part_out;   // [n_heads, n_splits, kv_rank]
    float* part_ml;    // [n_heads, n_splits, 2] (m, l)
    bf16_t* out_lat;   // [n_heads, kv_rank]
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t n_heads;
    int32_t kv_rank;
    int32_t max_sel;
    int32_t n_splits;
    float scale;
};
static_assert(sizeof(Glm5MlaSplitkArgs) == 88, "Glm5MlaSplitkArgs layout");

struct Glm5MhcTapArgs {
    const bf16_t* streams;  // [num_tokens, 4, dim]
    bf16_t* taps_out;       // [num_tokens, n_taps, dim]
    int32_t num_tokens;
    int32_t dim;
    int32_t n_taps;
    int32_t tap_idx;
};
static_assert(sizeof(Glm5MhcTapArgs) == 32, "Glm5MhcTapArgs layout");

struct Glm5KdaConvSnapArgs {
    const bf16_t* q_in;
    const bf16_t* k_in;
    const bf16_t* v_in;
    const float* conv_w;
    float* conv_state;
    float* snap_conv_out;   // [num_tokens - 1, 3 * qkv_local, 3]
    float* q_out;
    float* k_out;
    float* v_out;
    int32_t num_tokens;
    int32_t qkv_local;
};
static_assert(sizeof(Glm5KdaConvSnapArgs) == 80, "Glm5KdaConvSnapArgs layout");

struct Glm5KdaRecurSnapArgs {
    const float* q;
    const float* k;
    const float* v;
    const float* g;
    const float* beta;
    float* state;
    float* snap_state_out;  // [num_tokens - 1, n_heads, hd, hd]
    float* out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5KdaRecurSnapArgs) == 80, "Glm5KdaRecurSnapArgs layout");

struct Glm5KpoolSnapArgs {
    const bf16_t* k_in;
    const bf16_t* gate_in;
    const float* ape;
    float* tail_k;
    float* tail_g;
    float* snap_tail_k_out; // [num_tokens - 1, 3, head_dim]
    float* snap_tail_g_out; // [num_tokens - 1, 3, head_dim]
    bf16_t* k_pool;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t head_dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5KpoolSnapArgs) == 88, "Glm5KpoolSnapArgs layout");

struct Glm5ArgmaxBatchArgs {
    const float* logits;    // [num_rows, vocab_local]
    float* out_vals;        // [num_rows]
    int32_t* out_idxs;      // [num_rows]
    int32_t num_rows;
    int32_t vocab_local;
    int32_t vocab_start;
    int32_t _pad;
};
static_assert(sizeof(Glm5ArgmaxBatchArgs) == 40, "Glm5ArgmaxBatchArgs layout");

struct Glm5MoeSortArgs {
    const int32_t* topk_idx;
    int32_t* dst2src;
    int32_t* expert_offsets;
    int32_t num_tokens;
    int32_t top_k;
    int32_t n_experts;
    int32_t _pad;
};
static_assert(sizeof(Glm5MoeSortArgs) == 40, "Glm5MoeSortArgs layout");

struct Glm5MoeReduceArgs {
    const float* partials;   // [num_tokens * top_k, dim]
    const bf16_t* shared;    // [num_tokens, dim]
    bf16_t* out;             // [num_tokens, dim]
    int32_t num_tokens;
    int32_t top_k;
    int32_t dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5MoeReduceArgs) == 40, "Glm5MoeReduceArgs layout");

struct Glm5EmbedMmArgs {
    const int32_t* tokens;    // >= 0: vocab id; < 0: mm_embeds[(-tok - 1)]
    const bf16_t* embed_w;
    const bf16_t* mm_embeds;  // [n_mm, dim]
    bf16_t* streams_out;      // [num_tokens, 4, dim]
    int32_t num_tokens;
    int32_t dim;
    int32_t vocab_size;
    int32_t n_mm;
};
static_assert(sizeof(Glm5EmbedMmArgs) == 48, "Glm5EmbedMmArgs layout");

struct Glm5VitBiasResArgs {
    const bf16_t* bias;       // [dim] (nullable)
    const bf16_t* res;        // [rows, dim] (nullable)
    bf16_t* x;                // [rows, dim] in-place
    int32_t rows;
    int32_t dim;
};
static_assert(sizeof(Glm5VitBiasResArgs) == 32, "Glm5VitBiasResArgs layout");

struct Glm5VitQkRopeArgs {
    const bf16_t* qkv;        // [n_patches, 3 * nh * hd]
    const bf16_t* qkv_bias;   // [3 * nh * hd]
    const bf16_t* q_norm_w;   // [hd]
    const bf16_t* k_norm_w;   // [hd]
    const float* cos_tbl;     // [n_patches, hd]
    const float* sin_tbl;     // [n_patches, hd]
    bf16_t* q_out;            // [n_patches, nh, hd]
    bf16_t* k_out;            // [n_patches, nh, hd]
    bf16_t* v_out;            // [n_patches, nh, hd]
    int32_t n_patches;
    int32_t n_heads;
    int32_t head_dim;
    float eps;
};
static_assert(sizeof(Glm5VitQkRopeArgs) == 88, "Glm5VitQkRopeArgs layout");

struct Glm5VitAttnArgs {
    const bf16_t* q;          // [n_patches, nh, hd]
    const bf16_t* k;          // [n_patches, nh, hd]
    const bf16_t* v;          // [n_patches, nh, hd]
    bf16_t* out;              // [n_patches, nh, hd]
    int32_t n_patches;
    int32_t n_heads;
    int32_t head_dim;
    float scale;
};
static_assert(sizeof(Glm5VitAttnArgs) == 48, "Glm5VitAttnArgs layout");

struct Glm5ClampedSwigluFusedArgs {
    const bf16_t* gu;      // [num_tokens, 2 * inter]
    bf16_t* out;           // [num_tokens, inter]
    int32_t num_tokens;
    int32_t inter;
    float limit;
    int32_t _pad;
};
static_assert(sizeof(Glm5ClampedSwigluFusedArgs) == 32, "Glm5ClampedSwigluFusedArgs layout");

struct Glm5VitGeluArgs {
    bf16_t* x;
    int32_t n_elems;
    int32_t _pad;
};
static_assert(sizeof(Glm5VitGeluArgs) == 16, "Glm5VitGeluArgs layout");

// ============================================================================
// Device helpers
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(bf16_t x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ bf16_t f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float glm5_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float glm5_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    v = glm5_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < n_warps) ? smem[lane] : 0.0f;
        x = glm5_warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float glm5_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// 1. mHC kernels (4 streams, Sinkhorn-20)
// ============================================================================

extern "C" __global__ void glm5_mhc_prep_f32(Glm5MhcPrepArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int d = a.dim;
    int flat_d = 4 * d;
    const bf16_t* s_ptr = a.streams + (size_t)tok * flat_d;

    __shared__ float smem[32];
    __shared__ float s_proj[24];
    __shared__ float s_pre[4];

    // 1. Unweighted RMSNorm over flattened [4 * D]
    float ss = 0.0f;
    for (int i = tid; i < flat_d; i += bdim) {
        float v = bf16_to_f32(s_ptr[i]);
        ss += v * v;
    }
    float total_ss = glm5_block_sum(ss, smem);
    float inv_rms = rsqrtf(total_ss / (float)flat_d + a.rms_eps);

    // 2. Linear projection fn_w [24, 4*D]
    for (int r = 0; r < 24; ++r) {
        const float* w_row = a.fn_w + (size_t)r * flat_d;
        float acc = 0.0f;
        for (int i = tid; i < flat_d; i += bdim) {
            acc += (bf16_to_f32(s_ptr[i]) * inv_rms) * w_row[i];
        }
        float dot = glm5_block_sum(acc, smem);
        if (tid == 0) s_proj[r] = dot;
    }
    __syncthreads();

    // 3. pre, post, comb + Sinkhorn-20
    if (tid == 0) {
        float sc_pre = a.scale[0];
        float sc_post = a.scale[1];
        float sc_comb = a.scale[2];
        float* post_dst = a.post_out + (size_t)tok * 4;
        float* comb_dst = a.comb_out + (size_t)tok * 16;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_pre[i] = glm5_sigmoid(s_proj[i] * sc_pre + a.base[i]) + a.hc_eps;
            post_dst[i] = 2.0f * glm5_sigmoid(s_proj[4 + i] * sc_post + a.base[4 + i]);
        }

        float comb[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float v = s_proj[8 + r * 4 + c] * sc_comb + a.base[8 + r * 4 + c];
                comb[r][c] = v;
                if (v > mx) mx = v;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb[r][c] = expf(comb[r][c] - mx);
                sum += comb[r][c];
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb[r][c] = comb[r][c] / sum + a.hc_eps;
            }
        }
        // Sinkhorn-Knopp: col norm first, then (iters - 1) x (row norm, col norm)
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + a.hc_eps;
            float inv = 1.0f / s;
            comb[0][c] *= inv;
            comb[1][c] *= inv;
            comb[2][c] *= inv;
            comb[3][c] *= inv;
        }
        for (int it = 0; it < a.sinkhorn_iters - 1; ++it) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + a.hc_eps;
                float inv = 1.0f / s;
                comb[r][0] *= inv;
                comb[r][1] *= inv;
                comb[r][2] *= inv;
                comb[r][3] *= inv;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + a.hc_eps;
                float inv = 1.0f / s;
                comb[0][c] *= inv;
                comb[1][c] *= inv;
                comb[2][c] *= inv;
                comb[3][c] *= inv;
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb_dst[r * 4 + c] = comb[r][c];
            }
        }
    }
    __syncthreads();

    // 4. Collapse 4 streams -> bf16 + RMSNorm
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    bf16_t* out_ptr = a.normed_out + (size_t)tok * d;
    float css = 0.0f;
    for (int j = tid; j < d; j += bdim) {
        float cval = p0 * bf16_to_f32(s_ptr[0 * d + j])
                   + p1 * bf16_to_f32(s_ptr[1 * d + j])
                   + p2 * bf16_to_f32(s_ptr[2 * d + j])
                   + p3 * bf16_to_f32(s_ptr[3 * d + j]);
        bf16_t cb = f32_to_bf16(cval);
        out_ptr[j] = cb;
        float cf = bf16_to_f32(cb);
        css += cf * cf;
    }
    float total_css = glm5_block_sum(css, smem);
    float cinv = rsqrtf(total_css / (float)d + a.rms_eps);
    for (int j = tid; j < d; j += bdim) {
        float cf = bf16_to_f32(out_ptr[j]);
        float n = bf16_to_f32(f32_to_bf16(cf * cinv));
        out_ptr[j] = f32_to_bf16(n * bf16_to_f32(a.ln_w[j]));
    }
}

extern "C" __global__ void glm5_mhc_combine_bf16(Glm5MhcCombineArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int d = a.dim;

    __shared__ float s_post[4];
    __shared__ float s_comb[16];
    if (tid < 4) s_post[tid] = a.post[(size_t)tok * 4 + tid];
    if (tid < 16) s_comb[tid] = a.comb[(size_t)tok * 16 + tid];
    __syncthreads();

    bf16_t* s_ptr = a.streams + (size_t)tok * 4 * d;
    const bf16_t* y_ptr = a.sub_out + (size_t)tok * d;

    for (int j = tid; j < d; j += bdim) {
        float x0 = bf16_to_f32(s_ptr[0 * d + j]);
        float x1 = bf16_to_f32(s_ptr[1 * d + j]);
        float x2 = bf16_to_f32(s_ptr[2 * d + j]);
        float x3 = bf16_to_f32(s_ptr[3 * d + j]);
        float y = bf16_to_f32(y_ptr[j]);

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            // comb.T @ residual: sum_r comb[r, s] * x[r]
            float v = s_post[s] * y
                    + s_comb[0 * 4 + s] * x0
                    + s_comb[1 * 4 + s] * x1
                    + s_comb[2 * 4 + s] * x2
                    + s_comb[3 * 4 + s] * x3;
            s_ptr[s * d + j] = f32_to_bf16(v);
        }
    }
}

extern "C" __global__ void glm5_mhc_head_mean_rmsnorm(Glm5MhcHeadArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int d = a.dim;

    __shared__ float smem[32];
    const bf16_t* s_ptr = a.streams + (size_t)tok * 4 * d;
    bf16_t* out_ptr = a.out + (size_t)tok * d;

    float ss = 0.0f;
    for (int j = tid; j < d; j += bdim) {
        float m = 0.25f * (bf16_to_f32(s_ptr[0 * d + j])
                         + bf16_to_f32(s_ptr[1 * d + j])
                         + bf16_to_f32(s_ptr[2 * d + j])
                         + bf16_to_f32(s_ptr[3 * d + j]));
        ss += m * m;
    }
    float total_ss = glm5_block_sum(ss, smem);
    float inv = rsqrtf(total_ss / (float)d + a.eps);
    for (int j = tid; j < d; j += bdim) {
        float m = 0.25f * (bf16_to_f32(s_ptr[0 * d + j])
                         + bf16_to_f32(s_ptr[1 * d + j])
                         + bf16_to_f32(s_ptr[2 * d + j])
                         + bf16_to_f32(s_ptr[3 * d + j]));
        out_ptr[j] = f32_to_bf16(m * inv * bf16_to_f32(a.norm_w[j]));
    }
}

// ============================================================================
// 2. KDA linear attention kernels
// ============================================================================

extern "C" __global__ void glm5_kda_conv_silu(Glm5KdaConvArgs a) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int total_ch = 3 * a.qkv_local;
    if (ch >= total_ch) return;

    int part = ch / a.qkv_local;
    int c = ch - part * a.qkv_local;
    bool fused = (a.k_in == nullptr);
    const bf16_t* src = fused ? a.q_in : ((part == 0) ? a.q_in : ((part == 1) ? a.k_in : a.v_in));
    size_t row_stride = fused ? (size_t)total_ch : (size_t)a.qkv_local;
    size_t col_off = fused ? (size_t)ch : (size_t)c;
    float* dst = (part == 0) ? a.q_out : ((part == 1) ? a.k_out : a.v_out);

    const float* w = a.conv_w + (size_t)ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = a.conv_state + (size_t)ch * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        float x = bf16_to_f32(src[(size_t)tok * row_stride + col_off]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1;
        s1 = s2;
        s2 = x;
        dst[(size_t)tok * a.qkv_local + c] = acc * glm5_sigmoid(acc);
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

extern "C" __global__ void glm5_kda_forget_gate(Glm5KdaForgetArgs a) {
    int th = blockIdx.x;
    int total_th = a.num_tokens * a.n_heads;
    if (th >= total_th) return;
    int tok = th / a.n_heads;
    int h = th - tok * a.n_heads;
    int j = threadIdx.x;
    if (j >= a.head_dim) return;

    int idx = h * a.head_dim + j;
    size_t off = (size_t)tok * (a.n_heads * a.head_dim) + idx;
    float decay = expf(a.a_log[h]);
    float raw = bf16_to_f32(a.fb_in[off]) + a.dt_bias[idx];
    a.g_out[off] = a.lower_bound * glm5_sigmoid(decay * raw);

    if (j == 0) {
        a.beta_out[(size_t)tok * a.n_heads + h] = glm5_sigmoid(bf16_to_f32(a.b_in[(size_t)tok * a.n_heads + h]));
    }
}

__device__ void glm5_kda_recur_impl(const Glm5KdaRecurArgs& a) {
    int h = blockIdx.x;
    if (h >= a.n_heads) return;
    int v = threadIdx.x;
    int hd = a.head_dim;
    if (v >= hd) return;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_eg[128];
    __shared__ float smem[32];

    float* S = a.state + (size_t)h * hd * hd;
    float q_scale = rsqrtf((float)hd);

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        size_t off = (size_t)tok * (a.n_heads * hd) + (size_t)h * hd;
        float qv = a.q[off + v];
        float kv = a.k[off + v];
        float vv = a.v[off + v];
        float gv = a.g[off + v];
        float beta = a.beta[(size_t)tok * a.n_heads + h];

        float q_ss = glm5_block_sum(qv * qv, smem);
        float k_ss = glm5_block_sum(kv * kv, smem);
        s_q[v] = (qv * rsqrtf(q_ss + 1e-6f)) * q_scale;
        s_k[v] = kv * rsqrtf(k_ss + 1e-6f);
        s_eg[v] = expf(gv);
        __syncthreads();

        // Pass 1: kv_mem[v] = sum_k (S[k, v] * exp(g[k])) * k[k]
        float kv_mem = 0.0f;
        for (int k = 0; k < hd; ++k) {
            kv_mem += (S[k * hd + v] * s_eg[k]) * s_k[k];
        }
        float delta = (vv - kv_mem) * beta;

        // Pass 2: update S[k, v] and accumulate out[v] = sum_k S_new[k, v] * q[k]
        float out_v = 0.0f;
        for (int k = 0; k < hd; ++k) {
            float s_new = S[k * hd + v] * s_eg[k] + s_k[k] * delta;
            S[k * hd + v] = s_new;
            out_v += s_new * s_q[k];
        }
        a.out[off + v] = out_v;
        __syncthreads();
    }
}

extern "C" __global__ void glm5_kda_step_m1(Glm5KdaRecurArgs a) {
    glm5_kda_recur_impl(a);
}

extern "C" __global__ void glm5_kda_prefill(Glm5KdaRecurArgs a) {
    glm5_kda_recur_impl(a);
}

extern "C" __global__ void glm5_kda_out_norm_gate(Glm5KdaOutNormArgs a) {
    int th = blockIdx.x;
    int total_th = a.num_tokens * a.n_heads;
    if (th >= total_th) return;
    int j = threadIdx.x;
    int hd = a.head_dim;
    if (j >= hd) return;

    __shared__ float smem[32];
    size_t off = (size_t)th * hd;
    float xv = a.x[off + j];
    float total_ss = glm5_block_sum(xv * xv, smem);
    float inv = rsqrtf(total_ss / (float)hd + a.eps);
    float g = glm5_sigmoid(bf16_to_f32(a.gate[off + j]));
    a.out[off + j] = f32_to_bf16((xv * inv * a.norm_w[j]) * g);
}

// ============================================================================
// 3. DSA kpool=4 compression & scoring + NoPE MLA absorbed attention
// ============================================================================

extern "C" __global__ void glm5_dsa_kpool_compress(Glm5KpoolCompressArgs a) {
    int j = threadIdx.x;
    int hd = a.head_dim;
    if (j >= hd) return;

    int p0 = a.pos_ptr ? *a.pos_ptr : a.start_pos;
    float ape0 = a.ape[0 * hd + j];
    float ape1 = a.ape[1 * hd + j];
    float ape2 = a.ape[2 * hd + j];
    float ape3 = a.ape[3 * hd + j];

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        int pos = p0 + tok;
        int rem = pos & 3;
        float kv = bf16_to_f32(a.k_in[(size_t)tok * hd + j]);
        float gv = bf16_to_f32(a.gate_in[(size_t)tok * hd + j]);
        if (rem < 3) {
            a.tail_k[(size_t)rem * hd + j] = kv;
            a.tail_g[(size_t)rem * hd + j] = gv;
        } else {
            float k0 = a.tail_k[0 * hd + j];
            float k1 = a.tail_k[1 * hd + j];
            float k2 = a.tail_k[2 * hd + j];
            float l0 = a.tail_g[0 * hd + j] + ape0;
            float l1 = a.tail_g[1 * hd + j] + ape1;
            float l2 = a.tail_g[2 * hd + j] + ape2;
            float l3 = gv + ape3;
            float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            float e0 = expf(l0 - mx);
            float e1 = expf(l1 - mx);
            float e2 = expf(l2 - mx);
            float e3 = expf(l3 - mx);
            float inv = 1.0f / (e0 + e1 + e2 + e3);
            float out = (e0 * k0 + e1 * k1 + e2 * k2 + e3 * kv) * inv;
            int grp = pos >> 2;
            a.k_pool[(size_t)grp * hd + j] = f32_to_bf16(out);
        }
    }
}

extern "C" __global__ void glm5_dsa_score_topk(Glm5DsaScoreTopkArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    int q_pos = (a.pos_ptr ? *a.pos_ptr : a.start_pos) + tok;
    int n_complete = (q_pos + 1) >> 2;
    int tail_start = n_complete << 2;
    int tail_len = (q_pos + 1) - tail_start;
    int k_groups = a.topk_tokens >> 2;
    int max_sel = a.topk_tokens + 3;
    int* dst = a.topk_out + (size_t)tok * max_sel;

    // Fast path: all complete groups fit within topk budget -> select all [0..=q_pos]
    if (n_complete <= k_groups) {
        int n_sel = a.always_select_tail ? (q_pos + 1) : tail_start;
        for (int i = tid; i < n_sel; i += bdim) {
            dst[i] = i;
        }
        if (tid == 0) a.sel_counts[tok] = n_sel;
        return;
    }

    // Score each complete group g in [0, n_complete)
    float* sc_row = a.scores_scratch + (size_t)tok * a.max_groups;
    const bf16_t* q_tok = a.q_idx + (size_t)tok * a.n_heads * a.head_dim;
    const bf16_t* w_tok = a.weights_in + (size_t)tok * a.n_heads;
    float q_scale = rsqrtf((float)a.head_dim);
    float w_scale = rsqrtf((float)a.n_heads);

    for (int g = tid; g < n_complete; g += bdim) {
        const bf16_t* kp = a.k_pool + (size_t)g * a.head_dim;
        float score = 0.0f;
        for (int h = 0; h < a.n_heads; ++h) {
            const bf16_t* qh = q_tok + (size_t)h * a.head_dim;
            float dot = 0.0f;
            for (int d = 0; d < a.head_dim; ++d) {
                dot += bf16_to_f32(qh[d]) * bf16_to_f32(kp[d]);
            }
            float r = dot * q_scale;
            if (r > 0.0f) {
                score += (bf16_to_f32(w_tok[h]) * w_scale) * r;
            }
        }
        sc_row[g] = score;
    }
    __syncthreads();

    // Select top k_groups via parallel block-max reduction (k_groups <= 512)
    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    for (int pick = 0; pick < k_groups; ++pick) {
        float best_v = -1e30f;
        int best_g = -1;
        for (int g = tid; g < n_complete; g += bdim) {
            float v = sc_row[g];
            if (v > best_v || (v == best_v && (best_g < 0 || g < best_g))) {
                best_v = v;
                best_g = g;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_g;
        __syncthreads();

        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int og = s_idx[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && og >= 0 && (s_idx[tid] < 0 || og < s_idx[tid]))) {
                    s_val[tid] = ov;
                    s_idx[tid] = og;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int wg = s_idx[0];
            sc_row[wg] = -1e38f; // mask out picked group
            int base_tok = wg << 2;
            dst[pick * 4 + 0] = base_tok + 0;
            dst[pick * 4 + 1] = base_tok + 1;
            dst[pick * 4 + 2] = base_tok + 2;
            dst[pick * 4 + 3] = base_tok + 3;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int out_n = k_groups * 4;
        if (a.always_select_tail) {
            for (int i = 0; i < tail_len; ++i) {
                dst[out_n + i] = tail_start + i;
            }
            out_n += tail_len;
        }
        a.sel_counts[tok] = out_n;
    }
}

__device__ void glm5_mla_per_head_gemv_impl(const Glm5MlaAbsorbArgs& a) {
    // Grid: num_tokens * n_heads * out_dim, Block: 32 (1 warp per output element)
    int idx = blockIdx.x;
    int total = a.num_tokens * a.n_heads * a.out_dim;
    if (idx >= total) return;

    int o = idx % a.out_dim;
    int th = idx / a.out_dim;
    int h = th % a.n_heads;
    int tok = th / a.n_heads;
    int lane = threadIdx.x;

    const bf16_t* x = a.inp + ((size_t)tok * a.n_heads + h) * a.in_dim;
    const bf16_t* w = a.w + ((size_t)h * a.out_dim + o) * a.in_dim;

    float acc = 0.0f;
    if ((a.in_dim & 7) == 0) {
        int n8 = a.in_dim >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        const uint4* w8 = reinterpret_cast<const uint4*>(w);
        for (int i = lane; i < n8; i += 32) {
            uint4 xv = __ldg(x8 + i);
            uint4 wv = __ldg(w8 + i);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(x2[k]);
                float2 wf = __bfloat1622float2(w2[k]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int i = lane; i < a.in_dim; i += 32) {
            acc += bf16_to_f32(x[i]) * bf16_to_f32(w[i]);
        }
    }
    acc = glm5_warp_sum(acc);
    if (lane == 0) {
        a.out[((size_t)tok * a.n_heads + h) * a.out_dim + o] = f32_to_bf16(acc);
    }
}

extern "C" __global__ void glm5_mla_absorb_q(Glm5MlaAbsorbArgs a) {
    glm5_mla_per_head_gemv_impl(a);
}

extern "C" __global__ void glm5_mla_project_v(Glm5MlaAbsorbArgs a) {
    glm5_mla_per_head_gemv_impl(a);
}

extern "C" __global__ void glm5_mla_decode_mqa(Glm5MlaAttnArgs a) {
    // Grid: num_tokens * n_heads, Block: 128 (4 warps; for kv_rank <= 512, 4 elems/thread in registers!)
    int th = blockIdx.x;
    int total = a.num_tokens * a.n_heads;
    if (th >= total) return;
    int tok = th / a.n_heads;
    int h = th - tok * a.n_heads;
    int tid = threadIdx.x;
    int kv_rank = a.kv_rank;

    __shared__ float smem[32];

    const bf16_t* q_ptr = a.q_abs + ((size_t)tok * a.n_heads + h) * kv_rank;
    int r4 = tid * 4;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (r4 < kv_rank) {
        uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr + r4));
        const __nv_bfloat162* q2v = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(q2v[0]);
        float2 f1 = __bfloat1622float2(q2v[1]);
        q0 = f0.x; q1 = f0.y; q2 = f1.x; q3 = f1.y;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int q_pos = (a.pos_ptr ? *a.pos_ptr : a.start_pos) + tok;
    int n_keys = (a.topk_idx && a.sel_counts) ? a.sel_counts[tok] : (q_pos + 1);
    const int32_t* idx_row = a.topk_idx ? (a.topk_idx + (size_t)tok * a.max_sel) : nullptr;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int i = 0; i < n_keys; ++i) {
        int k_pos = idx_row ? idx_row[i] : i;
        if (k_pos < 0 || k_pos > q_pos) continue;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (r4 < kv_rank) {
            const bf16_t* kv = a.c_kv + (size_t)k_pos * kv_rank + r4;
            uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(kv));
            const __nv_bfloat162* k2v = reinterpret_cast<const __nv_bfloat162*>(&kv2);
            float2 f0 = __bfloat1622float2(k2v[0]);
            float2 f1 = __bfloat1622float2(k2v[1]);
            k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
        }
        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        float score = glm5_block_sum(dot, smem) * a.scale;

        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        a0 = fmaf(p, k0, a0 * alpha);
        a1 = fmaf(p, k1, a1 * alpha);
        a2 = fmaf(p, k2, a2 * alpha);
        a3 = fmaf(p, k3, a3 * alpha);
    }

    if (r4 < kv_rank) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        bf16_t* out_ptr = a.out_lat + ((size_t)tok * a.n_heads + h) * kv_rank + r4;
        out_ptr[0] = f32_to_bf16(a0 * inv_l);
        out_ptr[1] = f32_to_bf16(a1 * inv_l);
        out_ptr[2] = f32_to_bf16(a2 * inv_l);
        out_ptr[3] = f32_to_bf16(a3 * inv_l);
    }
}

extern "C" __global__ void glm5_mla_decode_mqa_splitk(Glm5MlaSplitkArgs a) {
    // Grid: (n_heads, n_splits, 1), Block: 128 (m == 1 decode)
    int h = blockIdx.x;
    int sp = blockIdx.y;
    if (h >= a.n_heads || sp >= a.n_splits) return;
    int tid = threadIdx.x;
    int kv_rank = a.kv_rank;
    int r4 = tid * 4;

    __shared__ float smem[32];

    const bf16_t* q_ptr = a.q_abs + (size_t)h * kv_rank;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (r4 < kv_rank) {
        uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr + r4));
        const __nv_bfloat162* q2v = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(q2v[0]);
        float2 f1 = __bfloat1622float2(q2v[1]);
        q0 = f0.x; q1 = f0.y; q2 = f1.x; q3 = f1.y;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int q_pos = a.pos_ptr ? *a.pos_ptr : a.start_pos;
    int n_keys = (a.topk_idx && a.sel_counts) ? a.sel_counts[0] : (q_pos + 1);
    int chunk = (n_keys + a.n_splits - 1) / a.n_splits;
    int i0 = sp * chunk;
    int i1 = i0 + chunk;
    if (i1 > n_keys) i1 = n_keys;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int i = i0; i < i1; ++i) {
        int k_pos = a.topk_idx ? a.topk_idx[i] : i;
        if (k_pos < 0 || k_pos > q_pos) continue;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (r4 < kv_rank) {
            const bf16_t* kv = a.c_kv + (size_t)k_pos * kv_rank + r4;
            uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(kv));
            const __nv_bfloat162* k2v = reinterpret_cast<const __nv_bfloat162*>(&kv2);
            float2 f0 = __bfloat1622float2(k2v[0]);
            float2 f1 = __bfloat1622float2(k2v[1]);
            k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
        }
        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        float score = glm5_block_sum(dot, smem) * a.scale;

        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        a0 = fmaf(p, k0, a0 * alpha);
        a1 = fmaf(p, k1, a1 * alpha);
        a2 = fmaf(p, k2, a2 * alpha);
        a3 = fmaf(p, k3, a3 * alpha);
    }

    size_t p_off = ((size_t)h * a.n_splits + sp) * kv_rank;
    if (r4 < kv_rank) {
        a.part_out[p_off + r4 + 0] = a0;
        a.part_out[p_off + r4 + 1] = a1;
        a.part_out[p_off + r4 + 2] = a2;
        a.part_out[p_off + r4 + 3] = a3;
    }
    if (tid == 0) {
        size_t ml_off = ((size_t)h * a.n_splits + sp) * 2;
        a.part_ml[ml_off + 0] = m_run;
        a.part_ml[ml_off + 1] = l_run;
    }
}

extern "C" __global__ void glm5_mla_reduce_splitk(Glm5MlaSplitkArgs a) {
    // Grid: (n_heads, 1, 1), Block: 128
    int h = blockIdx.x;
    if (h >= a.n_heads) return;
    int tid = threadIdx.x;
    int kv_rank = a.kv_rank;
    int r4 = tid * 4;
    if (r4 >= kv_rank) return;

    float m_max = -1e30f;
    for (int sp = 0; sp < a.n_splits; ++sp) {
        float mp = a.part_ml[((size_t)h * a.n_splits + sp) * 2 + 0];
        if (mp > m_max) m_max = mp;
    }
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < a.n_splits; ++sp) {
        size_t ml_off = ((size_t)h * a.n_splits + sp) * 2;
        float mp = a.part_ml[ml_off + 0];
        float lp = a.part_ml[ml_off + 1];
        if (lp <= 0.0f) continue;
        float scale = expf(mp - m_max);
        l_sum += lp * scale;
        size_t p_off = ((size_t)h * a.n_splits + sp) * kv_rank + r4;
        o0 = fmaf(scale, a.part_out[p_off + 0], o0);
        o1 = fmaf(scale, a.part_out[p_off + 1], o1);
        o2 = fmaf(scale, a.part_out[p_off + 2], o2);
        o3 = fmaf(scale, a.part_out[p_off + 3], o3);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    bf16_t* out_ptr = a.out_lat + (size_t)h * kv_rank + r4;
    out_ptr[0] = f32_to_bf16(o0 * inv_l);
    out_ptr[1] = f32_to_bf16(o1 * inv_l);
    out_ptr[2] = f32_to_bf16(o2 * inv_l);
    out_ptr[3] = f32_to_bf16(o3 * inv_l);
}

extern "C" __global__ void glm5_dsa_score_groups(Glm5DsaScoreTopkArgs a) {
    // Grid: (ceil(max_groups / 8), num_tokens, 1), Block: 256 (8 warps = 8 groups)
    int tok = blockIdx.y;
    if (tok >= a.num_tokens) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * 8 + warp;

    int q_pos = (a.pos_ptr ? *a.pos_ptr : a.start_pos) + tok;
    int n_valid = q_pos + 1;
    int n_complete = n_valid >> 2;
    int topk_groups = a.topk_tokens >> 2;
    if (n_complete <= topk_groups || g >= n_complete) return;

    int hd = a.head_dim; // 128 -> 4 elems per lane
    int d4 = lane * 4;
    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    if (d4 < hd) {
        uint2 kv = __ldg(reinterpret_cast<const uint2*>(a.k_pool + (size_t)g * hd + d4));
        const __nv_bfloat162* k2v = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float2 f0 = __bfloat1622float2(k2v[0]);
        float2 f1 = __bfloat1622float2(k2v[1]);
        k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
    }

    float scale = rsqrtf((float)hd);
    const bf16_t* q_row = a.q_idx + (size_t)tok * a.n_heads * hd;
    const bf16_t* w_tok = a.weights_in + (size_t)tok * a.n_heads;
    float s = 0.0f;
    #pragma unroll 1
    for (int h = 0; h < a.n_heads; ++h) {
        float dot = 0.0f;
        if (d4 < hd) {
            uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_row + d4));
            const __nv_bfloat162* q2v = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float2 f0 = __bfloat1622float2(q2v[0]);
            float2 f1 = __bfloat1622float2(q2v[1]);
            dot = f0.x * k0 + f0.y * k1 + f1.x * k2 + f1.y * k3;
        }
        dot = glm5_warp_sum(dot) * scale;
        if (lane == 0 && dot > 0.0f) {
            s += bf16_to_f32(w_tok[h]) * dot;
        }
        q_row += hd;
    }
    if (lane == 0) {
        a.scores_scratch[(size_t)tok * a.max_groups + g] = s;
    }
}

extern "C" __global__ void glm5_dsa_select_topk(Glm5DsaScoreTopkArgs a) {
    // Grid: (num_tokens, 1, 1), Block: 256
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    int q_pos = (a.pos_ptr ? *a.pos_ptr : a.start_pos) + tok;
    int n_valid = q_pos + 1;
    int n_complete = n_valid >> 2;
    int tail_start = n_complete << 2;
    int tail_len = n_valid - tail_start;
    int topk_groups = a.topk_tokens >> 2;
    int k_groups = (n_complete < topk_groups) ? n_complete : topk_groups;

    int32_t* dst = a.topk_out + (size_t)tok * (a.topk_tokens + 3);

    if (n_complete <= topk_groups) {
        for (int g = tid; g < n_complete; g += bdim) {
            int base_tok = g << 2;
            dst[g * 4 + 0] = base_tok + 0;
            dst[g * 4 + 1] = base_tok + 1;
            dst[g * 4 + 2] = base_tok + 2;
            dst[g * 4 + 3] = base_tok + 3;
        }
        if (tid == 0) {
            int out_n = n_complete * 4;
            if (a.always_select_tail) {
                for (int i = 0; i < tail_len; ++i) dst[out_n + i] = tail_start + i;
                out_n += tail_len;
            }
            a.sel_counts[tok] = out_n;
        }
        return;
    }

    const float* sc_row = a.scores_scratch + (size_t)tok * a.max_groups;
    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ int s_cnt;

    float lo_t = 1e30f;
    float hi_t = -1e30f;
    for (int g = tid; g < n_complete; g += bdim) {
        float v = sc_row[g];
        if (v < lo_t) lo_t = v;
        if (v > hi_t) hi_t = v;
    }
    s_min[tid] = lo_t;
    s_max[tid] = hi_t;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        }
        __syncthreads();
    }

    float lo = s_min[0];
    float hi = s_max[0];
    for (int it = 0; it < 20; ++it) {
        float mid = 0.5f * (lo + hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int c = 0;
        for (int g = tid; g < n_complete; g += bdim) {
            if (sc_row[g] > mid) c += 1;
        }
        if (c > 0) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (s_cnt >= k_groups) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // Collect strictly > hi first, then ties >= lo up to k_groups
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int g = tid; g < n_complete; g += bdim) {
        if (sc_row[g] > hi) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < k_groups) {
                int base_tok = g << 2;
                dst[pos * 4 + 0] = base_tok + 0;
                dst[pos * 4 + 1] = base_tok + 1;
                dst[pos * 4 + 2] = base_tok + 2;
                dst[pos * 4 + 3] = base_tok + 3;
            }
        }
    }
    __syncthreads();
    if (s_cnt < k_groups) {
        for (int g = tid; g < n_complete; g += bdim) {
            float v = sc_row[g];
            if (v <= hi && v >= lo) {
                int pos = atomicAdd(&s_cnt, 1);
                if (pos < k_groups) {
                    int base_tok = g << 2;
                    dst[pos * 4 + 0] = base_tok + 0;
                    dst[pos * 4 + 1] = base_tok + 1;
                    dst[pos * 4 + 2] = base_tok + 2;
                    dst[pos * 4 + 3] = base_tok + 3;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int picked = (s_cnt < k_groups) ? s_cnt : k_groups;
        int out_n = picked * 4;
        if (a.always_select_tail) {
            for (int i = 0; i < tail_len; ++i) dst[out_n + i] = tail_start + i;
            out_n += tail_len;
        }
        a.sel_counts[tok] = out_n;
    }
}

// ============================================================================
// 4. Clamped SwiGLU & FP32 Sigmoid MoE Router
// ============================================================================

extern "C" __global__ void glm5_clamped_swiglu(Glm5ClampedSwigluArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n_elems) return;
    float g = bf16_to_f32(a.gate[i]);
    float u = bf16_to_f32(a.up[i]);
    if (g > a.limit) g = a.limit;
    if (u > a.limit) u = a.limit;
    if (u < -a.limit) u = -a.limit;
    float y = (g * glm5_sigmoid(g)) * u;
    a.out[i] = f32_to_bf16(y);
}

extern "C" __global__ void glm5_moe_router_topk(Glm5MoeRouterArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_exp = a.n_experts;

    __shared__ float s_raw[512];
    __shared__ float s_choice[512];
    __shared__ float s_bval[256];
    __shared__ int s_bidx[256];
    __shared__ int s_top_idx[16];
    __shared__ float s_top_raw[16];

    const float* lrow = a.logits + (size_t)tok * n_exp;
    for (int e = tid; e < n_exp; e += bdim) {
        float sig = glm5_sigmoid(lrow[e]);
        s_raw[e] = sig;
        s_choice[e] = sig + a.bias[e];
    }
    __syncthreads();

    for (int k = 0; k < a.top_k; ++k) {
        float bv = -1e30f;
        int be = -1;
        for (int e = tid; e < n_exp; e += bdim) {
            float v = s_choice[e];
            if (v > bv || (v == bv && (be < 0 || e < be))) {
                bv = v;
                be = e;
            }
        }
        s_bval[tid] = bv;
        s_bidx[tid] = be;
        __syncthreads();

        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = s_bval[tid + s];
                int oe = s_bidx[tid + s];
                if (ov > s_bval[tid] || (ov == s_bval[tid] && oe >= 0 && (s_bidx[tid] < 0 || oe < s_bidx[tid]))) {
                    s_bval[tid] = ov;
                    s_bidx[tid] = oe;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int we = s_bidx[0];
            s_choice[we] = -1e38f;
            s_top_idx[k] = we;
            s_top_raw[k] = s_raw[we];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 1.0f;
        if (a.norm_topk_prob) {
            float sum = 0.0f;
            for (int k = 0; k < a.top_k; ++k) sum += s_top_raw[k];
            denom = sum + 1e-20f;
        }
        int* idx_dst = a.topk_idx + (size_t)tok * a.top_k;
        float* w_dst = a.topk_w + (size_t)tok * a.top_k;
        for (int k = 0; k < a.top_k; ++k) {
            idx_dst[k] = s_top_idx[k];
            w_dst[k] = (s_top_raw[k] / denom) * a.scaling_factor;
        }
    }
}

// ============================================================================
// 5. Embed broadcast, Norms, KV write, Router GEMV, Routed MoE (NVFP4/BF16), Argmax
// ============================================================================

extern "C" __global__ void glm5_embed_broadcast(Glm5EmbedArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int id = a.tokens[tok];
    if (id < 0 || id >= a.vocab_size) id = 0;
    const bf16_t* src = a.embed_w + (size_t)id * a.dim;
    bf16_t* dst = a.streams_out + (size_t)tok * 4 * a.dim;
    for (int j = tid; j < a.dim; j += bdim) {
        bf16_t v = src[j];
        dst[0 * a.dim + j] = v;
        dst[1 * a.dim + j] = v;
        dst[2 * a.dim + j] = v;
        dst[3 * a.dim + j] = v;
    }
}

extern "C" __global__ void glm5_rmsnorm_bf16(Glm5NormArgs a) {
    int r = blockIdx.x;
    if (r >= a.rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    __shared__ float smem[32];
    const bf16_t* x = a.inp + (size_t)r * a.dim;
    bf16_t* y = a.out + (size_t)r * a.dim;
    float ss = 0.0f;
    for (int j = tid; j < a.dim; j += bdim) {
        float v = bf16_to_f32(x[j]);
        ss += v * v;
    }
    float inv = rsqrtf(glm5_block_sum(ss, smem) / (float)a.dim + a.eps);
    for (int j = tid; j < a.dim; j += bdim) {
        float n = bf16_to_f32(f32_to_bf16(bf16_to_f32(x[j]) * inv));
        y[j] = f32_to_bf16(n * bf16_to_f32(a.weight[j]));
    }
}

extern "C" __global__ void glm5_layernorm_bf16(Glm5NormArgs a) {
    int r = blockIdx.x;
    if (r >= a.rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    __shared__ float smem[32];
    const bf16_t* x = a.inp + (size_t)r * a.dim;
    bf16_t* y = a.out + (size_t)r * a.dim;
    float sum = 0.0f;
    for (int j = tid; j < a.dim; j += bdim) {
        sum += bf16_to_f32(x[j]);
    }
    float mean = glm5_block_sum(sum, smem) / (float)a.dim;
    float var = 0.0f;
    for (int j = tid; j < a.dim; j += bdim) {
        float d = bf16_to_f32(x[j]) - mean;
        var += d * d;
    }
    float inv = rsqrtf(glm5_block_sum(var, smem) / (float)a.dim + a.eps);
    for (int j = tid; j < a.dim; j += bdim) {
        float n = (bf16_to_f32(x[j]) - mean) * inv;
        float w = bf16_to_f32(a.weight[j]);
        float b = a.bias ? bf16_to_f32(a.bias[j]) : 0.0f;
        y[j] = f32_to_bf16(n * w + b);
    }
}

extern "C" __global__ void glm5_kv_write_bf16(Glm5KvWriteArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int p0 = a.pos_ptr ? *a.pos_ptr : a.start_pos;
    int pos = p0 + tok;
    const bf16_t* src = a.src + (size_t)tok * a.kv_rank;
    bf16_t* dst = a.cache + (size_t)pos * a.kv_rank;
    for (int j = threadIdx.x; j < a.kv_rank; j += blockDim.x) {
        dst[j] = src[j];
    }
}

extern "C" __global__ void glm5_router_logits_f32(Glm5RouterLogitsArgs a) {
    // Grid: num_tokens * n_experts, Block: 32 (1 warp per (tok, expert))
    int idx = blockIdx.x;
    if (idx >= a.num_tokens * a.n_experts) return;
    int e = idx % a.n_experts;
    int tok = idx / a.n_experts;
    int lane = threadIdx.x;
    const bf16_t* x = a.x + (size_t)tok * a.dim;
    const float* w = a.router_w + (size_t)e * a.dim;
    float acc = 0.0f;
    for (int j = lane; j < a.dim; j += 32) {
        acc += bf16_to_f32(x[j]) * w[j];
    }
    acc = glm5_warp_sum(acc);
    if (lane == 0) a.logits_out[(size_t)tok * a.n_experts + e] = acc;
}

__device__ __forceinline__ float glm5_e2m1_lut(uint32_t nib) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 15u];
}

__device__ __forceinline__ float glm5_fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 15u;
    uint32_t mant = bits & 7u;
    uint32_t f32_bits;
    if (exp == 0) {
        if (mant == 0) return 0.0f;
        float val = (float)mant * (1.0f / 512.0f);
        return sign ? -val : val;
    } else if (exp == 15 && mant == 7) {
        return 0.0f;
    } else {
        f32_bits = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
        return __uint_as_float(f32_bits);
    }
}

__device__ __forceinline__ float glm5_dot_nvfp4_group16(
    const bf16_t* xg,
    uint2 p,
    float sc
) {
    const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xg));
    const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xg + 8));
    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    float gdot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b = (p.x >> (i * 8)) & 0xFFu;
        float2 xf = __bfloat1622float2(x2_0[i]);
        gdot = fmaf(xf.x, glm5_e2m1_lut(b & 0x0Fu), gdot);
        gdot = fmaf(xf.y, glm5_e2m1_lut(b >> 4), gdot);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b = (p.y >> (i * 8)) & 0xFFu;
        float2 xf = __bfloat1622float2(x2_1[i]);
        gdot = fmaf(xf.x, glm5_e2m1_lut(b & 0x0Fu), gdot);
        gdot = fmaf(xf.y, glm5_e2m1_lut(b >> 4), gdot);
    }
    return gdot * sc;
}

__device__ __forceinline__ float glm5_dot_nvfp4_row(
    const bf16_t* x,
    const uint8_t* w_row,
    const uint8_t* s_row,
    float scale_2,
    int cols,
    int lane
) {
    // ModelOpt NVFP4: 16 elems per group, 8 bytes per group (elem 2i in lo nibble, 2i+1 in hi nibble)
    int n_groups = cols >> 4;
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        float sc = glm5_fp8_e4m3_to_f32(__ldg(s_row + g));
        uint2 p = __ldg(reinterpret_cast<const uint2*>(w_row + (g << 3)));
        acc += glm5_dot_nvfp4_group16(x + (g << 4), p, sc);
    }
    return glm5_warp_sum(acc) * scale_2;
}

__device__ __forceinline__ float glm5_dot_bf16_row(
    const bf16_t* x,
    const bf16_t* w_row,
    int cols,
    int lane
) {
    float acc = 0.0f;
    for (int j = lane; j < cols; j += 32) {
        acc += bf16_to_f32(x[j]) * bf16_to_f32(w_row[j]);
    }
    return glm5_warp_sum(acc);
}

extern "C" __global__ void glm5_moe_gate_up_swiglu(Glm5MoeGateUpArgs a) {
    // Grid: (num_tokens * top_k * inter_local + 3) / 4, Block: 128 (4 warps per block, 1 warp per output elem)
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total = a.num_tokens * a.top_k * a.inter_local;
    if (warp_global >= total) return;

    int row = warp_global % a.inter_local;
    int pair = warp_global / a.inter_local;
    int tok = pair / a.top_k;
    int lane = threadIdx.x & 31;

    int e = a.topk_idx[pair];
    const bf16_t* x = a.x + (size_t)tok * a.dim;
    float g_val, u_val;
    if (a.is_nvfp4) {
        size_t w_e_stride = (size_t)a.inter_local * (a.dim >> 1);
        size_t s_e_stride = (size_t)a.inter_local * (a.dim >> 4);
        const uint8_t* gw = a.gate_codes + (size_t)e * w_e_stride + (size_t)row * (a.dim >> 1);
        const uint8_t* gs = a.gate_params + (size_t)e * s_e_stride + (size_t)row * (a.dim >> 4);
        const uint8_t* uw = a.up_codes + (size_t)e * w_e_stride + (size_t)row * (a.dim >> 1);
        const uint8_t* us = a.up_params + (size_t)e * s_e_stride + (size_t)row * (a.dim >> 4);
        g_val = glm5_dot_nvfp4_row(x, gw, gs, a.gate_scales[e], a.dim, lane);
        u_val = glm5_dot_nvfp4_row(x, uw, us, a.up_scales[e], a.dim, lane);
    } else {
        size_t e_stride = (size_t)a.inter_local * a.dim;
        const bf16_t* gw = reinterpret_cast<const bf16_t*>(a.gate_codes) + (size_t)e * e_stride + (size_t)row * a.dim;
        const bf16_t* uw = reinterpret_cast<const bf16_t*>(a.up_codes) + (size_t)e * e_stride + (size_t)row * a.dim;
        g_val = glm5_dot_bf16_row(x, gw, a.dim, lane);
        u_val = glm5_dot_bf16_row(x, uw, a.dim, lane);
    }
    if (lane == 0) {
        if (g_val > a.limit) g_val = a.limit;
        if (u_val > a.limit) u_val = a.limit;
        if (u_val < -a.limit) u_val = -a.limit;
        float y = (g_val * glm5_sigmoid(g_val)) * u_val;
        a.mid_out[(size_t)pair * a.inter_local + row] = f32_to_bf16(y);
    }
}

extern "C" __global__ void glm5_moe_down_add(Glm5MoeDownArgs a) {
    // Grid: (num_tokens * dim + 3) / 4, Block: 128 (4 warps per block, 1 warp per (tok, r))
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total = a.num_tokens * a.dim;
    if (warp_global >= total) return;

    int r = warp_global % a.dim;
    int tok = warp_global / a.dim;
    int lane = threadIdx.x & 31;

    float sum = 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
        int pair = tok * a.top_k + k;
        int e = a.topk_idx[pair];
        float w_route = a.topk_w[pair];
        const bf16_t* mid = a.mid + (size_t)pair * a.inter_local;
        float d_val;
        if (a.is_nvfp4) {
            size_t w_e_stride = (size_t)a.dim * (a.inter_local >> 1);
            size_t s_e_stride = (size_t)a.dim * (a.inter_local >> 4);
            const uint8_t* dw = a.down_codes + (size_t)e * w_e_stride + (size_t)r * (a.inter_local >> 1);
            const uint8_t* ds = a.down_params + (size_t)e * s_e_stride + (size_t)r * (a.inter_local >> 4);
            d_val = glm5_dot_nvfp4_row(mid, dw, ds, a.down_scales[e], a.inter_local, lane);
        } else {
            size_t e_stride = (size_t)a.dim * a.inter_local;
            const bf16_t* dw = reinterpret_cast<const bf16_t*>(a.down_codes) + (size_t)e * e_stride + (size_t)r * a.inter_local;
            d_val = glm5_dot_bf16_row(mid, dw, a.inter_local, lane);
        }
        sum += w_route * d_val;
    }
    if (lane == 0) {
        float sh = a.shared_out ? bf16_to_f32(a.shared_out[(size_t)tok * a.dim + r]) : 0.0f;
        a.out[(size_t)tok * a.dim + r] = f32_to_bf16(sum + sh);
    }
}

extern "C" __global__ void glm5_argmax_f32(Glm5ArgmaxArgs a) {
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    float bv = -1e38f;
    int bi = 0;
    for (int i = tid; i < a.vocab_local; i += bdim) {
        float v = a.logits[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *a.out_val = s_val[0];
        *a.out_idx = s_idx[0] + a.vocab_start;
    }
}

// ============================================================================
// 5. Fast mHC split (unweighted RMSNorm -> QscLinear BF16 -> Sinkhorn + norm)
// ============================================================================

extern "C" __global__ void glm5_mhc_norm_bf16(Glm5MhcNormArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int flat_d = a.flat_dim;
    const bf16_t* src = a.streams + (size_t)tok * flat_d;
    bf16_t* dst = a.flat_out + (size_t)tok * flat_d;
    __shared__ float smem[32];
    float ss = 0.0f;
    for (int i = tid; i < flat_d; i += bdim) {
        float v = bf16_to_f32(src[i]);
        ss += v * v;
    }
    float inv = rsqrtf(glm5_block_sum(ss, smem) / (float)flat_d + a.rms_eps);
    for (int i = tid; i < flat_d; i += bdim) {
        dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * inv);
    }
}

extern "C" __global__ void glm5_mhc_finish_f32(Glm5MhcFinishArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int d = a.dim;
    const bf16_t* s_ptr = a.streams + (size_t)tok * (4 * d);
    const float* p_row = a.proj_in + (size_t)tok * 24;

    __shared__ float smem[32];
    __shared__ float s_pre[4];

    if (tid == 0) {
        float sc_pre = a.scale[0];
        float sc_post = a.scale[1];
        float sc_comb = a.scale[2];
        float* post_dst = a.post_out + (size_t)tok * 4;
        float* comb_dst = a.comb_out + (size_t)tok * 16;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_pre[i] = glm5_sigmoid(p_row[i] * sc_pre + a.base[i]) + a.hc_eps;
            post_dst[i] = 2.0f * glm5_sigmoid(p_row[4 + i] * sc_post + a.base[4 + i]);
        }

        float comb[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float v = p_row[8 + r * 4 + c] * sc_comb + a.base[8 + r * 4 + c];
                comb[r][c] = v;
                if (v > mx) mx = v;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb[r][c] = expf(comb[r][c] - mx);
                sum += comb[r][c];
            }
            float inv_s = 1.0f / sum;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb[r][c] = comb[r][c] * inv_s + a.hc_eps;
            }
        }
        // Sinkhorn-Knopp: column norm first, then (iters - 1) x (row norm, col norm)
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float cs = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + a.hc_eps;
            float inv_c = 1.0f / cs;
            #pragma unroll
            for (int r = 0; r < 4; ++r) comb[r][c] *= inv_c;
        }
        for (int it = 0; it < a.sinkhorn_iters - 1; ++it) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float rs = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + a.hc_eps;
                float inv_r = 1.0f / rs;
                #pragma unroll
                for (int c = 0; c < 4; ++c) comb[r][c] *= inv_r;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float cs = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + a.hc_eps;
                float inv_c = 1.0f / cs;
                #pragma unroll
                for (int r = 0; r < 4; ++r) comb[r][c] *= inv_c;
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb_dst[r * 4 + c] = comb[r][c];
            }
        }
    }
    __syncthreads();

    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    bf16_t* out_ptr = a.normed_out + (size_t)tok * d;
    float css = 0.0f;
    for (int j = tid; j < d; j += bdim) {
        float cval = p0 * bf16_to_f32(s_ptr[0 * d + j])
                   + p1 * bf16_to_f32(s_ptr[1 * d + j])
                   + p2 * bf16_to_f32(s_ptr[2 * d + j])
                   + p3 * bf16_to_f32(s_ptr[3 * d + j]);
        bf16_t cb = f32_to_bf16(cval);
        out_ptr[j] = cb;
        float cf = bf16_to_f32(cb);
        css += cf * cf;
    }
    float cinv = rsqrtf(glm5_block_sum(css, smem) / (float)d + a.rms_eps);
    for (int j = tid; j < d; j += bdim) {
        float cf = bf16_to_f32(out_ptr[j]);
        float n = bf16_to_f32(f32_to_bf16(cf * cinv));
        out_ptr[j] = f32_to_bf16(n * bf16_to_f32(a.ln_w[j]));
    }
}

// ============================================================================
// 6. Grouped-by-Expert Tiled NVFP4 MoE (T_TILE = 8 tokens per expert tile)
// ============================================================================

static constexpr int GLM5_MOE_T_TILE = 8;

extern "C" __global__ void glm5_moe_build_tiles(Glm5MoeTileArgs a) {
    // Grid: 1, Block: 256
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    int tid = threadIdx.x;
    int n_exp = a.n_experts;

    for (int e = tid; e < n_exp; e += blockDim.x) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    for (int p = tid; p < a.total_pairs; p += blockDim.x) {
        int e = a.topk_idx[p];
        if (e >= 0 && e < n_exp) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int running = 0;
        int nt = 0;
        for (int e = 0; e < n_exp; ++e) {
            int c = s_cnt[e];
            s_off[e] = running;
            int pos = running;
            while (c > 0) {
                int take = (c > GLM5_MOE_T_TILE) ? GLM5_MOE_T_TILE : c;
                a.tile_exp[nt] = e;
                a.tile_start[nt] = pos;
                a.tile_cnt[nt] = take;
                nt += 1;
                pos += take;
                c -= take;
            }
            running += s_cnt[e];
        }
        *a.num_tiles_out = nt;
    }
    __syncthreads();

    for (int p = tid; p < a.total_pairs; p += blockDim.x) {
        int e = a.topk_idx[p];
        if (e >= 0 && e < n_exp) {
            int dst = atomicAdd(&s_off[e], 1);
            a.sorted_pairs[dst] = p;
        }
    }
}

extern "C" __global__ void glm5_moe_gate_up_grouped(Glm5MoeGroupedGuArgs a) {
    // Grid: (inter_local / 4, max_tiles, 1), Block: 128 (4 warps = 4 output rows)
    int tile = blockIdx.y;
    if (tile >= *a.num_tiles) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= a.inter_local) return;

    __shared__ int s_pair[GLM5_MOE_T_TILE];
    __shared__ int s_tok[GLM5_MOE_T_TILE];
    int e = a.tile_exp[tile];
    int start = a.tile_start[tile];
    int cnt = a.tile_cnt[tile];
    if (threadIdx.x < cnt) {
        int p = a.sorted_pairs[start + threadIdx.x];
        s_pair[threadIdx.x] = p;
        s_tok[threadIdx.x] = p / a.top_k;
    }
    __syncthreads();

    size_t w_e_stride = (size_t)a.inter_local * (a.dim >> 1);
    size_t s_e_stride = (size_t)a.inter_local * (a.dim >> 4);
    const uint8_t* gw = a.gate_codes + (size_t)e * w_e_stride + (size_t)row * (a.dim >> 1);
    const uint8_t* gs = a.gate_params + (size_t)e * s_e_stride + (size_t)row * (a.dim >> 4);
    const uint8_t* uw = a.up_codes + (size_t)e * w_e_stride + (size_t)row * (a.dim >> 1);
    const uint8_t* us = a.up_params + (size_t)e * s_e_stride + (size_t)row * (a.dim >> 4);

    float acc_g[GLM5_MOE_T_TILE];
    float acc_u[GLM5_MOE_T_TILE];
    #pragma unroll
    for (int t = 0; t < GLM5_MOE_T_TILE; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    int n_groups = a.dim >> 4;
    for (int g = lane; g < n_groups; g += 32) {
        float gsc = glm5_fp8_e4m3_to_f32(__ldg(gs + g));
        uint2 gp = __ldg(reinterpret_cast<const uint2*>(gw + (g << 3)));
        float usc = glm5_fp8_e4m3_to_f32(__ldg(us + g));
        uint2 up = __ldg(reinterpret_cast<const uint2*>(uw + (g << 3)));
        int col_off = g << 4;
        for (int t = 0; t < cnt; ++t) {
            const bf16_t* xg = a.x + (size_t)s_tok[t] * a.dim + col_off;
            const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xg));
            const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xg + 8));
            const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float gd = 0.0f, ud = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t bg = (gp.x >> (i * 8)) & 0xFFu;
                uint32_t bu = (up.x >> (i * 8)) & 0xFFu;
                float2 xf = __bfloat1622float2(x2_0[i]);
                gd = fmaf(xf.x, glm5_e2m1_lut(bg & 0x0Fu), gd);
                gd = fmaf(xf.y, glm5_e2m1_lut(bg >> 4), gd);
                ud = fmaf(xf.x, glm5_e2m1_lut(bu & 0x0Fu), ud);
                ud = fmaf(xf.y, glm5_e2m1_lut(bu >> 4), ud);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t bg = (gp.y >> (i * 8)) & 0xFFu;
                uint32_t bu = (up.y >> (i * 8)) & 0xFFu;
                float2 xf = __bfloat1622float2(x2_1[i]);
                gd = fmaf(xf.x, glm5_e2m1_lut(bg & 0x0Fu), gd);
                gd = fmaf(xf.y, glm5_e2m1_lut(bg >> 4), gd);
                ud = fmaf(xf.x, glm5_e2m1_lut(bu & 0x0Fu), ud);
                ud = fmaf(xf.y, glm5_e2m1_lut(bu >> 4), ud);
            }
            acc_g[t] += gd * gsc;
            acc_u[t] += ud * usc;
        }
    }

    float g_sc2 = a.gate_scales[e];
    float u_sc2 = a.up_scales[e];
    for (int t = 0; t < cnt; ++t) {
        float gv = glm5_warp_sum(acc_g[t]) * g_sc2;
        float uv = glm5_warp_sum(acc_u[t]) * u_sc2;
        if (lane == 0) {
            if (gv > a.limit) gv = a.limit;
            if (uv > a.limit) uv = a.limit;
            if (uv < -a.limit) uv = -a.limit;
            float y = (gv * glm5_sigmoid(gv)) * uv;
            a.mid_out[(size_t)s_pair[t] * a.inter_local + row] = f32_to_bf16(y);
        }
    }
}

extern "C" __global__ void glm5_moe_down_grouped(Glm5MoeGroupedDnArgs a) {
    // Grid: (dim / 4, max_tiles, 1), Block: 128 (4 warps = 4 output rows)
    int tile = blockIdx.y;
    if (tile >= *a.num_tiles) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= a.dim) return;

    __shared__ int s_pair[GLM5_MOE_T_TILE];
    __shared__ int s_tok[GLM5_MOE_T_TILE];
    __shared__ float s_w[GLM5_MOE_T_TILE];
    int e = a.tile_exp[tile];
    int start = a.tile_start[tile];
    int cnt = a.tile_cnt[tile];
    if (threadIdx.x < cnt) {
        int p = a.sorted_pairs[start + threadIdx.x];
        s_pair[threadIdx.x] = p;
        s_tok[threadIdx.x] = p / a.top_k;
        s_w[threadIdx.x] = a.topk_w[p];
    }
    __syncthreads();

    size_t w_e_stride = (size_t)a.dim * (a.inter_local >> 1);
    size_t s_e_stride = (size_t)a.dim * (a.inter_local >> 4);
    const uint8_t* dw = a.down_codes + (size_t)e * w_e_stride + (size_t)r * (a.inter_local >> 1);
    const uint8_t* ds = a.down_params + (size_t)e * s_e_stride + (size_t)r * (a.inter_local >> 4);

    float acc[GLM5_MOE_T_TILE];
    #pragma unroll
    for (int t = 0; t < GLM5_MOE_T_TILE; ++t) acc[t] = 0.0f;

    int n_groups = a.inter_local >> 4;
    for (int g = lane; g < n_groups; g += 32) {
        float dsc = glm5_fp8_e4m3_to_f32(__ldg(ds + g));
        uint2 dp = __ldg(reinterpret_cast<const uint2*>(dw + (g << 3)));
        int col_off = g << 4;
        for (int t = 0; t < cnt; ++t) {
            const bf16_t* mg = a.mid + (size_t)s_pair[t] * a.inter_local + col_off;
            acc[t] += glm5_dot_nvfp4_group16(mg, dp, dsc);
        }
    }

    float d_sc2 = a.down_scales[e];
    for (int t = 0; t < cnt; ++t) {
        float dv = glm5_warp_sum(acc[t]) * d_sc2 * s_w[t];
        if (lane == 0) {
            atomicAdd(&a.acc_f32[(size_t)s_tok[t] * a.dim + r], dv);
        }
    }
}

extern "C" __global__ void glm5_bf16_to_f32(Glm5CastArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n_elems) return;
    const bf16_t* src = reinterpret_cast<const bf16_t*>(a.src);
    float* dst = reinterpret_cast<float*>(a.dst);
    dst[i] = bf16_to_f32(src[i]);
}

extern "C" __global__ void glm5_f32_to_bf16(Glm5CastArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n_elems) return;
    const float* src = reinterpret_cast<const float*>(a.src);
    bf16_t* dst = reinterpret_cast<bf16_t*>(a.dst);
    dst[i] = f32_to_bf16(src[i]);
}

// ============================================================================
// 7. DFlash-2 tap contraction, verify snapshots, and batched argmax
// ============================================================================

extern "C" __global__ void glm5_mhc_mean_tap(Glm5MhcTapArgs a) {
    // Grid: num_tokens, Block: 256
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int d = a.dim;
    const bf16_t* s = a.streams + (size_t)tok * 4 * d;
    bf16_t* dst = a.taps_out + ((size_t)tok * a.n_taps + a.tap_idx) * d;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float m = 0.25f * (bf16_to_f32(s[0 * d + j])
                         + bf16_to_f32(s[1 * d + j])
                         + bf16_to_f32(s[2 * d + j])
                         + bf16_to_f32(s[3 * d + j]));
        dst[j] = f32_to_bf16(m);
    }
}

extern "C" __global__ void glm5_kda_conv_silu_snap(Glm5KdaConvSnapArgs a) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int total_ch = 3 * a.qkv_local;
    if (ch >= total_ch) return;

    int part = ch / a.qkv_local;
    int c = ch - part * a.qkv_local;
    bool fused = (a.k_in == nullptr);
    const bf16_t* src = fused ? a.q_in : ((part == 0) ? a.q_in : ((part == 1) ? a.k_in : a.v_in));
    size_t row_stride = fused ? (size_t)total_ch : (size_t)a.qkv_local;
    size_t col_off = fused ? (size_t)ch : (size_t)c;
    float* dst = (part == 0) ? a.q_out : ((part == 1) ? a.k_out : a.v_out);

    const float* w = a.conv_w + (size_t)ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = a.conv_state + (size_t)ch * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    size_t snap_stride = (size_t)total_ch * 3;

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        float x = bf16_to_f32(src[(size_t)tok * row_stride + col_off]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1;
        s1 = s2;
        s2 = x;
        dst[(size_t)tok * a.qkv_local + c] = acc * glm5_sigmoid(acc);
        if (tok + 1 < a.num_tokens) {
            float* sp = a.snap_conv_out + (size_t)tok * snap_stride + (size_t)ch * 3;
            sp[0] = s0;
            sp[1] = s1;
            sp[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

extern "C" __global__ void glm5_kda_prefill_snap(Glm5KdaRecurSnapArgs a) {
    int h = blockIdx.x;
    if (h >= a.n_heads) return;
    int v = threadIdx.x;
    int hd = a.head_dim;
    if (v >= hd) return;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_eg[128];
    __shared__ float smem[32];

    float* S = a.state + (size_t)h * hd * hd;
    size_t layer_stride = (size_t)a.n_heads * hd * hd;
    float q_scale = rsqrtf((float)hd);

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        size_t off = (size_t)tok * (a.n_heads * hd) + (size_t)h * hd;
        float qv = a.q[off + v];
        float kv = a.k[off + v];
        float vv = a.v[off + v];
        float gv = a.g[off + v];
        float beta = a.beta[(size_t)tok * a.n_heads + h];

        float q_ss = glm5_block_sum(qv * qv, smem);
        float k_ss = glm5_block_sum(kv * kv, smem);
        s_q[v] = (qv * rsqrtf(q_ss + 1e-6f)) * q_scale;
        s_k[v] = kv * rsqrtf(k_ss + 1e-6f);
        s_eg[v] = expf(gv);
        __syncthreads();

        float kv_mem = 0.0f;
        for (int k = 0; k < hd; ++k) {
            kv_mem += (S[k * hd + v] * s_eg[k]) * s_k[k];
        }
        float delta = (vv - kv_mem) * beta;
        float out_v = 0.0f;
        float* S_snap = (tok + 1 < a.num_tokens)
            ? (a.snap_state_out + (size_t)tok * layer_stride + (size_t)h * hd * hd)
            : nullptr;
        for (int k = 0; k < hd; ++k) {
            float ns = S[k * hd + v] * s_eg[k] + s_k[k] * delta;
            S[k * hd + v] = ns;
            if (S_snap) S_snap[k * hd + v] = ns;
            out_v += ns * s_q[k];
        }
        a.out[off + v] = out_v;
        __syncthreads();
    }
}

extern "C" __global__ void glm5_dsa_kpool_compress_snap(Glm5KpoolSnapArgs a) {
    int d = threadIdx.x;
    int hd = a.head_dim;
    if (d >= hd) return;

    int p0 = a.pos_ptr ? *a.pos_ptr : a.start_pos;
    float ape0 = a.ape[0 * hd + d];
    float ape1 = a.ape[1 * hd + d];
    float ape2 = a.ape[2 * hd + d];
    float ape3 = a.ape[3 * hd + d];
    size_t tail_stride = (size_t)3 * hd;

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        int pos = p0 + tok;
        int slot = pos & 3;
        float kv = bf16_to_f32(a.k_in[(size_t)tok * hd + d]);
        float gv = bf16_to_f32(a.gate_in[(size_t)tok * hd + d]);

        if (slot < 3) {
            a.tail_k[slot * hd + d] = kv;
            a.tail_g[slot * hd + d] = gv;
        } else {
            float k0 = a.tail_k[0 * hd + d];
            float k1 = a.tail_k[1 * hd + d];
            float k2 = a.tail_k[2 * hd + d];
            float g0 = a.tail_g[0 * hd + d] + ape0;
            float g1 = a.tail_g[1 * hd + d] + ape1;
            float g2 = a.tail_g[2 * hd + d] + ape2;
            float g3 = gv + ape3;
            float mx = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
            float w0 = expf(g0 - mx);
            float w1 = expf(g1 - mx);
            float w2 = expf(g2 - mx);
            float w3 = expf(g3 - mx);
            float inv = 1.0f / (w0 + w1 + w2 + w3);
            float kc = (w0 * inv) * k0 + (w1 * inv) * k1 + (w2 * inv) * k2 + (w3 * inv) * kv;
            int grp = pos >> 2;
            a.k_pool[(size_t)grp * hd + d] = f32_to_bf16(kc);
        }
        if (tok + 1 < a.num_tokens) {
            float* sk = a.snap_tail_k_out + (size_t)tok * tail_stride;
            float* sg = a.snap_tail_g_out + (size_t)tok * tail_stride;
            sk[0 * hd + d] = a.tail_k[0 * hd + d];
            sk[1 * hd + d] = a.tail_k[1 * hd + d];
            sk[2 * hd + d] = a.tail_k[2 * hd + d];
            sg[0 * hd + d] = a.tail_g[0 * hd + d];
            sg[1 * hd + d] = a.tail_g[1 * hd + d];
            sg[2 * hd + d] = a.tail_g[2 * hd + d];
        }
    }
}

extern "C" __global__ void glm5_argmax_batch_f32(Glm5ArgmaxBatchArgs a) {
    // Grid: num_rows, Block: 256
    int row = blockIdx.x;
    if (row >= a.num_rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const float* lrow = a.logits + (size_t)row * a.vocab_local;

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    float bv = -1e38f;
    int bi = 0;
    for (int i = tid; i < a.vocab_local; i += bdim) {
        float v = lrow[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        a.out_vals[row] = s_val[0];
        a.out_idxs[row] = s_idx[0] + a.vocab_start;
    }
}

extern "C" __global__ void glm5_moe_sort_offsets(Glm5MoeSortArgs a) {
    // Grid: 1, Block: 256
    __shared__ int s_cnt[512];
    __shared__ int s_off[512];
    int tid = threadIdx.x;
    int n_exp = a.n_experts;
    int total_pairs = a.num_tokens * a.top_k;

    for (int e = tid; e < n_exp; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int e = a.topk_idx[p];
        if (e >= 0 && e < n_exp) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int run = 0;
        int n_act = 0;
        for (int e = 0; e < n_exp; ++e) {
            a.expert_offsets[e] = run;
            s_off[e] = run;
            int c = s_cnt[e];
            if (c > 0 && a.num_tokens > 1 && a.num_tokens <= 8) {
                a.expert_offsets[n_exp + 2 + n_act] = e;
                n_act += 1;
            }
            run += c;
        }
        a.expert_offsets[n_exp] = run;
        if (a.num_tokens == 1) {
            for (int k = 0; k < a.top_k; ++k) {
                a.expert_offsets[n_exp + 1 + k] = a.topk_idx[k];
            }
        } else if (a.num_tokens <= 8) {
            a.expert_offsets[n_exp + 1] = n_act;
        }
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int e = a.topk_idx[p];
        if (e >= 0 && e < n_exp) {
            int dst = atomicAdd(&s_off[e], 1);
            a.dst2src[dst] = p;
        }
    }
}

extern "C" __global__ void glm5_moe_reduce_partials_add(Glm5MoeReduceArgs a) {
    // Grid: (num_tokens, ceil(dim / 256), 1), Block: 256
    int tok = blockIdx.x;
    int col = blockIdx.y * 256 + threadIdx.x;
    if (tok >= a.num_tokens || col >= a.dim) return;
    float sum = bf16_to_f32(a.shared[(size_t)tok * a.dim + col]);
    const float* pbase = a.partials + (size_t)tok * a.top_k * a.dim + col;
    for (int k = 0; k < a.top_k; ++k) {
        sum += pbase[(size_t)k * a.dim];
    }
    a.out[(size_t)tok * a.dim + col] = f32_to_bf16(sum);
}

// ============================================================================
// 8. Register-resident KDA prefill (head_dim == 128, 8 CTAs/head, 0 global S traffic in loop)
//    + 8-token batched MLA per-head projection (absorb_q / project_v)
// ============================================================================

template <bool WRITE_BACK>
__device__ void glm5_kda_prefill_reg128_impl(const Glm5KdaRecurArgs& a) {
    // Grid: (n_heads, 8, 1), Block: 128 (k_grp = tid >> 4 in 0..7, v_local = tid & 15 in 0..15)
    int h = blockIdx.x;
    int v_blk = blockIdx.y;
    if (h >= a.n_heads || v_blk >= 8) return;

    int tid = threadIdx.x;
    int k_grp = tid >> 4;
    int v_loc = tid & 15;
    int k0 = k_grp * 16;
    int v_idx = v_blk * 16 + v_loc;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_eg[128];
    __shared__ float s_v[16];
    __shared__ float s_delta[16];
    __shared__ float s_red[8][17];
    __shared__ float smem[32];

    float* S = a.state + (size_t)h * 128 * 128;
    float r_S[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        r_S[i] = S[(k0 + i) * 128 + v_idx];
    }

    const float q_scale = rsqrtf(128.0f);

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        size_t off = (size_t)tok * (a.n_heads * 128) + (size_t)h * 128;
        float qv = a.q[off + tid];
        float kv = a.k[off + tid];
        float gv = a.g[off + tid];
        float beta = a.beta[(size_t)tok * a.n_heads + h];

        float q_ss = glm5_block_sum(qv * qv, smem);
        float k_ss = glm5_block_sum(kv * kv, smem);
        s_q[tid] = (qv * rsqrtf(q_ss + 1e-6f)) * q_scale;
        s_k[tid] = kv * rsqrtf(k_ss + 1e-6f);
        s_eg[tid] = expf(gv);
        if (tid < 16) {
            s_v[tid] = a.v[off + v_blk * 16 + tid];
        }
        __syncthreads();

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            kv_part = fmaf(r_S[i] * s_eg[k0 + i], s_k[k0 + i], kv_part);
        }
        s_red[k_grp][v_loc] = kv_part;
        __syncthreads();

        if (k_grp == 0) {
            float kv_mem = s_red[0][v_loc] + s_red[1][v_loc] + s_red[2][v_loc] + s_red[3][v_loc]
                         + s_red[4][v_loc] + s_red[5][v_loc] + s_red[6][v_loc] + s_red[7][v_loc];
            s_delta[v_loc] = (s_v[v_loc] - kv_mem) * beta;
        }
        __syncthreads();

        float dlt = s_delta[v_loc];
        float out_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float ns = fmaf(s_k[k0 + i], dlt, r_S[i] * s_eg[k0 + i]);
            r_S[i] = ns;
            out_part = fmaf(ns, s_q[k0 + i], out_part);
        }
        s_red[k_grp][v_loc] = out_part;
        __syncthreads();

        if (k_grp == 0) {
            float ov = s_red[0][v_loc] + s_red[1][v_loc] + s_red[2][v_loc] + s_red[3][v_loc]
                     + s_red[4][v_loc] + s_red[5][v_loc] + s_red[6][v_loc] + s_red[7][v_loc];
            a.out[off + v_idx] = ov;
        }
        __syncthreads();
    }

    if constexpr (WRITE_BACK) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            S[(k0 + i) * 128 + v_idx] = r_S[i];
        }
    }
}

extern "C" __global__ void glm5_kda_prefill_reg128(Glm5KdaRecurArgs a) {
    glm5_kda_prefill_reg128_impl<true>(a);
}

extern "C" __global__ void glm5_kda_verify_reg128(Glm5KdaRecurArgs a) {
    glm5_kda_prefill_reg128_impl<false>(a);
}

extern "C" __global__ void glm5_mla_per_head_batched(Glm5MlaAbsorbArgs a) {
    // Grid: (ceil(num_tokens / 8), n_heads, ceil(out_dim / 4)), Block: 128 (4 warps = 4 output rows)
    int t0 = blockIdx.x * 8;
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o = blockIdx.z * 4 + warp;
    if (t0 >= a.num_tokens || h >= a.n_heads || o >= a.out_dim) return;
    int cnt = a.num_tokens - t0;
    if (cnt > 8) cnt = 8;

    const bf16_t* w = a.w + ((size_t)h * a.out_dim + o) * a.in_dim;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int n8 = a.in_dim >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    size_t tok_stride8 = ((size_t)a.n_heads * a.in_dim) >> 3;
    const uint4* x0_8 = reinterpret_cast<const uint4*>(a.inp + ((size_t)t0 * a.n_heads + h) * a.in_dim);

    for (int i = lane; i < n8; i += 32) {
        uint4 wv = __ldg(w8 + i);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(w2[0]);
        float2 wf1 = __bfloat1622float2(w2[1]);
        float2 wf2 = __bfloat1622float2(w2[2]);
        float2 wf3 = __bfloat1622float2(w2[3]);
        for (int t = 0; t < cnt; ++t) {
            uint4 xv = __ldg(x0_8 + (size_t)t * tok_stride8 + i);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(x2[0]);
            float2 xf1 = __bfloat1622float2(x2[1]);
            float2 xf2 = __bfloat1622float2(x2[2]);
            float2 xf3 = __bfloat1622float2(x2[3]);
            float s = acc[t];
            s = fmaf(xf0.x, wf0.x, s); s = fmaf(xf0.y, wf0.y, s);
            s = fmaf(xf1.x, wf1.x, s); s = fmaf(xf1.y, wf1.y, s);
            s = fmaf(xf2.x, wf2.x, s); s = fmaf(xf2.y, wf2.y, s);
            s = fmaf(xf3.x, wf3.x, s); s = fmaf(xf3.y, wf3.y, s);
            acc[t] = s;
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float v = glm5_warp_sum(acc[t]);
        if (lane == 0) {
            a.out[((size_t)(t0 + t) * a.n_heads + h) * a.out_dim + o] = f32_to_bf16(v);
        }
    }
}

extern "C" __global__ void glm5_mla_prefill_tiled4(Glm5MlaAttnArgs a) {
    // Grid: (ceil(num_tokens / 4), n_heads, 1), Block: 128 (4 elems/thread in registers, 4 queries share c_kv!)
    int t0 = blockIdx.x * 4;
    int h = blockIdx.y;
    if (t0 >= a.num_tokens || h >= a.n_heads) return;
    int cnt = a.num_tokens - t0;
    if (cnt > 4) cnt = 4;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int kv_rank = a.kv_rank;
    int r4 = tid * 4;

    __shared__ float s_wdot[4][4]; // [warp][q]

    float q0[4], q1[4], q2[4], q3[4];
    float a0[4] = {0.f, 0.f, 0.f, 0.f};
    float a1[4] = {0.f, 0.f, 0.f, 0.f};
    float a2[4] = {0.f, 0.f, 0.f, 0.f};
    float a3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_run[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_run[4] = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        q0[t] = 0.f; q1[t] = 0.f; q2[t] = 0.f; q3[t] = 0.f;
        if (t < cnt && r4 < kv_rank) {
            const bf16_t* qp = a.q_abs + ((size_t)(t0 + t) * a.n_heads + h) * kv_rank + r4;
            uint2 qv = __ldg(reinterpret_cast<const uint2*>(qp));
            const __nv_bfloat162* q2v = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float2 f0 = __bfloat1622float2(q2v[0]);
            float2 f1 = __bfloat1622float2(q2v[1]);
            q0[t] = f0.x; q1[t] = f0.y; q2[t] = f1.x; q3[t] = f1.y;
        }
    }

    int p0 = a.pos_ptr ? *a.pos_ptr : a.start_pos;
    int max_k = p0 + t0 + cnt - 1;

    for (int k_pos = 0; k_pos <= max_k; ++k_pos) {
        float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f;
        if (r4 < kv_rank) {
            const bf16_t* kv = a.c_kv + (size_t)k_pos * kv_rank + r4;
            uint2 kv2 = __ldg(reinterpret_cast<const uint2*>(kv));
            const __nv_bfloat162* k2v = reinterpret_cast<const __nv_bfloat162*>(&kv2);
            float2 f0 = __bfloat1622float2(k2v[0]);
            float2 f1 = __bfloat1622float2(k2v[1]);
            k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float d = q0[t] * k0 + q1[t] * k1 + q2[t] * k2 + q3[t] * k3;
            d = glm5_warp_sum(d);
            if (lane == 0) s_wdot[warp][t] = d;
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < cnt && k_pos <= p0 + t0 + t) {
                float score = (s_wdot[0][t] + s_wdot[1][t] + s_wdot[2][t] + s_wdot[3][t]) * a.scale;
                float m_new = fmaxf(m_run[t], score);
                float alpha = expf(m_run[t] - m_new);
                float p = expf(score - m_new);
                l_run[t] = l_run[t] * alpha + p;
                m_run[t] = m_new;
                a0[t] = fmaf(p, k0, a0[t] * alpha);
                a1[t] = fmaf(p, k1, a1[t] * alpha);
                a2[t] = fmaf(p, k2, a2[t] * alpha);
                a3[t] = fmaf(p, k3, a3[t] * alpha);
            }
        }
        __syncthreads();
    }

    if (r4 < kv_rank) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < cnt) {
                float inv_l = (l_run[t] > 0.f) ? (1.0f / l_run[t]) : 0.f;
                bf16_t* out_ptr = a.out_lat + ((size_t)(t0 + t) * a.n_heads + h) * kv_rank + r4;
                out_ptr[0] = f32_to_bf16(a0[t] * inv_l);
                out_ptr[1] = f32_to_bf16(a1[t] * inv_l);
                out_ptr[2] = f32_to_bf16(a2[t] * inv_l);
                out_ptr[3] = f32_to_bf16(a3[t] * inv_l);
            }
        }
    }
}

// ============================================================================
// 9. GLM-5 Multimodal Vision (24L ViT + 2D Axial RoPE) & MM Embed Splice
// ============================================================================

extern "C" __global__ void glm5_embed_broadcast_mm(Glm5EmbedMmArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = a.tokens[tok];
    const bf16_t* src;
    if (tid < 0) {
        int mm_idx = -tid - 1;
        if (mm_idx >= a.n_mm) mm_idx = 0;
        src = a.mm_embeds + (size_t)mm_idx * a.dim;
    } else {
        if (tid >= a.vocab_size) tid = 0;
        src = a.embed_w + (size_t)tid * a.dim;
    }
    bf16_t* dst = a.streams_out + (size_t)tok * 4 * a.dim;
    for (int j = threadIdx.x; j < a.dim; j += blockDim.x) {
        bf16_t v = src[j];
        dst[0 * a.dim + j] = v;
        dst[1 * a.dim + j] = v;
        dst[2 * a.dim + j] = v;
        dst[3 * a.dim + j] = v;
    }
}

extern "C" __global__ void glm5_vit_bias_res_bf16(Glm5VitBiasResArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = a.rows * a.dim;
    if (i >= total) return;
    int c = i % a.dim;
    float v = bf16_to_f32(a.x[i]);
    if (a.bias) v += bf16_to_f32(a.bias[c]);
    if (a.res) v += bf16_to_f32(a.res[i]);
    a.x[i] = f32_to_bf16(v);
}

extern "C" __global__ void glm5_vit_qk_norm_rope_2d(Glm5VitQkRopeArgs a) {
    // Grid: (n_patches, n_heads, 1), Block: 64 (head_dim == 64)
    int p = blockIdx.x;
    int h = blockIdx.y;
    int j = threadIdx.x;
    int hd = a.head_dim;
    if (p >= a.n_patches || h >= a.n_heads || j >= hd) return;

    int qkv_stride = 3 * a.n_heads * hd;
    int q_off = (0 * a.n_heads + h) * hd + j;
    int k_off = (1 * a.n_heads + h) * hd + j;
    int v_off = (2 * a.n_heads + h) * hd + j;
    const bf16_t* row = a.qkv + (size_t)p * qkv_stride;

    float qv = bf16_to_f32(row[q_off]) + (a.qkv_bias ? bf16_to_f32(a.qkv_bias[q_off]) : 0.f);
    float kv = bf16_to_f32(row[k_off]) + (a.qkv_bias ? bf16_to_f32(a.qkv_bias[k_off]) : 0.f);
    float vv = bf16_to_f32(row[v_off]) + (a.qkv_bias ? bf16_to_f32(a.qkv_bias[v_off]) : 0.f);

    __shared__ float s_q[64];
    __shared__ float s_k[64];
    __shared__ float smem[32];

    float q_ss = glm5_block_sum(qv * qv, smem);
    float k_ss = glm5_block_sum(kv * kv, smem);
    qv = qv * rsqrtf(q_ss / (float)hd + a.eps) * bf16_to_f32(a.q_norm_w[j]);
    kv = kv * rsqrtf(k_ss / (float)hd + a.eps) * bf16_to_f32(a.k_norm_w[j]);
    s_q[j] = qv;
    s_k[j] = kv;
    __syncthreads();

    int half_hd = hd >> 1;
    float q_rot = (j < half_hd) ? -s_q[j + half_hd] : s_q[j - half_hd];
    float k_rot = (j < half_hd) ? -s_k[j + half_hd] : s_k[j - half_hd];
    float c = a.cos_tbl[(size_t)p * hd + j];
    float s = a.sin_tbl[(size_t)p * hd + j];

    size_t dst_off = ((size_t)p * a.n_heads + h) * hd + j;
    a.q_out[dst_off] = f32_to_bf16(qv * c + q_rot * s);
    a.k_out[dst_off] = f32_to_bf16(kv * c + k_rot * s);
    a.v_out[dst_off] = f32_to_bf16(vv);
}

extern "C" __global__ void glm5_clamped_swiglu_fused(Glm5ClampedSwigluFusedArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = a.num_tokens * a.inter;
    if (i >= total) return;
    int tok = i / a.inter;
    int col = i - tok * a.inter;
    const bf16_t* row = a.gu + (size_t)tok * (2 * a.inter);
    float g = bf16_to_f32(row[col]);
    float u = bf16_to_f32(row[a.inter + col]);
    if (g > a.limit) g = a.limit;
    if (u > a.limit) u = a.limit;
    if (u < -a.limit) u = -a.limit;
    a.out[i] = f32_to_bf16((g * glm5_sigmoid(g)) * u);
}

extern "C" __global__ void glm5_vit_bidir_attn(Glm5VitAttnArgs a) {
    // Grid: (ceil(n_patches / 4), n_heads, 1), Block: 64 (4 queries share each K/V load!)
    int q0 = blockIdx.x * 4;
    int h = blockIdx.y;
    int j = threadIdx.x;
    int hd = a.head_dim;
    if (q0 >= a.n_patches || h >= a.n_heads || j >= hd) return;
    int cnt = a.n_patches - q0;
    if (cnt > 4) cnt = 4;

    int lane = j & 31;
    int warp = j >> 5;
    __shared__ float s_wdot[2][4]; // [warp][q]
    size_t stride = (size_t)a.n_heads * hd;

    float qv[4] = {0.f, 0.f, 0.f, 0.f};
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float m_run[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_run[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < cnt) {
            qv[t] = bf16_to_f32(a.q[(size_t)(q0 + t) * stride + (size_t)h * hd + j]);
        }
    }

    for (int k_pos = 0; k_pos < a.n_patches; ++k_pos) {
        size_t koff = (size_t)k_pos * stride + (size_t)h * hd + j;
        float kv = bf16_to_f32(a.k[koff]);
        float vv = bf16_to_f32(a.v[koff]);
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            float d = glm5_warp_sum(qv[t] * kv);
            if (lane == 0) s_wdot[warp][t] = d;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < cnt) {
                float score = (s_wdot[0][t] + s_wdot[1][t]) * a.scale;
                float m_new = fmaxf(m_run[t], score);
                float alpha = expf(m_run[t] - m_new);
                float p = expf(score - m_new);
                l_run[t] = l_run[t] * alpha + p;
                m_run[t] = m_new;
                acc[t] = fmaf(p, vv, acc[t] * alpha);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < cnt) {
            float inv_l = (l_run[t] > 0.f) ? (1.0f / l_run[t]) : 0.f;
            a.out[(size_t)(q0 + t) * stride + (size_t)h * hd + j] = f32_to_bf16(acc[t] * inv_l);
        }
    }
}

extern "C" __global__ void glm5_vit_gelu_bf16(Glm5VitGeluArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n_elems) return;
    float x = bf16_to_f32(a.x[i]);
    // Exact erf GELU (PyTorch nn.GELU default)
    float y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    a.x[i] = f32_to_bf16(y);
}
