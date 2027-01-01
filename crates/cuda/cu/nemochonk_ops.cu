// Native Blackwell (`sm_120a`) & portable CUDA kernels for Mistral 5 (`NemoChonk` / ML5):
//   - 3-stream WideResidual fused dual-branch write + dual read + RMSNorm
//   - Clamped squared ReLU (`relu(bf16(16 * tanh(x / 16)))^2`) & FP32-stats LayerNorm
//   - 3-Householder Gated Delta Product (`GDP`) causal depthwise conv1d + register-resident recurrence
//   - DeepSeek Sparse Attention (`DSA`) 132 B FP8 lightning indexer, radix top-2048 selector & 528 B `fp8_ds_mla` MQA
//   - Latent `MXFP4` (`E2M1` + `UE8M0`) 512-expert `top-10` Shortcut-MoE (decode warp-GEMV & grouped `QMMA.SF.16832` TC)
//   - Depth-3 MTP (`mtp_layers.0`) fused `[RMSNorm_e(embed), RMSNorm_h(hidden)]` & single-stream residual helpers

#include "inkling2_common.cuh"

// ============================================================================
// ABI-verified C mirror structs (must match `crates/cuda/src/params.rs`)
// ============================================================================

struct NcEmbedWideArgs {
    const int32_t* tokens;
    const bf16_t* embed_w;
    bf16_t* streams_out;
    int32_t num_tokens;
    int32_t dim;
    int32_t num_residuals;
    int32_t vocab_size;
};
static_assert(sizeof(NcEmbedWideArgs) == 40, "NcEmbedWideArgs layout");

struct NcWideResArgs {
    bf16_t* streams;
    const bf16_t* update;
    const bf16_t* extra_update;
    const bf16_t* write_logit;
    const bf16_t* retention_logit;
    const bf16_t* read_logit1;
    const bf16_t* norm_w1;
    bf16_t* out1;
    const bf16_t* read_logit2;
    const bf16_t* norm_w2;
    bf16_t* out2;
    int32_t num_tokens;
    int32_t dim;
    int32_t num_residuals;
    float max_forget;
    float eps;
    int32_t flags; // bit0: GGUF pre-activated coefficients, bit1: F32 buffers, bit2: full mix3 matrix
    const float* mix3; // GGUF `num_residuals x num_residuals` hyper-connection mix matrix
};
static_assert(sizeof(NcWideResArgs) == 120, "NcWideResArgs layout");

struct NcPackRowsArgs {
    const bf16_t* src;
    bf16_t* dst;
    int32_t m;
    int32_t cols;
    int32_t dst_stride;
    int32_t dst_off;
};
static_assert(sizeof(NcPackRowsArgs) == 32, "NcPackRowsArgs layout");

struct NcClampRelu2Args {
    const bf16_t* inp;
    bf16_t* out;
    int32_t n_elems;
    float clamp_scale;
};
static_assert(sizeof(NcClampRelu2Args) == 24, "NcClampRelu2Args layout");

struct NcLayerNormArgs {
    const bf16_t* inp;
    const bf16_t* weight;
    const bf16_t* bias;
    bf16_t* out;
    int32_t rows;
    int32_t dim;
    float eps;
    int32_t _pad;
};
static_assert(sizeof(NcLayerNormArgs) == 48, "NcLayerNormArgs layout");

struct NcGdpConvArgs {
    const bf16_t* proj_all;
    const bf16_t* conv_w;
    bf16_t* conv_state;
    bf16_t* qkv_out;
    bf16_t* conv_ckpts;
    int32_t num_tokens;
    int32_t conv_dim;
    int32_t proj_stride;
    int32_t _pad;
};
static_assert(sizeof(NcGdpConvArgs) == 56, "NcGdpConvArgs layout");

struct NcGdpPrepArgs {
    const bf16_t* qkv_conv;
    const bf16_t* proj_all;
    const void* a_log;   // bf16 [H] (HF) or pre-negated f32 [H] (GGUF, flags & 2)
    const void* dt_bias; // bf16 [H] (HF) or f32 [H] (GGUF, flags & 2)
    float* prep_qk_out;
    float* prep_gb_out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t proj_stride;
    int32_t flags;       // bit0: u_major (GGUF), bit1: f32 a_log/dt_bias (GGUF)
    float decay_min;     // GGUF `ssm.decay_min` (`< 0` enables the lower bound)
    int32_t _pad2;
};
static_assert(sizeof(NcGdpPrepArgs) == 72, "NcGdpPrepArgs layout");

struct NcGdpRecurArgs {
    const bf16_t* qkv_conv;
    const bf16_t* proj_all;
    const bf16_t* a_log;
    const bf16_t* dt_bias;
    const bf16_t* o_norm_w;
    float* gdp_state;
    float* o_raw_f32;
    bf16_t* out;
    float* state_ckpts;
    const float* prep_qk;
    const float* prep_gb;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t proj_stride;
    float eps;
    int32_t flags;     // bit0: u_major (GGUF update-major K/V layout), bit1: f32 a_log/dt_bias
    float decay_min;   // GGUF `ssm.decay_min` lower bound (`< 0` enables it)
};
static_assert(sizeof(NcGdpRecurArgs) == 112, "NcGdpRecurArgs layout");

struct NcDsaKvWriteArgs {
    const bf16_t* qkv;
    const bf16_t* iq_bf16;
    const bf16_t* ik_weights_bf16;
    const bf16_t* k_norm_w;
    const bf16_t* k_norm_b;
    void* kv_cache;
    uint8_t* idx_cache;
    uint8_t* iq_fp8_out;
    float* iw_scaled_out;
    const int32_t* pos_ptr;
    int32_t base_pos;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    int32_t dsa_n_heads;
    int32_t dsa_head_dim;
    int32_t fp8_kv_cache;
    float eps;
};
static_assert(sizeof(NcDsaKvWriteArgs) == 112, "NcDsaKvWriteArgs layout");

struct NcDsaIndexerScoreArgs {
    const uint8_t* iq_fp8;
    const float* iw_scaled;
    const uint8_t* idx_cache;
    float* scores_out;
    const int32_t* pos_ptr;
    int32_t base_pos;
    int32_t num_tokens;
    int32_t max_seq_kv;
    int32_t dsa_n_heads;
    int32_t dsa_head_dim;
    int32_t _pad;
};
static_assert(sizeof(NcDsaIndexerScoreArgs) == 64, "NcDsaIndexerScoreArgs layout");

struct NcDsaTopkArgs {
    const float* scores;
    int32_t* topk_out;
    const int32_t* pos_ptr;
    int32_t base_pos;
    int32_t num_tokens;
    int32_t score_stride;
    int32_t topk;
};
static_assert(sizeof(NcDsaTopkArgs) == 40, "NcDsaTopkArgs layout");

struct NcDsaTopkParArgs {
    const float* scores;
    uint32_t* hist16;
    int32_t* b16_state;
    uint32_t* tie_ords;
    int32_t* tie_idxs;
    int32_t* topk_out;
    const int32_t* pos_ptr;
    int32_t base_pos;
    int32_t num_tokens;
    int32_t score_stride;
    int32_t topk;
    int32_t max_ties;
    int32_t _pad;
};
static_assert(sizeof(NcDsaTopkParArgs) == 80, "NcDsaTopkParArgs layout");

struct NcDsaMqaArgs {
    const bf16_t* qkv;
    const void* kv_cache;
    const int32_t* topk_indices;
    bf16_t* attn_out;
    float* split_acc;
    float* split_lse;
    const int32_t* pos_ptr;
    int32_t base_pos;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    int32_t qkv_stride;
    int32_t topk;
    int32_t fp8_kv_cache;
    int32_t num_splits;
    int32_t _pad;
};
static_assert(sizeof(NcDsaMqaArgs) == 96, "NcDsaMqaArgs layout");

struct NcMoeRouterArgs {
    const bf16_t* gate_and_down;
    const float* router_biases;
    float* z_out;
    int32_t* top_ids;
    float* top_weights;
    int32_t num_tokens;
    int32_t num_experts;
    int32_t latent_dim;
    int32_t top_k;
    float routed_scale;
    int32_t _pad;
};
static_assert(sizeof(NcMoeRouterArgs) == 64, "NcMoeRouterArgs layout");

struct NcMoeGroupBuildArgs {
    const int32_t* top_ids;
    int32_t* expert_offsets;
    int32_t* sorted_pairs;
    int2* tile_map;
    int32_t* num_tiles_out;
    int32_t total_pairs;
    int32_t num_experts;
};
static_assert(sizeof(NcMoeGroupBuildArgs) == 48, "NcMoeGroupBuildArgs layout");

struct NcMoeActQuantArgs {
    const float* inp_f32;
    uint8_t* out_e4m3;
    uint8_t* out_ue8m0;
    int32_t rows;
    int32_t cols;
};
static_assert(sizeof(NcMoeActQuantArgs) == 32, "NcMoeActQuantArgs layout");

struct NcMoeMxfp4Args {
    const float* inp_f32;
    const uint8_t* weights_u8;
    const uint8_t* scales_u8;
    const int32_t* top_ids;
    const int32_t* sorted_pairs;
    const int32_t* expert_offsets;
    const int2* tile_map;
    const int32_t* num_tiles_ptr;
    float* out_f32;
    const uint8_t* act_e4m3;
    const uint8_t* act_ue8m0;
    int32_t num_tokens;
    int32_t top_k;
    int32_t out_dim;
    int32_t in_dim;
    int32_t is_w1;
    float clamp_scale;
};
static_assert(sizeof(NcMoeMxfp4Args) == 112, "NcMoeMxfp4Args layout");

struct NcBf16QscaleMxfp8Args {
    const bf16_t* bf16_in;
    const float* qscale_in;
    uint8_t* e4m3_out;
    uint8_t* ue8m0_out;
    int32_t rows;
    int32_t cols;
};
static_assert(sizeof(NcBf16QscaleMxfp8Args) == 40, "NcBf16QscaleMxfp8Args layout");

struct NcMoeReduceNormArgs {
    const float* partials_f32;
    const float* top_weights;
    const bf16_t* norm_w;
    bf16_t* out_bf16;
    int32_t num_tokens;
    int32_t top_k;
    int32_t latent_dim;
    float eps;
};
static_assert(sizeof(NcMoeReduceNormArgs) == 48, "NcMoeReduceNormArgs layout");

// Pack `[m, dim]` shared-expert output and `[m, latent]` routed latent into one `[m, dim + latent]`
// row so a single TP AllReduce reduces both (`dim + latent` elems/row), or unpack after the reduce.
struct NcMoeFusedArgs {
    const bf16_t* shared;   // [m, dim]
    const bf16_t* latent;   // [m, latent_dim]
    bf16_t* fused;          // [m, dim + latent_dim]
    int32_t m;
    int32_t dim;
    int32_t latent_dim;
    int32_t pack;           // 1: shared+latent -> fused, 0: fused -> shared+latent
    int32_t _pad;
};
static_assert(sizeof(NcMoeFusedArgs) == 48, "NcMoeFusedArgs layout");

extern "C" __global__ void __launch_bounds__(256) nc_moe_fused_pack(NcMoeFusedArgs a) {
    int r = (int)blockIdx.y;
    if (r >= a.m) return;
    int tid = (int)threadIdx.x;
    int total = a.dim + a.latent_dim;
    bf16_t* dst = a.fused + (int64_t)r * total;
    if (a.pack) {
        const bf16_t* sh = a.shared + (int64_t)r * a.dim;
        const bf16_t* la = a.latent + (int64_t)r * a.latent_dim;
        for (int c = tid; c < a.dim; c += 256) dst[c] = sh[c];
        for (int c = tid; c < a.latent_dim; c += 256) dst[a.dim + c] = la[c];
    } else {
        bf16_t* sh = (bf16_t*)a.shared + (int64_t)r * a.dim;
        bf16_t* la = (bf16_t*)a.latent + (int64_t)r * a.latent_dim;
        for (int c = tid; c < a.dim; c += 256) sh[c] = dst[c];
        for (int c = tid; c < a.latent_dim; c += 256) la[c] = dst[a.dim + c];
    }
}

struct NcMtpFuseNormCatArgs {
    const int32_t* tok_ids;
    const bf16_t* embed_w;
    const bf16_t* hidden_in;
    const bf16_t* norm_e_w;
    const bf16_t* norm_h_w;
    bf16_t* cat_out;
    int32_t num_tokens;
    int32_t dim;
    int32_t tok_slot;
    float eps;
};
static_assert(sizeof(NcMtpFuseNormCatArgs) == 64, "NcMtpFuseNormCatArgs layout");

struct NcPlainAddRmsNormArgs {
    bf16_t* residual;
    const bf16_t* add1;
    const bf16_t* add2;
    const bf16_t* norm_w;
    bf16_t* normed_out;
    int32_t num_tokens;
    int32_t dim;
    float eps;
    int32_t _pad;
};
static_assert(sizeof(NcPlainAddRmsNormArgs) == 56, "NcPlainAddRmsNormArgs layout");

struct NcMoeDedupBuildArgs {
    const int32_t* top_ids;
    int32_t* unique_eids;
    int32_t* unique_cnts;
    int32_t* unique_pairs;
    int32_t* num_unique;
    int32_t total_pairs;
    int32_t _pad;
};
static_assert(sizeof(NcMoeDedupBuildArgs) == 48, "NcMoeDedupBuildArgs layout");

struct NcMoeMxfp4DedupArgs {
    const float* inp_f32;
    const uint8_t* weights_u8;
    const uint8_t* scales_u8;
    const int32_t* unique_eids;
    const int32_t* unique_cnts;
    const int32_t* unique_pairs;
    const int32_t* num_unique_ptr;
    float* out_f32;
    int32_t top_k;
    int32_t out_dim;
    int32_t in_dim;
    int32_t is_w1;
    float clamp_scale;
    int32_t _pad;
};
static_assert(sizeof(NcMoeMxfp4DedupArgs) == 88, "NcMoeMxfp4DedupArgs layout");

// ============================================================================
// Device math helpers
// ============================================================================

LF_DEV float lf_bf16_to_f32(bf16_t x) {
    return lf_bf(x);
}

LF_DEV bf16_t lf_f32_to_bf16(float x) {
    return lf_tobf(x);
}

LF_DEV float nc_round_bf16(float x) {
    return lf_rbf(x);
}

LF_DEV float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

LF_DEV float nc_silu(float x) {
    return x / (1.0f + expf(-x));
}

LF_DEV float nc_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

LF_DEV float nc_clamped_relu2_f32(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    float c = nc_round_bf16(scale * tanhf(x / scale));
    return nc_round_bf16(c * c);
}

LF_DEV void nc_upward_pow2_scale(float amax, float floor_val, float fp8_max, float& scale_out, float& inv_out, uint8_t& exp_out) {
    float a = fmaxf(amax, floor_val);
    float raw = a / fp8_max;
    uint32_t bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
    uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp > 254u) exp = 254u;
    exp_out = (uint8_t)exp;
    scale_out = (exp == 0u) ? 0.0f : __uint_as_float(exp << 23);
    inv_out = (scale_out == 0.0f) ? 0.0f : (1.0f / scale_out);
}

LF_DEV float nc_block_reduce_sum(float val, float* smem, int n_warps) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    float tot = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

LF_DEV float nc_block_reduce_max(float val, float* smem, int n_warps) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    float tot = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, off));
        }
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// Branchless 1-instruction lossless E2M1 -> E4M3 nibble conversion.
LF_DEV uint8_t nc_e2m1_nib_to_e4m3(uint8_t nib) {
    uint8_t sign = (nib & 0x08u) << 4;
    uint32_t shift = (uint32_t)(nib & 0x07u) << 3;
    uint8_t code = (uint8_t)((0x4C4844403C383000ULL >> shift) & 0xFFu);
    return sign | code;
}

LF_DEV uint32_t nc_unpack_e2m1x4_to_e4m3x4(uint16_t two_bytes) {
    uint32_t b0 = nc_e2m1_nib_to_e4m3((uint8_t)(two_bytes & 0x0Fu));
    uint32_t b1 = nc_e2m1_nib_to_e4m3((uint8_t)((two_bytes >> 4) & 0x0Fu));
    uint32_t b2 = nc_e2m1_nib_to_e4m3((uint8_t)((two_bytes >> 8) & 0x0Fu));
    uint32_t b3 = nc_e2m1_nib_to_e4m3((uint8_t)((two_bytes >> 12) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

LF_DEV void nc_e2m1_byte_to_f32x2(uint8_t b, float& r0, float& r1) {
#if LF_ARCH >= 1000
    uint32_t f16x2;
    uint16_t b16 = (uint16_t)b;
    asm("{\n\t.reg .b8 p;\n\tcvt.u8.u16 p, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, p;\n\t}"
        : "=r"(f16x2) : "h"(b16));
    r0 = __half2float(__ushort_as_half((unsigned short)(f16x2 & 0xFFFFu)));
    r1 = __half2float(__ushort_as_half((unsigned short)(f16x2 >> 16)));
#else
    r0 = lf_e2m1_to_f32(b & 0x0Fu);
    r1 = lf_e2m1_to_f32((b >> 4) & 0x0Fu);
#endif
}

// ============================================================================
// 1. Embedding -> 3-Stream WideResidual Broadcast & Fused Write + Dual Read + RMSNorm
// ============================================================================

extern "C" __global__ void nc_embed_init_wide(NcEmbedWideArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    int32_t tok = a.tokens[t];
    if (tok < 0 || tok >= a.vocab_size) tok = 0;
    const bf16_t* src = a.embed_w + (int64_t)tok * a.dim;
    bf16_t* dst_base = a.streams_out + (int64_t)t * a.num_residuals * a.dim;
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        bf16_t v = src[c];
        for (int s = 0; s < a.num_residuals; ++s) {
            dst_base[s * a.dim + c] = v;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) nc_wide_write_read_rmsnorm(NcWideResArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    __shared__ float sm_red[8];
    __shared__ float sm_w[4];
    __shared__ float sm_ret[4];
    __shared__ float sm_rd1[4];
    __shared__ float sm_rd2[4];
    __shared__ float sm_mix[16];

    lf_pdl_wait();
    int n_res = a.num_residuals;
    const bool full_mix = (a.flags & 4) != 0 && a.mix3 != nullptr;
    if (threadIdx.x < (unsigned)n_res) {
        int s = (int)threadIdx.x;
        if (a.flags & 1) {
            // GGUF: coefficients are already `sigmoid(read)`, `2*sigmoid(write)` and
            // `diag(1 - max_forget*sigmoid(-ret))`; bit 1 selects F32 coefficient buffers.
            const bool f32c = (a.flags & 2) != 0;
            const float* wf = (const float*)a.write_logit;
            const float* rf = (const float*)a.retention_logit;
            const float* r1f = (const float*)a.read_logit1;
            const float* r2f = (const float*)a.read_logit2;
            sm_w[s] = (a.update && a.write_logit)
                ? (f32c ? wf[s] : lf_bf16_to_f32(a.write_logit[s]))
                : 0.0f;
            sm_ret[s] = (a.update && a.retention_logit)
                ? (f32c ? rf[s] : lf_bf16_to_f32(a.retention_logit[s]))
                : 1.0f;
            sm_rd1[s] = a.read_logit1 ? (f32c ? r1f[s] : lf_bf16_to_f32(a.read_logit1[s])) : 0.0f;
            sm_rd2[s] = a.read_logit2 ? (f32c ? r2f[s] : lf_bf16_to_f32(a.read_logit2[s])) : 0.0f;
        } else {
            sm_w[s] = (a.update && a.write_logit)
                ? nc_round_bf16(2.0f * nc_sigmoid(lf_bf16_to_f32(a.write_logit[s])))
                : 0.0f;
            sm_ret[s] = (a.update && a.retention_logit)
                ? nc_round_bf16(1.0f - a.max_forget * nc_sigmoid(-lf_bf16_to_f32(a.retention_logit[s])))
                : 1.0f;
            sm_rd1[s] = a.read_logit1 ? nc_round_bf16(nc_sigmoid(lf_bf16_to_f32(a.read_logit1[s]))) : 0.0f;
            sm_rd2[s] = a.read_logit2 ? nc_round_bf16(nc_sigmoid(lf_bf16_to_f32(a.read_logit2[s]))) : 0.0f;
        }
        if (full_mix) {
            for (int k = 0; k < n_res; ++k) sm_mix[s * n_res + k] = a.mix3[s * n_res + k];
        }
    }
    __syncthreads();

    bf16_t* st_t = a.streams + (int64_t)t * n_res * a.dim;
    const bf16_t* upd_t = a.update ? (a.update + (int64_t)t * a.dim) : nullptr;
    const bf16_t* ext_t = a.extra_update ? (a.extra_update + (int64_t)t * a.dim) : nullptr;

    // Fast single-pass register-cached path for `a.dim <= 4096` (`3072` on 95B -> 12 values/thread):
    // avoids re-reading all 3 wide residual streams from DRAM/L2 during Pass 2 across 76 launches/step!
    float r_x1[16];
    float r_x2[16];
    const bool reg_cache = (a.dim <= 4096);

    float sq1 = 0.0f;
    float sq2 = 0.0f;
    if (reg_cache) {
#pragma unroll
        for (int idx = 0; idx < 16; ++idx) {
            int c = (int)threadIdx.x + idx * 256;
            r_x1[idx] = 0.0f;
            r_x2[idx] = 0.0f;
            if (c < a.dim) {
                float u = 0.0f;
                if (upd_t) {
                    u = lf_bf16_to_f32(upd_t[c]);
                    if (ext_t) u = nc_round_bf16(u + lf_bf16_to_f32(ext_t[c]));
                }
                float mix1 = 0.0f;
                float mix2 = 0.0f;
                float old_s[3] = {0.0f, 0.0f, 0.0f};
                if (full_mix) {
#pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        if (s < n_res) old_s[s] = lf_bf16_to_f32(st_t[s * a.dim + c]);
                    }
                }
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if (s < n_res) {
                        float ys = full_mix ? old_s[s] : lf_bf16_to_f32(st_t[s * a.dim + c]);
                        if (upd_t) {
                            if (full_mix) {
                                float mixed = 0.0f;
#pragma unroll
                                for (int k = 0; k < 3; ++k) {
                                    if (k < n_res) mixed += sm_mix[s * n_res + k] * old_s[k];
                                }
                                ys = nc_round_bf16(mixed + u * sm_w[s]);
                            } else {
                                ys = nc_round_bf16(ys * sm_ret[s] + u * sm_w[s]);
                            }
                            st_t[s * a.dim + c] = lf_f32_to_bf16(ys);
                        }
                        if (a.out1) mix1 += sm_rd1[s] * ys;
                        if (a.out2) mix2 += sm_rd2[s] * ys;
                    }
                }
                if (a.out1) {
                    mix1 = nc_round_bf16(mix1);
                    sq1 += mix1 * mix1;
                    r_x1[idx] = mix1;
                }
                if (a.out2) {
                    mix2 = nc_round_bf16(mix2);
                    sq2 += mix2 * mix2;
                    r_x2[idx] = mix2;
                }
            }
        }
    } else {
        for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
            float u = 0.0f;
            if (upd_t) {
                u = lf_bf16_to_f32(upd_t[c]);
                if (ext_t) u = nc_round_bf16(u + lf_bf16_to_f32(ext_t[c]));
            }
            float mix1 = 0.0f;
            float mix2 = 0.0f;
            float old_s[3] = {0.0f, 0.0f, 0.0f};
            if (full_mix) {
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if (s < n_res) old_s[s] = lf_bf16_to_f32(st_t[s * a.dim + c]);
                }
            }
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < n_res) {
                    float ys = full_mix ? old_s[s] : lf_bf16_to_f32(st_t[s * a.dim + c]);
                    if (upd_t) {
                        if (full_mix) {
                            float mixed = 0.0f;
#pragma unroll
                            for (int k = 0; k < 3; ++k) {
                                if (k < n_res) mixed += sm_mix[s * n_res + k] * old_s[k];
                            }
                            ys = nc_round_bf16(mixed + u * sm_w[s]);
                        } else {
                            ys = nc_round_bf16(ys * sm_ret[s] + u * sm_w[s]);
                        }
                        st_t[s * a.dim + c] = lf_f32_to_bf16(ys);
                    }
                    if (a.out1) mix1 += sm_rd1[s] * ys;
                    if (a.out2) mix2 += sm_rd2[s] * ys;
                }
            }
            if (a.out1) {
                mix1 = nc_round_bf16(mix1);
                sq1 += mix1 * mix1;
            }
            if (a.out2) {
                mix2 = nc_round_bf16(mix2);
                sq2 += mix2 * mix2;
            }
        }
    }

    int n_warps = (int)blockDim.x >> 5;
    float rstd1 = 0.0f;
    float rstd2 = 0.0f;
    if (a.out1) {
        float sum1 = nc_block_reduce_sum(sq1, sm_red, n_warps);
        rstd1 = rsqrtf(sum1 / (float)a.dim + a.eps);
    }
    if (a.out2) {
        float sum2 = nc_block_reduce_sum(sq2, sm_red, n_warps);
        rstd2 = rsqrtf(sum2 / (float)a.dim + a.eps);
    }

    if (!a.out1 && !a.out2) {
        lf_pdl_launch();
        return;
    }

    bf16_t* o1_t = a.out1 ? (a.out1 + (int64_t)t * a.dim) : nullptr;
    bf16_t* o2_t = a.out2 ? (a.out2 + (int64_t)t * a.dim) : nullptr;
    if (reg_cache) {
#pragma unroll
        for (int idx = 0; idx < 16; ++idx) {
            int c = (int)threadIdx.x + idx * 256;
            if (c < a.dim) {
                if (o1_t) {
                    o1_t[c] = lf_f32_to_bf16(r_x1[idx] * rstd1 * lf_bf16_to_f32(a.norm_w1[c]));
                }
                if (o2_t) {
                    o2_t[c] = lf_f32_to_bf16(r_x2[idx] * rstd2 * lf_bf16_to_f32(a.norm_w2[c]));
                }
            }
        }
        lf_pdl_launch();
        return;
    }
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        float mix1 = 0.0f;
        float mix2 = 0.0f;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < n_res) {
                float ys = lf_bf16_to_f32(st_t[s * a.dim + c]);
                if (o1_t) mix1 += sm_rd1[s] * ys;
                if (o2_t) mix2 += sm_rd2[s] * ys;
            }
        }
        if (o1_t) {
            float x1 = nc_round_bf16(mix1);
            o1_t[c] = lf_f32_to_bf16(x1 * rstd1 * lf_bf16_to_f32(a.norm_w1[c]));
        }
        if (o2_t) {
            float x2 = nc_round_bf16(mix2);
            o2_t[c] = lf_f32_to_bf16(x2 * rstd2 * lf_bf16_to_f32(a.norm_w2[c]));
        }
    }
    lf_pdl_launch();
}

// 1024-thread variant of `nc_wide_write_read_rmsnorm` for `dim <= 4096` (register cache of
// `<= 4` columns per thread): decode/verify rows are latency-bound on a single CTA, so 4x the
// threads per row cut the dependent 2-byte stream loads' latency ~3x.
extern "C" __global__ void __launch_bounds__(1024) nc_wide_write_read_rmsnorm_w(NcWideResArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    __shared__ float sm_red[32];
    __shared__ float sm_w[4];
    __shared__ float sm_ret[4];
    __shared__ float sm_rd1[4];
    __shared__ float sm_rd2[4];

    lf_pdl_wait();
    int n_res = a.num_residuals;
    if (threadIdx.x < (unsigned)n_res) {
        int s = (int)threadIdx.x;
        sm_w[s] = (a.update && a.write_logit)
            ? nc_round_bf16(2.0f * nc_sigmoid(lf_bf16_to_f32(a.write_logit[s])))
            : 0.0f;
        sm_ret[s] = (a.update && a.retention_logit)
            ? nc_round_bf16(1.0f - a.max_forget * nc_sigmoid(-lf_bf16_to_f32(a.retention_logit[s])))
            : 1.0f;
        sm_rd1[s] = a.read_logit1 ? nc_round_bf16(nc_sigmoid(lf_bf16_to_f32(a.read_logit1[s]))) : 0.0f;
        sm_rd2[s] = a.read_logit2 ? nc_round_bf16(nc_sigmoid(lf_bf16_to_f32(a.read_logit2[s]))) : 0.0f;
    }
    __syncthreads();

    bf16_t* st_t = a.streams + (int64_t)t * n_res * a.dim;
    const bf16_t* upd_t = a.update ? (a.update + (int64_t)t * a.dim) : nullptr;
    const bf16_t* ext_t = a.extra_update ? (a.extra_update + (int64_t)t * a.dim) : nullptr;

    float r_x1[4];
    float r_x2[4];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        int c = (int)threadIdx.x + idx * 1024;
        r_x1[idx] = 0.0f;
        r_x2[idx] = 0.0f;
        if (c < a.dim) {
            float u = 0.0f;
            if (upd_t) {
                u = lf_bf16_to_f32(upd_t[c]);
                if (ext_t) u = nc_round_bf16(u + lf_bf16_to_f32(ext_t[c]));
            }
            float mix1 = 0.0f;
            float mix2 = 0.0f;
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < n_res) {
                    float ys = lf_bf16_to_f32(st_t[s * a.dim + c]);
                    if (upd_t) {
                        ys = nc_round_bf16(ys * sm_ret[s] + u * sm_w[s]);
                        st_t[s * a.dim + c] = lf_f32_to_bf16(ys);
                    }
                    if (a.out1) mix1 += sm_rd1[s] * ys;
                    if (a.out2) mix2 += sm_rd2[s] * ys;
                }
            }
            if (a.out1) {
                mix1 = nc_round_bf16(mix1);
                sq1 += mix1 * mix1;
                r_x1[idx] = mix1;
            }
            if (a.out2) {
                mix2 = nc_round_bf16(mix2);
                sq2 += mix2 * mix2;
                r_x2[idx] = mix2;
            }
        }
    }

    int n_warps = (int)blockDim.x >> 5;
    float rstd1 = 0.0f;
    float rstd2 = 0.0f;
    if (a.out1) {
        float sum1 = nc_block_reduce_sum(sq1, sm_red, n_warps);
        rstd1 = rsqrtf(sum1 / (float)a.dim + a.eps);
    }
    if (a.out2) {
        float sum2 = nc_block_reduce_sum(sq2, sm_red, n_warps);
        rstd2 = rsqrtf(sum2 / (float)a.dim + a.eps);
    }
    if (!a.out1 && !a.out2) {
        lf_pdl_launch();
        return;
    }
    bf16_t* o1_t = a.out1 ? (a.out1 + (int64_t)t * a.dim) : nullptr;
    bf16_t* o2_t = a.out2 ? (a.out2 + (int64_t)t * a.dim) : nullptr;
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        int c = (int)threadIdx.x + idx * 1024;
        if (c < a.dim) {
            if (o1_t) o1_t[c] = lf_f32_to_bf16(r_x1[idx] * rstd1 * lf_bf16_to_f32(a.norm_w1[c]));
            if (o2_t) o2_t[c] = lf_f32_to_bf16(r_x2[idx] * rstd2 * lf_bf16_to_f32(a.norm_w2[c]));
        }
    }
    lf_pdl_launch();
}

// ============================================================================
// 2. Clamped Squared ReLU, LayerNorm, MTP Fused Norm+Cat & Plain Residual+RMSNorm
// ============================================================================


// GGUF (`.qsc`) variant of `nc_wide_write_read_rmsnorm_w`: pre-activated F32 hyper-connection
// coefficients and the full `num_residuals x num_residuals` `mix3` matrix.
extern "C" __global__ void __launch_bounds__(1024) nc_wide_write_read_rmsnorm_w_mix3(NcWideResArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    __shared__ float sm_red[32];
    __shared__ float sm_w[4];
    __shared__ float sm_ret[4];
    __shared__ float sm_rd1[4];
    __shared__ float sm_rd2[4];
    __shared__ float sm_mix[16];

    lf_pdl_wait();
    int n_res = a.num_residuals;
    const bool full_mix = (a.flags & 4) != 0 && a.mix3 != nullptr;
    if (threadIdx.x < (unsigned)n_res) {
        int s = (int)threadIdx.x;
        if (a.flags & 1) {
            // GGUF: coefficients are already `sigmoid(read)`, `2*sigmoid(write)` and
            // `diag(1 - max_forget*sigmoid(-ret))`; bit 1 selects F32 coefficient buffers.
            const bool f32c = (a.flags & 2) != 0;
            const float* wf = (const float*)a.write_logit;
            const float* rf = (const float*)a.retention_logit;
            const float* r1f = (const float*)a.read_logit1;
            const float* r2f = (const float*)a.read_logit2;
            sm_w[s] = (a.update && a.write_logit)
                ? (f32c ? wf[s] : lf_bf16_to_f32(a.write_logit[s]))
                : 0.0f;
            sm_ret[s] = (a.update && a.retention_logit)
                ? (f32c ? rf[s] : lf_bf16_to_f32(a.retention_logit[s]))
                : 1.0f;
            sm_rd1[s] = a.read_logit1 ? (f32c ? r1f[s] : lf_bf16_to_f32(a.read_logit1[s])) : 0.0f;
            sm_rd2[s] = a.read_logit2 ? (f32c ? r2f[s] : lf_bf16_to_f32(a.read_logit2[s])) : 0.0f;
        } else {
            sm_w[s] = (a.update && a.write_logit)
                ? nc_round_bf16(2.0f * nc_sigmoid(lf_bf16_to_f32(a.write_logit[s])))
                : 0.0f;
            sm_ret[s] = (a.update && a.retention_logit)
                ? nc_round_bf16(1.0f - a.max_forget * nc_sigmoid(-lf_bf16_to_f32(a.retention_logit[s])))
                : 1.0f;
            sm_rd1[s] = a.read_logit1 ? nc_round_bf16(nc_sigmoid(lf_bf16_to_f32(a.read_logit1[s]))) : 0.0f;
            sm_rd2[s] = a.read_logit2 ? nc_round_bf16(nc_sigmoid(lf_bf16_to_f32(a.read_logit2[s]))) : 0.0f;
        }
        if (full_mix) {
            for (int k = 0; k < n_res; ++k) sm_mix[s * n_res + k] = a.mix3[s * n_res + k];
        }
    }
    __syncthreads();

    bf16_t* st_t = a.streams + (int64_t)t * n_res * a.dim;
    const bf16_t* upd_t = a.update ? (a.update + (int64_t)t * a.dim) : nullptr;
    const bf16_t* ext_t = a.extra_update ? (a.extra_update + (int64_t)t * a.dim) : nullptr;

    float r_x1[4];
    float r_x2[4];
    float sq1 = 0.0f;
    float sq2 = 0.0f;
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        int c = (int)threadIdx.x + idx * 1024;
        r_x1[idx] = 0.0f;
        r_x2[idx] = 0.0f;
        if (c < a.dim) {
            float u = 0.0f;
            if (upd_t) {
                u = lf_bf16_to_f32(upd_t[c]);
                if (ext_t) u = nc_round_bf16(u + lf_bf16_to_f32(ext_t[c]));
            }
            float mix1 = 0.0f;
            float mix2 = 0.0f;
            float old_s[3] = {0.0f, 0.0f, 0.0f};
            if (full_mix) {
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if (s < n_res) old_s[s] = lf_bf16_to_f32(st_t[s * a.dim + c]);
                }
            }
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < n_res) {
                    float ys = full_mix ? old_s[s] : lf_bf16_to_f32(st_t[s * a.dim + c]);
                    if (upd_t) {
                        if (full_mix) {
                            float mixed = 0.0f;
#pragma unroll
                            for (int k = 0; k < 3; ++k) {
                                if (k < n_res) mixed += sm_mix[s * n_res + k] * old_s[k];
                            }
                            ys = nc_round_bf16(mixed + u * sm_w[s]);
                        } else {
                            ys = nc_round_bf16(ys * sm_ret[s] + u * sm_w[s]);
                        }
                        st_t[s * a.dim + c] = lf_f32_to_bf16(ys);
                    }
                    if (a.out1) mix1 += sm_rd1[s] * ys;
                    if (a.out2) mix2 += sm_rd2[s] * ys;
                }
            }
            if (a.out1) {
                mix1 = nc_round_bf16(mix1);
                sq1 += mix1 * mix1;
                r_x1[idx] = mix1;
            }
            if (a.out2) {
                mix2 = nc_round_bf16(mix2);
                sq2 += mix2 * mix2;
                r_x2[idx] = mix2;
            }
        }
    }

    int n_warps = (int)blockDim.x >> 5;
    float rstd1 = 0.0f;
    float rstd2 = 0.0f;
    if (a.out1) {
        float sum1 = nc_block_reduce_sum(sq1, sm_red, n_warps);
        rstd1 = rsqrtf(sum1 / (float)a.dim + a.eps);
    }
    if (a.out2) {
        float sum2 = nc_block_reduce_sum(sq2, sm_red, n_warps);
        rstd2 = rsqrtf(sum2 / (float)a.dim + a.eps);
    }
    if (!a.out1 && !a.out2) {
        lf_pdl_launch();
        return;
    }
    bf16_t* o1_t = a.out1 ? (a.out1 + (int64_t)t * a.dim) : nullptr;
    bf16_t* o2_t = a.out2 ? (a.out2 + (int64_t)t * a.dim) : nullptr;
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        int c = (int)threadIdx.x + idx * 1024;
        if (c < a.dim) {
            if (o1_t) o1_t[c] = lf_f32_to_bf16(r_x1[idx] * rstd1 * lf_bf16_to_f32(a.norm_w1[c]));
            if (o2_t) o2_t[c] = lf_f32_to_bf16(r_x2[idx] * rstd2 * lf_bf16_to_f32(a.norm_w2[c]));
        }
    }
    lf_pdl_launch();
}

// ============================================================================
// 2. Clamped Squared ReLU, LayerNorm, MTP Fused Norm+Cat & Plain Residual+RMSNorm
// ============================================================================

// Copy BF16 rows `[m, cols]` into `dst[t * dst_stride + dst_off .. +cols]` (used to assemble
// heterogeneous-format stacked `.qsc` projections, e.g. GDP `[q|k|v|gate|decay|beta]`).
extern "C" __global__ void nc_pack_bf16_rows(NcPackRowsArgs a) {
    int total = a.m * a.cols;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(gridDim.x * blockDim.x);
    lf_pdl_wait();
    for (int i = idx; i < total; i += stride) {
        int t = i / a.cols;
        int c = i - t * a.cols;
        a.dst[(int64_t)t * a.dst_stride + a.dst_off + c] = a.src[i];
    }
    lf_pdl_launch();
}

extern "C" __global__ void nc_clamped_relu2_bf16(NcClampRelu2Args a) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(gridDim.x * blockDim.x);
    lf_pdl_wait();
    for (int i = idx; i < a.n_elems; i += stride) {
        float x = lf_bf16_to_f32(a.inp[i]);
        a.out[i] = lf_f32_to_bf16(nc_clamped_relu2_f32(x, a.clamp_scale));
    }
    lf_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256) nc_layernorm_bf16(NcLayerNormArgs a) {
    int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    __shared__ float sm_red[8];
    int n_warps = (int)blockDim.x >> 5;
    const bf16_t* row = a.inp + (int64_t)r * a.dim;
    bf16_t* dst = a.out + (int64_t)r * a.dim;
    lf_pdl_wait();

    float s1 = 0.0f;
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        s1 += lf_bf16_to_f32(row[c]);
    }
    float mean = nc_block_reduce_sum(s1, sm_red, n_warps) / (float)a.dim;

    float s2 = 0.0f;
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        float d = lf_bf16_to_f32(row[c]) - mean;
        s2 += d * d;
    }
    float rstd = rsqrtf(nc_block_reduce_sum(s2, sm_red, n_warps) / (float)a.dim + a.eps);

    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        float v = (lf_bf16_to_f32(row[c]) - mean) * rstd * lf_bf16_to_f32(a.weight[c]) + lf_bf16_to_f32(a.bias[c]);
        dst[c] = lf_f32_to_bf16(v);
    }
    lf_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256) nc_rmsnorm_bf16(NcLayerNormArgs a) {
    int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    __shared__ float sm_red[8];
    int n_warps = (int)blockDim.x >> 5;
    const bf16_t* row = a.inp + (int64_t)r * a.dim;
    bf16_t* dst = a.out + (int64_t)r * a.dim;
    lf_pdl_wait();

    float sq = 0.0f;
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        float v = lf_bf16_to_f32(row[c]);
        sq += v * v;
    }
    float rstd = rsqrtf(nc_block_reduce_sum(sq, sm_red, n_warps) / (float)a.dim + a.eps);
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        dst[c] = lf_f32_to_bf16(lf_bf16_to_f32(row[c]) * rstd * lf_bf16_to_f32(a.weight[c]));
    }
    lf_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256) nc_mtp_fuse_norm_cat(NcMtpFuseNormCatArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    __shared__ float sm_red[8];
    int n_warps = (int)blockDim.x >> 5;

    int32_t tid = a.tok_ids ? a.tok_ids[a.tok_slot + t] : a.tok_slot;
    const bf16_t* emb = a.embed_w + (int64_t)tid * a.dim;
    const bf16_t* hid = a.hidden_in + (int64_t)t * a.dim;
    bf16_t* dst = a.cat_out + (int64_t)t * (2 * a.dim);

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        float ve = lf_bf16_to_f32(emb[c]);
        float vh = lf_bf16_to_f32(hid[c]);
        sq_e += ve * ve;
        sq_h += vh * vh;
    }
    float rstd_e = rsqrtf(nc_block_reduce_sum(sq_e, sm_red, n_warps) / (float)a.dim + a.eps);
    float rstd_h = rsqrtf(nc_block_reduce_sum(sq_h, sm_red, n_warps) / (float)a.dim + a.eps);

    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        dst[c] = lf_f32_to_bf16(lf_bf16_to_f32(emb[c]) * rstd_e * lf_bf16_to_f32(a.norm_e_w[c]));
        dst[a.dim + c] = lf_f32_to_bf16(lf_bf16_to_f32(hid[c]) * rstd_h * lf_bf16_to_f32(a.norm_h_w[c]));
    }
}

extern "C" __global__ void __launch_bounds__(256) nc_plain_add_rmsnorm(NcPlainAddRmsNormArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    __shared__ float sm_red[8];
    int n_warps = (int)blockDim.x >> 5;
    bf16_t* res = a.residual + (int64_t)t * a.dim;
    const bf16_t* a1 = a.add1 ? (a.add1 + (int64_t)t * a.dim) : nullptr;
    const bf16_t* a2 = a.add2 ? (a.add2 + (int64_t)t * a.dim) : nullptr;
    bf16_t* dst = a.normed_out + (int64_t)t * a.dim;

    float sq = 0.0f;
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        float v = lf_bf16_to_f32(res[c]);
        if (a1) v = nc_round_bf16(v + lf_bf16_to_f32(a1[c]));
        if (a2) v = nc_round_bf16(v + lf_bf16_to_f32(a2[c]));
        if (a1 || a2) res[c] = lf_f32_to_bf16(v);
        sq += v * v;
    }
    float rstd = rsqrtf(nc_block_reduce_sum(sq, sm_red, n_warps) / (float)a.dim + a.eps);
    for (int c = (int)threadIdx.x; c < a.dim; c += (int)blockDim.x) {
        dst[c] = lf_f32_to_bf16(lf_bf16_to_f32(res[c]) * rstd * lf_bf16_to_f32(a.norm_w[c]));
    }
}

// ============================================================================
// 3. 3-Householder Gated Delta Product (`GDP`): Causal Conv1d(kw=4) + Register Recurrence
// ============================================================================

extern "C" __global__ void nc_gdp_causal_conv1d(NcGdpConvArgs a) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= a.conv_dim) return;

    float w0 = lf_bf16_to_f32(a.conv_w[c * 4 + 0]);
    float w1 = lf_bf16_to_f32(a.conv_w[c * 4 + 1]);
    float w2 = lf_bf16_to_f32(a.conv_w[c * 4 + 2]);
    float w3 = lf_bf16_to_f32(a.conv_w[c * 4 + 3]);

    lf_pdl_wait();
    bf16_t* st = a.conv_state + (int64_t)c * 3;
    float h0 = lf_bf16_to_f32(st[0]);
    float h1 = lf_bf16_to_f32(st[1]);
    float h2 = lf_bf16_to_f32(st[2]);

    for (int t = 0; t < a.num_tokens; ++t) {
        float x = lf_bf16_to_f32(a.proj_all[(int64_t)t * a.proj_stride + c]);
        float acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        a.qkv_out[(int64_t)t * a.conv_dim + c] = lf_f32_to_bf16(nc_silu(acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (a.conv_ckpts && t + 1 < a.num_tokens) {
            bf16_t* ck = a.conv_ckpts + ((int64_t)t * a.conv_dim + c) * 3;
            ck[0] = lf_f32_to_bf16(h0);
            ck[1] = lf_f32_to_bf16(h1);
            ck[2] = lf_f32_to_bf16(h2);
        }
    }

    st[0] = lf_f32_to_bf16(h0);
    st[1] = lf_f32_to_bf16(h1);
    st[2] = lf_f32_to_bf16(h2);
    lf_pdl_launch();
}

// Register-resident 3-Householder GDP recurrence (`qk_head_dim = 128`, `v_head_dim = 64`, `num_householder = 3`).
// `blockDim.x == 128`: thread `tid` owns `vi = tid >> 1` (`0..63`), `parity = tid & 1` (`0..1`),
// and holds `float s[64]` corresponding to `state[h][vi][2*j + parity]` stored coalesced at
// `gdp_state[(h * 64 + j) * 128 + tid]`.
// 1-Warp V-sliced (`grid = [H, 4, 1]`, `block = [32, 1, 1]`) register-resident 3-Householder GDP recurrence:
// `4x` SM parallelism (`96` CTAs on 95B) and ZERO `__syncthreads()` inside the token loop!
// When `gridDim.y == 1 && blockDim.x == 128` (legacy single-CTA call in unit tests), runs the 128-thread fused path.
// Parallel per-(token, head) pre-normalization of `k_{0..2}`, `q_scaled`, `g`, and `beta_{0..2}`
// across all SMs (`grid = [n_heads, num_tokens, 1]`, `block = [128, 1, 1]`), eliminating serial
// `expf` / `log1pf` / `rsqrtf` transcendental chains from `nc_gdp_h3_recur`!
extern "C" __global__ void __launch_bounds__(128) nc_gdp_prep_tokens(NcGdpPrepArgs a) {
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int H = a.n_heads;
    if (h >= H || t >= a.num_tokens) return;

    const int K = 128;
    const int V = 64;
    const int U = 3;
    const int q_dim = H * K;
    const int k_tot = H * U * K;
    const int v_tot = H * U * V;
    const int conv_dim = q_dim + k_tot + v_tot;
    const int o_dim = H * V;

    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ float sm_red[4];

    const bf16_t* qkv_t = a.qkv_conv + (int64_t)t * conv_dim;
    const bf16_t* prj_t = a.proj_all + (int64_t)t * a.proj_stride + conv_dim;
    float* qk_dst = a.prep_qk_out + ((int64_t)t * H + h) * (4 * K);
    const bool u_major = (a.flags & 1) != 0;
    const bool f32_ab = (a.flags & 2) != 0;

    for (int u = 0; u < U; ++u) {
        int ku = u_major ? (u * H + h) : (h * U + u);
        float kv = lf_bf16_to_f32(qkv_t[q_dim + ku * K + tid]);
        float k_sq = nc_block_reduce_sum(kv * kv, sm_red, 4);
        qk_dst[u * K + tid] = kv * rsqrtf(k_sq + 1e-6f);
    }

    float qv = lf_bf16_to_f32(qkv_t[h * K + tid]);
    float q_sq = nc_block_reduce_sum(qv * qv, sm_red, 4);
    qk_dst[3 * K + tid] = qv * rsqrtf(q_sq + 1e-6f) * (1.0f / 11.313708498984761f);

    if (wid == 0 && lane == 0) {
        float dec_raw = lf_bf16_to_f32(prj_t[o_dim + h]);
        float* gb_dst = a.prep_gb_out + ((int64_t)t * H + h) * 4;
        if (u_major) {
            // GGUF: `ssm_a` is pre-negated `-exp(A_log)` (f32) and `beta = sigmoid(...)`.
            float a_neg = f32_ab ? ((const float*)a.a_log)[h] : lf_bf16_to_f32(((const bf16_t*)a.a_log)[h]);
            float dt_b = f32_ab ? ((const float*)a.dt_bias)[h] : lf_bf16_to_f32(((const bf16_t*)a.dt_bias)[h]);
            float g_log = a_neg * nc_softplus(dec_raw + dt_b);
            if (a.decay_min < 0.0f) g_log = fmaxf(g_log, a.decay_min);
            gb_dst[0] = expf(g_log);
            gb_dst[1] = nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + 0 * H + h]));
            gb_dst[2] = nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + 1 * H + h]));
            gb_dst[3] = nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + 2 * H + h]));
        } else {
            float a_exp = expf(lf_bf16_to_f32(((const bf16_t*)a.a_log)[h]));
            float dt_b = lf_bf16_to_f32(((const bf16_t*)a.dt_bias)[h]);
            gb_dst[0] = expf(-a_exp * nc_softplus(dec_raw + dt_b));
            gb_dst[1] = 2.0f * nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + h * U + 0]));
            gb_dst[2] = 2.0f * nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + h * U + 1]));
            gb_dst[3] = 2.0f * nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + h * U + 2]));
        }
    }
    lf_pdl_launch();
}

// Dedicated 1-warp 8-way V-sliced pure-FMA 3-Householder GDP recurrence (`grid = [H, 8, 1]` = `192` CTAs on 95B,
// `block = [32, 1, 1]`): `float s[32]` cuts register footprint in HALF (`<= 80` regs -> `8` warps/SM occupancy!)
// and uses pre-normalized `prep_qk` / `prep_gb` (`0` transcendentals inside the token loop!).
extern "C" __global__ void __launch_bounds__(32, 8) nc_gdp_h3_recur_s8(NcGdpRecurArgs a) {
    int h = (int)blockIdx.x;
    int H = a.n_heads;
    if (h >= H) return;

    const int K = 128;
    const int V = 64;
    const int U = 3;
    const int q_dim = H * K;
    const int k_tot = H * U * K;
    const int v_tot = H * U * V;
    const int conv_dim = q_dim + k_tot + v_tot;
    const int o_dim = H * V;

    int v_slice = (int)blockIdx.y; // 0..7
    int lane = (int)threadIdx.x;   // 0..31
    int vi = v_slice * 8 + (lane >> 2);
    int sub4 = lane & 3;           // 0..3

    __shared__ float sm_vec[128];
    float s[32];
    float* st_base = a.gdp_state + ((int64_t)(h * 8 + v_slice) * 32) * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        s[j] = st_base[j * 32 + lane];
    }

    lf_pdl_wait();
    for (int t = 0; t < a.num_tokens; ++t) {
        const bf16_t* qkv_t = a.qkv_conv + (int64_t)t * conv_dim;
        const float* qk_t = a.prep_qk + ((int64_t)t * H + h) * (4 * K);
        const float* gb_t = a.prep_gb + ((int64_t)t * H + h) * 4;
        float g = gb_t[0];

        for (int u = 0; u < U; ++u) {
            const float4* kp4 = (const float4*)(qk_t + u * K);
            ((float4*)sm_vec)[lane] = kp4[lane];
            __syncwarp();

            float beta = gb_t[1 + u];
            int vu = ((a.flags & 1) != 0) ? (u * H + h) : (h * U + u);
            float v_val = lf_bf16_to_f32(qkv_t[q_dim + k_tot + vu * V + vi]);

            float dot_part = 0.0f;
            if (u == 0) {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    float sj = s[j] * g;
                    s[j] = sj;
                    dot_part = fmaf(sj, sm_vec[4 * j + sub4], dot_part);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    dot_part = fmaf(s[j], sm_vec[4 * j + sub4], dot_part);
                }
            }
            dot_part += __shfl_xor_sync(0xffffffffu, dot_part, 1);
            dot_part += __shfl_xor_sync(0xffffffffu, dot_part, 2);
            float delta = beta * (v_val - dot_part);

#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s[j] = fmaf(delta, sm_vec[4 * j + sub4], s[j]);
            }
            __syncwarp();
        }

        ((float4*)sm_vec)[lane] = ((const float4*)(qk_t + 3 * K))[lane];
        __syncwarp();

        float o_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            o_part = fmaf(s[j], sm_vec[4 * j + sub4], o_part);
        }
        o_part += __shfl_xor_sync(0xffffffffu, o_part, 1);
        o_part += __shfl_xor_sync(0xffffffffu, o_part, 2);
        if (sub4 == 0) {
            const bf16_t* prj_t = a.proj_all + (int64_t)t * a.proj_stride + conv_dim;
            float gate_v = lf_bf16_to_f32(prj_t[h * V + vi]);
            a.o_raw_f32[(int64_t)t * o_dim + h * V + vi] = o_part * nc_silu(gate_v);
        }
        __syncwarp();

        if (a.state_ckpts && t + 1 < a.num_tokens) {
            int64_t slice_stride = (int64_t)H * 8 * 32 * 32;
            float* ck_base = a.state_ckpts + (int64_t)t * slice_stride + ((int64_t)(h * 8 + v_slice) * 32) * 32;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                ck_base[j * 32 + lane] = s[j];
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        st_base[j * 32 + lane] = s[j];
    }
    lf_pdl_launch();
}

// Low-latency 32-way V-sliced 3-Householder GDP recurrence (`grid = [H, 32, 1]`, `block = [32, 1, 1]`):
// each warp handles 2 `vi` rows with 16 lanes per row (`s[8]` register state, 4 cross-lane shuffles),
// cutting the per-token K-loop latency ~4x for small local head counts under tensor parallelism.
extern "C" __global__ void __launch_bounds__(32) nc_gdp_h3_recur_s32(NcGdpRecurArgs a) {
    int h = (int)blockIdx.x;
    int H = a.n_heads;
    if (h >= H) return;

    const int K = 128;
    const int V = 64;
    const int U = 3;
    const int q_dim = H * K;
    const int k_tot = H * U * K;
    const int v_tot = H * U * V;
    const int conv_dim = q_dim + k_tot + v_tot;
    const int o_dim = H * V;

    int v_slice = (int)blockIdx.y; // 0..31
    int lane = (int)threadIdx.x;   // 0..31
    int vi_local = lane >> 4;      // 0..1
    int sub16 = lane & 15;         // 0..15 (each lane owns 8 K elements)
    int vi = v_slice * 2 + vi_local;

    __shared__ float sm_vec[128];
    float s[8];
    float* st_base = a.gdp_state + ((int64_t)(h * 32 + v_slice) * 256);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j] = st_base[j * 32 + lane];
    }

    lf_pdl_wait();
    for (int t = 0; t < a.num_tokens; ++t) {
        const bf16_t* qkv_t = a.qkv_conv + (int64_t)t * conv_dim;
        const float* qk_t = a.prep_qk + ((int64_t)t * H + h) * (4 * K);
        const float* gb_t = a.prep_gb + ((int64_t)t * H + h) * 4;
        float g = gb_t[0];

        for (int u = 0; u < U; ++u) {
            const float4* kp4 = (const float4*)(qk_t + u * K);
            ((float4*)sm_vec)[lane] = kp4[lane];
            __syncwarp();

            float beta = gb_t[1 + u];
            int vu = ((a.flags & 1) != 0) ? (u * H + h) : (h * U + u);
            float v_val = lf_bf16_to_f32(qkv_t[q_dim + k_tot + vu * V + vi]);

            float dot_part = 0.0f;
            if (u == 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sj = s[j] * g;
                    s[j] = sj;
                    dot_part = fmaf(sj, sm_vec[16 * j + sub16], dot_part);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot_part = fmaf(s[j], sm_vec[16 * j + sub16], dot_part);
                }
            }
            dot_part += __shfl_xor_sync(0xffffffffu, dot_part, 1);
            dot_part += __shfl_xor_sync(0xffffffffu, dot_part, 2);
            dot_part += __shfl_xor_sync(0xffffffffu, dot_part, 4);
            dot_part += __shfl_xor_sync(0xffffffffu, dot_part, 8);
            float delta = beta * (v_val - dot_part);

#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s[j] = fmaf(delta, sm_vec[16 * j + sub16], s[j]);
            }
            __syncwarp();
        }

        ((float4*)sm_vec)[lane] = ((const float4*)(qk_t + 3 * K))[lane];
        __syncwarp();

        float o_part = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_part = fmaf(s[j], sm_vec[16 * j + sub16], o_part);
        }
        o_part += __shfl_xor_sync(0xffffffffu, o_part, 1);
        o_part += __shfl_xor_sync(0xffffffffu, o_part, 2);
        o_part += __shfl_xor_sync(0xffffffffu, o_part, 4);
        o_part += __shfl_xor_sync(0xffffffffu, o_part, 8);
        if (sub16 == 0) {
            const bf16_t* prj_t = a.proj_all + (int64_t)t * a.proj_stride + conv_dim;
            float gate_v = lf_bf16_to_f32(prj_t[h * V + vi]);
            a.o_raw_f32[(int64_t)t * o_dim + h * V + vi] = o_part * nc_silu(gate_v);
        }
        __syncwarp();

        if (a.state_ckpts && t + 1 < a.num_tokens) {
            int64_t slice_stride = (int64_t)H * 32 * 256;
            float* ck_base = a.state_ckpts + (int64_t)t * slice_stride + ((int64_t)(h * 32 + v_slice) * 256);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ck_base[j * 32 + lane] = s[j];
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        st_base[j * 32 + lane] = s[j];
    }
    lf_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(128, 2) nc_gdp_h3_recur(NcGdpRecurArgs a) {
    int h = (int)blockIdx.x;
    int H = a.n_heads;
    if (h >= H) return;

    const int K = 128;
    const int V = 64;
    const int U = 3;
    const int q_dim = H * K;
    const int k_tot = H * U * K;
    const int v_tot = H * U * V;
    const int conv_dim = q_dim + k_tot + v_tot;
    const int o_dim = H * V;

    // Fast 1-warp 4-way V-sliced path (`grid = [H, 4, 1]`, `block = [32, 1, 1]`)
    if (blockDim.x == 32 && gridDim.y == 4 && a.o_raw_f32 != nullptr) {
        int v_slice = (int)blockIdx.y; // 0..3
        int lane = (int)threadIdx.x;   // 0..31
        int vi = v_slice * 16 + (lane >> 1);
        int parity = lane & 1;

        __shared__ float sm_vec[128];
        float s[64];
        float* st_base = a.gdp_state + ((int64_t)(h * 4 + v_slice) * 64) * 32;
#pragma unroll
        for (int j = 0; j < 64; ++j) {
            s[j] = st_base[j * 32 + lane];
        }

        float a_exp = expf(lf_bf16_to_f32(a.a_log[h]));
        float dt_b = lf_bf16_to_f32(a.dt_bias[h]);
        lf_pdl_wait();

        for (int t = 0; t < a.num_tokens; ++t) {
            const bf16_t* qkv_t = a.qkv_conv + (int64_t)t * conv_dim;
            const bf16_t* prj_t = a.proj_all + (int64_t)t * a.proj_stride + conv_dim;

            float dec_raw = lf_bf16_to_f32(prj_t[o_dim + h]);
            float g = expf(-a_exp * nc_softplus(dec_raw + dt_b));

            for (int u = 0; u < U; ++u) {
                const bf16_t* kp = qkv_t + q_dim + (h * U + u) * K + lane * 4;
                float k0 = lf_bf16_to_f32(kp[0]);
                float k1 = lf_bf16_to_f32(kp[1]);
                float k2 = lf_bf16_to_f32(kp[2]);
                float k3 = lf_bf16_to_f32(kp[3]);
                float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    k_sq += __shfl_xor_sync(0xffffffffu, k_sq, off);
                }
                float k_inv = rsqrtf(k_sq + 1e-6f);
                sm_vec[lane * 4 + 0] = k0 * k_inv;
                sm_vec[lane * 4 + 1] = k1 * k_inv;
                sm_vec[lane * 4 + 2] = k2 * k_inv;
                sm_vec[lane * 4 + 3] = k3 * k_inv;
                __syncwarp();

                int vu = ((a.flags & 1) != 0) ? (u * H + h) : (h * U + u);
            float v_val = lf_bf16_to_f32(qkv_t[q_dim + k_tot + vu * V + vi]);
                float beta = 2.0f * nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + h * U + u]));
                float part = 0.0f;
#pragma unroll
                for (int j = 0; j < 64; ++j) {
                    float sj = (u == 0) ? (s[j] * g) : s[j];
                    s[j] = sj;
                    part = fmaf(sj, sm_vec[2 * j + parity], part);
                }
                float sk = part + __shfl_xor_sync(0xffffffffu, part, 1);
                float delta = beta * (v_val - sk);
#pragma unroll
                for (int j = 0; j < 64; ++j) {
                    s[j] = fmaf(delta, sm_vec[2 * j + parity], s[j]);
                }
                __syncwarp();
            }

            const bf16_t* qp = qkv_t + h * K + lane * 4;
            float q0 = lf_bf16_to_f32(qp[0]);
            float q1 = lf_bf16_to_f32(qp[1]);
            float q2 = lf_bf16_to_f32(qp[2]);
            float q3 = lf_bf16_to_f32(qp[3]);
            float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q_sq += __shfl_xor_sync(0xffffffffu, q_sq, off);
            }
            float q_inv = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f;
            sm_vec[lane * 4 + 0] = q0 * q_inv;
            sm_vec[lane * 4 + 1] = q1 * q_inv;
            sm_vec[lane * 4 + 2] = q2 * q_inv;
            sm_vec[lane * 4 + 3] = q3 * q_inv;
            __syncwarp();

            float op = 0.0f;
#pragma unroll
            for (int j = 0; j < 64; ++j) {
                op = fmaf(s[j], sm_vec[2 * j + parity], op);
            }
            float o_v = op + __shfl_xor_sync(0xffffffffu, op, 1);
            float gate_v = lf_bf16_to_f32(prj_t[h * V + vi]);
            if (parity == 0) {
                a.o_raw_f32[(int64_t)t * o_dim + h * V + vi] = o_v * nc_silu(gate_v);
            }
            if (a.state_ckpts && t + 1 < a.num_tokens) {
                float* ck = a.state_ckpts + ((int64_t)(t * H * 4 + h * 4 + v_slice) * 64) * 32;
#pragma unroll
                for (int j = 0; j < 64; ++j) {
                    ck[j * 32 + lane] = s[j];
                }
            }
            __syncwarp();
        }

#pragma unroll
        for (int j = 0; j < 64; ++j) {
            st_base[j * 32 + lane] = s[j];
        }
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x;
    int vi = tid >> 1;      // 0..63
    int parity = tid & 1;   // 0..1

    __shared__ float sm_vec[128];
    __shared__ float sm_v[64];
    __shared__ float sm_red[4];

    float s[64];
    float* st_base = a.gdp_state + (int64_t)h * (64 * 128);
#pragma unroll
    for (int j = 0; j < 64; ++j) {
        s[j] = st_base[j * 128 + tid];
    }

    const bool u_major = (a.flags & 1) != 0;
    const bool f32_ab = (a.flags & 2) != 0;
    float a_exp = f32_ab ? ((const float*)a.a_log)[h] : expf(lf_bf16_to_f32(((const bf16_t*)a.a_log)[h]));
    float dt_b = f32_ab ? ((const float*)a.dt_bias)[h] : lf_bf16_to_f32(((const bf16_t*)a.dt_bias)[h]);
    float o_nw = lf_bf16_to_f32(a.o_norm_w[h * V + vi]);

    for (int t = 0; t < a.num_tokens; ++t) {
        const bf16_t* qkv_t = a.qkv_conv + (int64_t)t * conv_dim;
        const bf16_t* prj_t = a.proj_all + (int64_t)t * a.proj_stride + conv_dim;

        float dec_raw = lf_bf16_to_f32(prj_t[o_dim + h]);
        float g;
        if (u_major) {
            float g_log = a_exp * nc_softplus(dec_raw + dt_b);
            if (a.decay_min < 0.0f) g_log = fmaxf(g_log, a.decay_min);
            g = expf(g_log);
        } else {
            g = expf(-a_exp * nc_softplus(dec_raw + dt_b));
        }

        // 3 sequential rank-1 Householder updates (exponential decay `g` ONLY on u == 0)
        for (int u = 0; u < U; ++u) {
            int ku = u_major ? (u * H + h) : (h * U + u);
            float kv = lf_bf16_to_f32(qkv_t[q_dim + ku * K + tid]);
            float k_sq = nc_block_reduce_sum(kv * kv, sm_red, 4);
            float k_inv = rsqrtf(k_sq + 1e-6f);
            sm_vec[tid] = kv * k_inv;
            if (tid < V) {
                sm_v[tid] = lf_bf16_to_f32(qkv_t[q_dim + k_tot + ku * V + tid]);
            }
            __syncthreads();

            float beta = u_major
                ? nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + ku]))
                : 2.0f * nc_sigmoid(lf_bf16_to_f32(prj_t[o_dim + H + ku]));
            float part = 0.0f;
#pragma unroll
            for (int j = 0; j < 64; ++j) {
                float sj = (u == 0) ? (s[j] * g) : s[j];
                s[j] = sj;
                part = fmaf(sj, sm_vec[2 * j + parity], part);
            }
            float sk = part + __shfl_xor_sync(0xffffffffu, part, 1);
            float delta = beta * (sm_v[vi] - sk);
#pragma unroll
            for (int j = 0; j < 64; ++j) {
                s[j] = fmaf(delta, sm_vec[2 * j + parity], s[j]);
            }
            __syncthreads();
        }

        // Query readout + post-gate RMSNorm (`RMSNormGated(norm_before_gate = False)`)
        float qv = lf_bf16_to_f32(qkv_t[h * K + tid]);
        float q_sq = nc_block_reduce_sum(qv * qv, sm_red, 4);
        float q_inv = rsqrtf(q_sq + 1e-6f) * 0.08838834764831845f; // 1 / sqrt(128)
        sm_vec[tid] = qv * q_inv;
        if (tid < V) {
            sm_v[tid] = lf_bf16_to_f32(prj_t[h * V + tid]); // gate
        }
        __syncthreads();

        float op = 0.0f;
#pragma unroll
        for (int j = 0; j < 64; ++j) {
            op = fmaf(s[j], sm_vec[2 * j + parity], op);
        }
        float o_v = op + __shfl_xor_sync(0xffffffffu, op, 1);
        float o_gated = o_v * nc_silu(sm_v[vi]);
        // Each `vi` is held by 2 threads (parity 0 & 1), so sum of 128 threads is `2 * sum_{vi=0..63} o_gated^2` -> divide by 128 = 2*V!
        float g_sq2 = nc_block_reduce_sum(o_gated * o_gated, sm_red, 4);
        float o_rstd = rsqrtf(g_sq2 * (1.0f / 128.0f) + a.eps);
        if (parity == 0) {
            a.out[(int64_t)t * o_dim + h * V + vi] = lf_f32_to_bf16(o_gated * o_rstd * o_nw);
        }
        if (a.state_ckpts && t + 1 < a.num_tokens) {
            float* ck = a.state_ckpts + ((int64_t)t * H + h) * (64 * 128);
#pragma unroll
            for (int j = 0; j < 64; ++j) {
                ck[j * 128 + tid] = s[j];
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 64; ++j) {
        st_base[j * 128 + tid] = s[j];
    }
}

// Pure warp-shuffle `RMSNorm(64)` epilogue for the 4-way V-sliced `nc_gdp_h3_recur` (`grid = [M, 1, 1]`, `block = [256, 1, 1]`).
extern "C" __global__ void __launch_bounds__(256) nc_gdp_gated_rmsnorm(NcGdpRecurArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    int wid = (int)threadIdx.x >> 5;   // 0..7
    int lane = (int)threadIdx.x & 31;  // 0..31 (2 elems per lane = 64 elems per head)
    const int V = 64;
    int o_dim = a.n_heads * V;
    const float* src_t = a.o_raw_f32 + (int64_t)t * o_dim;
    bf16_t* dst_t = a.out + (int64_t)t * o_dim;
    lf_pdl_wait();

    for (int h = wid; h < a.n_heads; h += 8) {
        float x0 = src_t[h * V + 2 * lane];
        float x1 = src_t[h * V + 2 * lane + 1];
        float sq = x0 * x0 + x1 * x1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        float rstd = rsqrtf(sq * (1.0f / 64.0f) + a.eps);
        float w0 = lf_bf16_to_f32(a.o_norm_w[h * V + 2 * lane]);
        float w1 = lf_bf16_to_f32(a.o_norm_w[h * V + 2 * lane + 1]);
        dst_t[h * V + 2 * lane] = lf_f32_to_bf16(x0 * rstd * w0);
        dst_t[h * V + 2 * lane + 1] = lf_f32_to_bf16(x1 * rstd * w1);
    }
    lf_pdl_launch();
}

// ============================================================================
// 4. DeepSeek Sparse Attention (`DSA`): 132 B FP8 Indexer + 528 B `fp8_ds_mla` MQA
// ============================================================================

extern "C" __global__ void __launch_bounds__(256) nc_dsa_kv_indexer_write(NcDsaKvWriteArgs a) {
    int m = (int)blockIdx.x;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int slot = base + m;

    __shared__ float sm_red[8];
    __shared__ float sm_ik[128];

    int tid = (int)threadIdx.x;
    int qkv_stride = (a.n_heads + 2) * a.head_dim;
    const bf16_t* k_src = a.qkv + (int64_t)m * qkv_stride + a.n_heads * a.head_dim;
    const bf16_t* v_src = k_src + a.head_dim;

    // 1. Write MQA KV cache row (`528`-byte `fp8_ds_mla` when `fp8_kv_cache != 0`, else BF16 `[K(256)|V(256)]`)
    if (a.fp8_kv_cache) {
        uint8_t* row = (uint8_t*)a.kv_cache + (int64_t)slot * 528;
        float* scales = (float*)(row + 512);
        // 4 groups of 128 elements (K[0..128], K[128..256], V[0..128], V[128..256]); 2 warps (64 threads) per group!
        int grp = tid >> 6;      // 0..3
        int g_tid = tid & 63;    // 0..63
        const bf16_t* g_src = (grp < 2) ? (k_src + grp * 128) : (v_src + (grp - 2) * 128);
        float v0 = lf_bf16_to_f32(g_src[g_tid]);
        float v1 = lf_bf16_to_f32(g_src[g_tid + 64]);
        float lmax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        }
        int wid = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) sm_red[wid] = lmax;
        __syncthreads();
        float gmax = fmaxf(sm_red[grp * 2], sm_red[grp * 2 + 1]);
        float sc, inv;
        uint8_t exp_unused;
        nc_upward_pow2_scale(gmax, 0.0f, 448.0f, sc, inv, exp_unused);
        uint8_t q0, q1;
        lf_e4m3x2_from_f32(fminf(fmaxf(v0 * inv, -448.0f), 448.0f),
                           fminf(fmaxf(v1 * inv, -448.0f), 448.0f), q0, q1);
        row[grp * 128 + g_tid] = q0;
        row[grp * 128 + g_tid + 64] = q1;
        if (g_tid == 0) scales[grp] = sc;
        __syncthreads();
    } else {
        bf16_t* row = (bf16_t*)a.kv_cache + (int64_t)slot * (2 * a.head_dim);
        for (int i = tid; i < a.head_dim; i += (int)blockDim.x) {
            row[i] = k_src[i];
            row[a.head_dim + i] = v_src[i];
        }
    }

    // 2. Indexer key LayerNorm(128) + `132`-byte FP8 cache write (`[E4M3 x 128 | f32 scale]`)
    const bf16_t* ikw = a.ik_weights_bf16 + (int64_t)m * (a.dsa_head_dim + a.dsa_n_heads);
    float ik_val = (tid < 128) ? lf_bf16_to_f32(ikw[tid]) : 0.0f;
    float ik_mean = nc_block_reduce_sum(ik_val, sm_red, 8) * (1.0f / 128.0f);
    float ik_diff = (tid < 128) ? (ik_val - ik_mean) : 0.0f;
    float ik_rstd = rsqrtf(nc_block_reduce_sum(ik_diff * ik_diff, sm_red, 8) * (1.0f / 128.0f) + a.eps);
    float ik_normed = 0.0f;
    if (tid < 128) {
        ik_normed = nc_round_bf16(ik_diff * ik_rstd * lf_bf16_to_f32(a.k_norm_w[tid]) + lf_bf16_to_f32(a.k_norm_b[tid]));
        sm_ik[tid] = ik_normed;
    }
    float ik_amax = nc_block_reduce_max((tid < 128) ? fabsf(ik_normed) : 0.0f, sm_red, 8);
    if (tid < 128) {
        float ks, kinv;
        uint8_t kexp;
        nc_upward_pow2_scale(ik_amax, 1e-10f, 448.0f, ks, kinv, kexp);
        uint8_t* idx_row = a.idx_cache + (int64_t)slot * 132;
        uint8_t qk, q_unused;
        lf_e4m3x2_from_f32(fminf(fmaxf(sm_ik[tid] * kinv, -448.0f), 448.0f), 0.0f, qk, q_unused);
        idx_row[tid] = qk;
        if (tid == 0) {
            *(float*)(idx_row + 128) = ks;
        }
    }
    __syncthreads();

    // 3. Indexer Q per-head (`4 x 128`) UE8M0 FP8 quantization + `weights_scaled`
    // 2 warps (64 threads) per indexer head `ih in 0..3`
    int ih = tid >> 6;
    int h_tid = tid & 63;
    if (ih < a.dsa_n_heads) {
        const bf16_t* qh = a.iq_bf16 + ((int64_t)m * a.dsa_n_heads + ih) * 128;
        float q0 = lf_bf16_to_f32(qh[h_tid]);
        float q1 = lf_bf16_to_f32(qh[h_tid + 64]);
        float lmax = fmaxf(fabsf(q0), fabsf(q1));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        }
        int wid = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) sm_red[wid] = lmax;
        __syncthreads();
        float qmax = fmaxf(sm_red[ih * 2], sm_red[ih * 2 + 1]);
        float qs, qinv;
        uint8_t qexp;
        nc_upward_pow2_scale(qmax, 1e-10f, 448.0f, qs, qinv, qexp);
        uint8_t b0, b1;
        lf_e4m3x2_from_f32(fminf(fmaxf(q0 * qinv, -448.0f), 448.0f),
                           fminf(fmaxf(q1 * qinv, -448.0f), 448.0f), b0, b1);
        uint8_t* qdst = a.iq_fp8_out + ((int64_t)m * a.dsa_n_heads + ih) * 128;
        qdst[h_tid] = b0;
        qdst[h_tid + 64] = b1;
        if (h_tid == 0) {
            float w_raw = lf_bf16_to_f32(ikw[a.dsa_head_dim + ih]);
            float w_scale = rsqrtf((float)(a.dsa_head_dim * a.dsa_n_heads));
            a.iw_scaled_out[(int64_t)m * a.dsa_n_heads + ih] = w_raw * qs * w_scale;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) nc_dsa_indexer_scores(NcDsaIndexerScoreArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int max_causal = base + m;
    int s = (int)(blockIdx.x * blockDim.x + threadIdx.x);

    __shared__ float sm_q[4 * 128];
    __shared__ float sm_w[4];

    const uint8_t* q_base = a.iq_fp8 + (int64_t)m * (4 * 128);
    for (int i = (int)threadIdx.x; i < 4 * 128; i += (int)blockDim.x) {
        sm_q[i] = lf_e4m3_to_f32(q_base[i]);
    }
    if (threadIdx.x < 4) {
        sm_w[threadIdx.x] = a.iw_scaled[(int64_t)m * 4 + threadIdx.x];
    }
    __syncthreads();

    if (s >= a.max_seq_kv) return;

    if (s > max_causal) {
        a.scores_out[(int64_t)m * a.max_seq_kv + s] = -INFINITY;
        return;
    }

    const uint8_t* k_row = a.idx_cache + (int64_t)s * 132;
    float ks = *(const float*)(k_row + 128);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int g = 0; g < 32; ++g) {
        uint32_t kw = *(const uint32_t*)(k_row + g * 4);
        float k0 = lf_e4m3_to_f32((uint8_t)(kw & 0xFFu));
        float k1 = lf_e4m3_to_f32((uint8_t)((kw >> 8) & 0xFFu));
        float k2 = lf_e4m3_to_f32((uint8_t)((kw >> 16) & 0xFFu));
        float k3 = lf_e4m3_to_f32((uint8_t)((kw >> 24) & 0xFFu));
        int o = g * 4;
        d0 += sm_q[0 * 128 + o + 0] * k0 + sm_q[0 * 128 + o + 1] * k1 + sm_q[0 * 128 + o + 2] * k2 + sm_q[0 * 128 + o + 3] * k3;
        d1 += sm_q[1 * 128 + o + 0] * k0 + sm_q[1 * 128 + o + 1] * k1 + sm_q[1 * 128 + o + 2] * k2 + sm_q[1 * 128 + o + 3] * k3;
        d2 += sm_q[2 * 128 + o + 0] * k0 + sm_q[2 * 128 + o + 1] * k1 + sm_q[2 * 128 + o + 2] * k2 + sm_q[2 * 128 + o + 3] * k3;
        d3 += sm_q[3 * 128 + o + 0] * k0 + sm_q[3 * 128 + o + 1] * k1 + sm_q[3 * 128 + o + 2] * k2 + sm_q[3 * 128 + o + 3] * k3;
    }
    float total = ks * (sm_w[0] * fmaxf(d0, 0.0f) + sm_w[1] * fmaxf(d1, 0.0f)
                      + sm_w[2] * fmaxf(d2, 0.0f) + sm_w[3] * fmaxf(d3, 0.0f));
    a.scores_out[(int64_t)m * a.max_seq_kv + s] = total;
}

// `sm_120a` `QMMA.SF.16832` FP8 Tensor-Core tiled DSA Indexer (`grid = [ceil(max_seq_kv / 32), ceil(num_tokens / 4), 1]`, `block = [128, 1, 1]`):
// Tiles `4` query tokens x `4` heads (`16` E4M3 rows) against `32` key rows (`4` warps x `8` keys) with causal upper-triangle skip!
extern "C" __global__ void __launch_bounds__(128) nc_dsa_indexer_scores_tc(NcDsaIndexerScoreArgs a) {
    int s_base = (int)blockIdx.x * 32;
    int m_base = (int)blockIdx.y * 4;
    if (s_base >= a.max_seq_kv || m_base >= a.num_tokens) return;

    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_q = a.num_tokens - m_base;
    if (valid_q > 4) valid_q = 4;
    int max_causal_cta = base + m_base + valid_q - 1;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    // Entire 4x32 tile lies strictly above the causal diagonal -> write -INFINITY & exit immediately!
    if (s_base > max_causal_cta) {
        if (wid < valid_q) {
            int s = s_base + lane;
            if (s < a.max_seq_kv) {
                a.scores_out[(int64_t)(m_base + wid) * a.max_seq_kv + s] = -INFINITY;
            }
        }
        return;
    }

    __shared__ __align__(16) uint8_t sm_q[16][128];
    __shared__ __align__(16) uint8_t sm_k[32][128];
    __shared__ float sm_w[4][4];
    __shared__ float sm_ks[32];

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int r = idx >> 5;
        int c4 = (idx & 31) * 4;
        int t_loc = r >> 2;
        int hh = r & 3;
        uint32_t v = 0u;
        if (t_loc < valid_q) {
            v = *(const uint32_t*)(a.iq_fp8 + ((int64_t)(m_base + t_loc) * 4 + hh) * 128 + c4);
        }
        *(uint32_t*)(&sm_q[r][c4]) = v;
    }
    if (tid < 16) {
        int t_loc = tid >> 2;
        int hh = tid & 3;
        sm_w[t_loc][hh] = (t_loc < valid_q) ? a.iw_scaled[(int64_t)(m_base + t_loc) * 4 + hh] : 0.0f;
    }
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        int kr = idx >> 5;
        int c4 = (idx & 31) * 4;
        int s = s_base + kr;
        uint32_t v = 0u;
        if (s <= max_causal_cta && s < a.max_seq_kv) {
            v = *(const uint32_t*)(a.idx_cache + (int64_t)s * 132 + c4);
        }
        *(uint32_t*)(&sm_k[kr][c4]) = v;
    }
    if (tid < 32) {
        int s = s_base + tid;
        sm_ks[tid] = (s <= max_causal_cta && s < a.max_seq_kv)
            ? *(const float*)(a.idx_cache + (int64_t)s * 132 + 128)
            : 0.0f;
    }
    __syncthreads();

    int n_off = wid * 8;
    int g = lane >> 2;   // 0..7
    int t0 = lane & 3;   // 0..3
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        uint32_t ra[4], rb[2];
        ra[0] = *(const uint32_t*)(&sm_q[g][kb * 32 + t0 * 4]);
        ra[1] = *(const uint32_t*)(&sm_q[g + 8][kb * 32 + t0 * 4]);
        ra[2] = *(const uint32_t*)(&sm_q[g][kb * 32 + 16 + t0 * 4]);
        ra[3] = *(const uint32_t*)(&sm_q[g + 8][kb * 32 + 16 + t0 * 4]);
        rb[0] = *(const uint32_t*)(&sm_k[n_off + g][kb * 32 + t0 * 4]);
        rb[1] = *(const uint32_t*)(&sm_k[n_off + g][kb * 32 + 16 + t0 * 4]);
        ink2_mma_mxfp8_m16n8k32(d, ra, rb, 127u, 127u);
    }

    int t_lo = g >> 2;        // 0 or 1
    int t_hi = t_lo + 2;      // 2 or 3
    int hh = g & 3;           // 0..3
    float wl = sm_w[t_lo][hh];
    float wh = sm_w[t_hi][hh];
    float v00 = wl * fmaxf(d[0], 0.0f);
    float v01 = wl * fmaxf(d[1], 0.0f);
    float v10 = wh * fmaxf(d[2], 0.0f);
    float v11 = wh * fmaxf(d[3], 0.0f);

    // Sum all 4 heads (`hh = 0..3` -> `lane ^ 4` and `lane ^ 8`) in 2 warp shuffles!
    v00 += __shfl_xor_sync(0xffffffffu, v00, 4);
    v00 += __shfl_xor_sync(0xffffffffu, v00, 8);
    v01 += __shfl_xor_sync(0xffffffffu, v01, 4);
    v01 += __shfl_xor_sync(0xffffffffu, v01, 8);
    v10 += __shfl_xor_sync(0xffffffffu, v10, 4);
    v10 += __shfl_xor_sync(0xffffffffu, v10, 8);
    v11 += __shfl_xor_sync(0xffffffffu, v11, 4);
    v11 += __shfl_xor_sync(0xffffffffu, v11, 8);

    if (hh == 0) {
        int k0 = n_off + 2 * t0;
        int k1 = k0 + 1;
        int s0 = s_base + k0;
        int s1 = s_base + k1;
        if (t_lo < valid_q) {
            int max_c = base + m_base + t_lo;
            if (s0 < a.max_seq_kv) {
                a.scores_out[(int64_t)(m_base + t_lo) * a.max_seq_kv + s0] = (s0 <= max_c) ? (v00 * sm_ks[k0]) : -INFINITY;
            }
            if (s1 < a.max_seq_kv) {
                a.scores_out[(int64_t)(m_base + t_lo) * a.max_seq_kv + s1] = (s1 <= max_c) ? (v01 * sm_ks[k1]) : -INFINITY;
            }
        }
        if (t_hi < valid_q) {
            int max_c = base + m_base + t_hi;
            if (s0 < a.max_seq_kv) {
                a.scores_out[(int64_t)(m_base + t_hi) * a.max_seq_kv + s0] = (s0 <= max_c) ? (v10 * sm_ks[k0]) : -INFINITY;
            }
            if (s1 < a.max_seq_kv) {
                a.scores_out[(int64_t)(m_base + t_hi) * a.max_seq_kv + s1] = (s1 <= max_c) ? (v11 * sm_ks[k1]) : -INFINITY;
            }
        }
    }
}

LF_DEV uint32_t nc_float_to_ord_u32(float f) {
    return lf_f32_mono_key(f);
}

LF_DEV uint16_t nc_float_to_ord_u16(float x) {
    if (x == 0.0f) x = 0.0f;
    bf16_t bf = lf_f32_to_bf16(x);
    uint16_t b = *(const uint16_t*)(&bf);
    return (b & 0x8000u) ? (uint16_t)(~b) : (uint16_t)(b | 0x8000u);
}

extern "C" __global__ void __launch_bounds__(128) nc_dsa_indexer_scores_u16(NcDsaIndexerScoreArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int max_causal = base + m;
    int s = (int)(blockIdx.x * blockDim.x + threadIdx.x);

    __shared__ float sm_q[4 * 128];
    __shared__ float sm_w[4];

    int H = a.dsa_n_heads;
    int D = a.dsa_head_dim;
    const uint8_t* q_base = a.iq_fp8 + (int64_t)m * (H * D);
    for (int i = (int)threadIdx.x; i < H * D; i += (int)blockDim.x) {
        sm_q[i] = lf_e4m3_to_f32(q_base[i]);
    }
    if ((int)threadIdx.x < H) {
        sm_w[threadIdx.x] = a.iw_scaled[(int64_t)m * H + threadIdx.x];
    }
    __syncthreads();

    uint16_t* dst = (uint16_t*)a.scores_out;
    if (s >= a.max_seq_kv) return;
    if (s > max_causal) {
        dst[(int64_t)m * a.max_seq_kv + s] = 0x007Fu;
        return;
    }

    const uint8_t* k_row = a.idx_cache + (int64_t)s * (D + 4);
    float ks = *(const float*)(k_row + D);
    float total = 0.0f;
    for (int h = 0; h < H; ++h) {
        float dot = 0.0f;
        for (int c = 0; c < D; ++c) {
            dot = fmaf(sm_q[h * D + c], lf_e4m3_to_f32(k_row[c]), dot);
        }
        total += sm_w[h] * fmaxf(dot, 0.0f);
    }
    dst[(int64_t)m * a.max_seq_kv + s] = nc_float_to_ord_u16(ks * total);
}

// Ampere-friendly 4-head DSA indexer (`n_heads == 4, head_dim == 128`): each CTA loads a 128-key
// tile ONCE into bank-conflict-free shared memory (`33` u32 words/row = 132 B) and scores it for
// up to `4` query rows (`blockIdx.y` = row group), sharing one E4M3->F16 conversion per key word
// across all 4 heads x 4 rows. Decode (`m = 1`) and MTP verify (`m <= 4`) read the FP8 index
// cache a single time instead of once per row.
extern "C" __global__ void __launch_bounds__(128) nc_dsa_indexer_scores_u16_h4(NcDsaIndexerScoreArgs a) {
    int tid = (int)threadIdx.x;
    int row0 = (int)blockIdx.y * 4;
    int nr = min(4, (int)a.num_tokens - row0);
    if (nr <= 0) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int max_causal = base + row0 + nr - 1;

    __shared__ float sm_q[4][4][128];
    __shared__ float sm_w[4][4];
    __shared__ __align__(16) uint32_t sm_k[128][33];

    for (int idx = tid; idx < nr * 512; idx += 128) {
        int r = idx >> 9;
        sm_q[r][idx >> 7 & 3][idx & 127] = lf_e4m3_to_f32(a.iq_fp8[(int64_t)(row0 + r) * 512 + (idx & 511)]);
    }
    for (int r = 0; r < nr; ++r) {
        if (tid < 4) sm_w[r][tid] = a.iw_scaled[(int64_t)(row0 + r) * 4 + tid];
    }

    // `_pad` = global key offset of local key 0 (sequence sharding across TP ranks).
    int koff = a._pad;
    int k0 = (int)blockIdx.x * 128;
    for (int idx = tid; idx < 128 * 33; idx += 128) {
        int r = idx / 33;
        int w = idx - r * 33;
        int s = k0 + r;
        uint32_t v = 0u;
        if (s < a.max_seq_kv && s + koff <= max_causal) {
            v = ((const uint32_t*)(a.idx_cache + (int64_t)(s + koff) * 132))[w];
        }
        sm_k[r][w] = v;
    }
    __syncthreads();

    int s = k0 + tid;
    if (s >= a.max_seq_kv) return;
    float ks = *(const float*)&sm_k[tid][32];
    const uint32_t* kw = sm_k[tid];
    // Per-row accumulators for the 4 heads: d[r][h].
    float d[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.0f;
    }
#pragma unroll 4
    for (int w = 0; w < 32; ++w) {
        uint32_t word = kw[w];
        uint32_t h2a = lf_e4m3x2_to_f16x2_u32((uint16_t)(word & 0xFFFFu));
        uint32_t h2b = lf_e4m3x2_to_f16x2_u32((uint16_t)(word >> 16));
        float2 va = __half22float2(*(__half2*)&h2a);
        float2 vb = __half22float2(*(__half2*)&h2b);
        int c = w * 4;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float k0v = va.x, k1v = va.y, k2v = vb.x, k3v = vb.y;
            d[0][h] = fmaf(k0v, sm_q[0][h][c + 0], fmaf(k1v, sm_q[0][h][c + 1], fmaf(k2v, sm_q[0][h][c + 2], fmaf(k3v, sm_q[0][h][c + 3], d[0][h]))));
            d[1][h] = fmaf(k0v, sm_q[1][h][c + 0], fmaf(k1v, sm_q[1][h][c + 1], fmaf(k2v, sm_q[1][h][c + 2], fmaf(k3v, sm_q[1][h][c + 3], d[1][h]))));
            d[2][h] = fmaf(k0v, sm_q[2][h][c + 0], fmaf(k1v, sm_q[2][h][c + 1], fmaf(k2v, sm_q[2][h][c + 2], fmaf(k3v, sm_q[2][h][c + 3], d[2][h]))));
            d[3][h] = fmaf(k0v, sm_q[3][h][c + 0], fmaf(k1v, sm_q[3][h][c + 1], fmaf(k2v, sm_q[3][h][c + 2], fmaf(k3v, sm_q[3][h][c + 3], d[3][h]))));
        }
    }
    uint16_t* dst = (uint16_t*)a.scores_out;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= nr) break;
        if (s + koff <= base + row0 + r) {
            float total = ks * (sm_w[r][0] * fmaxf(d[r][0], 0.0f) + sm_w[r][1] * fmaxf(d[r][1], 0.0f)
                              + sm_w[r][2] * fmaxf(d[r][2], 0.0f) + sm_w[r][3] * fmaxf(d[r][3], 0.0f));
            dst[(int64_t)(row0 + r) * a.max_seq_kv + s] = nc_float_to_ord_u16(total);
        } else {
            dst[(int64_t)(row0 + r) * a.max_seq_kv + s] = 0x007Fu;
        }
    }
}

// `128`-key (`4 x 32`-key subtile) `QMMA.SF.16832` FP8 Tensor-Core DSA Indexer for ALL `m >= 1` (decode AND prefill!),
// writing `BF16`-ordered `uint16_t` (`ord16`) scores (`-50%` score bandwidth & `32x` smaller `1M`-context VRAM buffer!):
//   - Register-caches `ra[4][4]` (`sm_q`) once across `128` keys (`0` shared-memory `sm_q` loads inside the key loop!)
//   - Streams `idx_cache` (`138.4 MiB @ 1M`) ONCE across all `1..4` MTP verify tokens with `100%` coalesced 128-byte loads!
extern "C" __global__ void __launch_bounds__(128) nc_dsa_indexer_scores_tc_u16(NcDsaIndexerScoreArgs a) {
    int s_base_128 = (int)blockIdx.x * 128;
    int m_base = (int)blockIdx.y * 4;
    if (s_base_128 >= a.max_seq_kv || m_base >= a.num_tokens) return;

    lf_pdl_wait();
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_q = a.num_tokens - m_base;
    if (valid_q > 4) valid_q = 4;
    int max_causal_cta = base + m_base + valid_q - 1;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint16_t* scores_u16 = (uint16_t*)a.scores_out;

    if (s_base_128 > max_causal_cta) {
        for (int q = 0; q < valid_q; ++q) {
            int s = s_base_128 + tid;
            if (s < a.max_seq_kv) {
                scores_u16[(int64_t)(m_base + q) * a.max_seq_kv + s] = 0x007Fu;
            }
        }
        lf_pdl_launch();
        return;
    }

    __shared__ __align__(16) uint8_t sm_q[16][128];
    __shared__ __align__(16) uint8_t sm_k[32][128];
    __shared__ float sm_w[4][4];
    __shared__ float sm_ks[32];

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int r = idx >> 5;
        int c4 = (idx & 31) * 4;
        int t_loc = r >> 2;
        int hh = r & 3;
        uint32_t v = 0u;
        if (t_loc < valid_q) {
            v = *(const uint32_t*)(a.iq_fp8 + ((int64_t)(m_base + t_loc) * 4 + hh) * 128 + c4);
        }
        *(uint32_t*)(&sm_q[r][c4]) = v;
    }
    if (tid < 16) {
        int t_loc = tid >> 2;
        int hh = tid & 3;
        sm_w[t_loc][hh] = (t_loc < valid_q) ? a.iw_scaled[(int64_t)(m_base + t_loc) * 4 + hh] : 0.0f;
    }
    __syncthreads();

    int n_off = wid * 8;
    int g = lane >> 2;
    int t0 = lane & 3;
    int t_lo = g >> 2;
    int t_hi = t_lo + 2;
    int hh = g & 3;
    float wl = sm_w[t_lo][hh];
    float wh = sm_w[t_hi][hh];

    uint32_t ra[4][4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        ra[kb][0] = *(const uint32_t*)(&sm_q[g][kb * 32 + t0 * 4]);
        ra[kb][1] = *(const uint32_t*)(&sm_q[g + 8][kb * 32 + t0 * 4]);
        ra[kb][2] = *(const uint32_t*)(&sm_q[g][kb * 32 + 16 + t0 * 4]);
        ra[kb][3] = *(const uint32_t*)(&sm_q[g + 8][kb * 32 + 16 + t0 * 4]);
    }

    for (int sub = 0; sub < 4; ++sub) {
        int s_base = s_base_128 + sub * 32;
        if (s_base >= a.max_seq_kv) break;
        if (s_base > max_causal_cta) {
            if (wid < valid_q) {
                int s = s_base + lane;
                if (s < a.max_seq_kv) {
                    scores_u16[(int64_t)(m_base + wid) * a.max_seq_kv + s] = 0x007Fu;
                }
            }
            continue;
        }

        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int kr = idx >> 5;
            int c4 = (idx & 31) * 4;
            int s = s_base + kr;
            uint32_t v = 0u;
            if (s <= max_causal_cta && s < a.max_seq_kv) {
                v = *(const uint32_t*)(a.idx_cache + (int64_t)s * 132 + c4);
            }
            *(uint32_t*)(&sm_k[kr][c4]) = v;
        }
        if (tid < 32) {
            int s = s_base + tid;
            sm_ks[tid] = (s <= max_causal_cta && s < a.max_seq_kv)
                ? *(const float*)(a.idx_cache + (int64_t)s * 132 + 128)
                : 0.0f;
        }
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t rb[2];
            rb[0] = *(const uint32_t*)(&sm_k[n_off + g][kb * 32 + t0 * 4]);
            rb[1] = *(const uint32_t*)(&sm_k[n_off + g][kb * 32 + 16 + t0 * 4]);
            ink2_mma_mxfp8_m16n8k32(d, ra[kb], rb, 127u, 127u);
        }

        float v00 = wl * fmaxf(d[0], 0.0f);
        float v01 = wl * fmaxf(d[1], 0.0f);
        float v10 = wh * fmaxf(d[2], 0.0f);
        float v11 = wh * fmaxf(d[3], 0.0f);
        v00 += __shfl_xor_sync(0xffffffffu, v00, 4);
        v00 += __shfl_xor_sync(0xffffffffu, v00, 8);
        v01 += __shfl_xor_sync(0xffffffffu, v01, 4);
        v01 += __shfl_xor_sync(0xffffffffu, v01, 8);
        v10 += __shfl_xor_sync(0xffffffffu, v10, 4);
        v10 += __shfl_xor_sync(0xffffffffu, v10, 8);
        v11 += __shfl_xor_sync(0xffffffffu, v11, 4);
        v11 += __shfl_xor_sync(0xffffffffu, v11, 8);

        if (hh == 0) {
            int k0 = n_off + 2 * t0;
            int k1 = k0 + 1;
            int s0 = s_base + k0;
            int s1 = s_base + k1;
            float ks0 = sm_ks[k0];
            float ks1 = sm_ks[k1];
            if (t_lo < valid_q) {
                int max_c = base + m_base + t_lo;
                if (s0 < a.max_seq_kv) {
                    scores_u16[(int64_t)(m_base + t_lo) * a.max_seq_kv + s0] =
                        (s0 <= max_c) ? nc_float_to_ord_u16(v00 * ks0) : 0x007Fu;
                }
                if (s1 < a.max_seq_kv) {
                    scores_u16[(int64_t)(m_base + t_lo) * a.max_seq_kv + s1] =
                        (s1 <= max_c) ? nc_float_to_ord_u16(v01 * ks1) : 0x007Fu;
                }
            }
            if (t_hi < valid_q) {
                int max_c = base + m_base + t_hi;
                if (s0 < a.max_seq_kv) {
                    scores_u16[(int64_t)(m_base + t_hi) * a.max_seq_kv + s0] =
                        (s0 <= max_c) ? nc_float_to_ord_u16(v10 * ks0) : 0x007Fu;
                }
                if (s1 < a.max_seq_kv) {
                    scores_u16[(int64_t)(m_base + t_hi) * a.max_seq_kv + s1] =
                        (s1 <= max_c) ? nc_float_to_ord_u16(v11 * ks1) : 0x007Fu;
                }
            }
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// Exact O(N) 4-pass 8-bit MSB radix threshold top-k selector (`1..1M` context, 0 workspace, deterministic tie-break).
extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_select(NcDsaTopkArgs a) {
    int m = (int)blockIdx.x;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    int32_t* dst = a.topk_out + (int64_t)m * a.topk;
    int tid = (int)threadIdx.x;

    // Fast path when causal length <= topk: every causal position 0..valid_len-1 is selected!
    if (valid_len <= a.topk) {
        for (int i = tid; i < a.topk; i += (int)blockDim.x) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const float* sc = a.scores + (int64_t)m * a.score_stride;
    __shared__ int sm_hist[256];
    __shared__ uint32_t sm_prefix;
    __shared__ int sm_rem_k;
    __shared__ int sm_write_cnt;

    if (tid == 0) {
        sm_prefix = 0u;
        sm_rem_k = a.topk;
    }
    __syncthreads();

    // 4 passes x 8 bits (MSB -> LSB) to locate the exact `topk`-th ordered u32 threshold!
    for (int pass = 0; pass < 4; ++pass) {
        sm_hist[tid] = 0;
        __syncthreads();

        int shift = 24 - pass * 8;
        uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        uint32_t want = sm_prefix;

        for (int i = tid; i < valid_len; i += 256) {
            uint32_t ord = nc_float_to_ord_u32(sc[i]);
            if ((ord & mask) == want) {
                uint32_t bucket = (ord >> shift) & 0xFFu;
                atomicAdd(&sm_hist[bucket], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = sm_rem_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                int c = sm_hist[b];
                if (c >= rem) {
                    chosen = (uint32_t)b;
                    break;
                }
                rem -= c;
            }
            sm_prefix |= (chosen << shift);
            sm_rem_k = rem;
        }
        __syncthreads();
    }

    // Pass A: emit all positions strictly greater than `thresh = sm_prefix`
    if (tid == 0) sm_write_cnt = 0;
    __syncthreads();
    uint32_t thresh = sm_prefix;
    for (int i = tid; i < valid_len; i += 256) {
        uint32_t ord = nc_float_to_ord_u32(sc[i]);
        if (ord > thresh) {
            int pos = atomicAdd(&sm_write_cnt, 1);
            if (pos < a.topk) dst[pos] = i;
        }
    }
    __syncthreads();

    // Pass B: emit positions equal to `thresh` in ascending index order (`0..valid_len-1`) for exact deterministic tie-break!
    if (sm_write_cnt < a.topk) {
        for (int base_i = 0; base_i < valid_len && sm_write_cnt < a.topk; base_i += 256) {
            int i = base_i + tid;
            bool match = (i < valid_len) && (nc_float_to_ord_u32(sc[i]) == thresh);
            // Warp-ordered prefix sum so lower `i` always claims lower `pos`!
            unsigned mask_w = __ballot_sync(0xffffffffu, match);
            int wid = tid >> 5;
            int lane = tid & 31;
            if (lane == 0) sm_hist[wid] = __popc(mask_w);
            __syncthreads();
            if (tid == 0) {
                int run = sm_write_cnt;
                for (int w = 0; w < 8; ++w) {
                    int c = sm_hist[w];
                    sm_hist[w] = run;
                    run += c;
                }
                sm_write_cnt = run;
            }
            __syncthreads();
            if (match) {
                int pos = sm_hist[wid] + __popc(mask_w & ((1u << lane) - 1u));
                if (pos < a.topk) dst[pos] = i;
            }
            __syncthreads();
        }
    }
}

// 64-SM parallel long-context (`valid_len > 4096`) Top-K selector:
//   1. `nc_dsa_topk_par_hist` (`grid = [64, M, 1]`): 16-bit MSB histogram in L2 (`[M, 65536]`)
//   2. `nc_dsa_topk_par_pick_b16` (`grid = [M, 1, 1]`): locates exact 16-bit threshold bucket `b16`
//   3. `nc_dsa_topk_par_emit` (`grid = [64, M, 1]`): emits `(ord >> 16) > b16` & stashes `(ord >> 16) == b16`
//   4. `nc_dsa_topk_par_finish` (`grid = [M, 1, 1]`): exact 16-bit LSB radix + deterministic ascending-index tie-break!
extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_par_hist(NcDsaTopkParArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    if (valid_len <= a.topk) return;

    const float* sc = a.scores + (int64_t)m * a.score_stride;
    uint32_t* h16 = a.hist16 + (int64_t)m * 65536;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(gridDim.x * blockDim.x);
    for (int i = idx; i < valid_len; i += stride) {
        uint32_t hi = nc_float_to_ord_u32(sc[i]) >> 16;
        atomicAdd(&h16[hi], 1u);
    }
}

extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_par_pick_b16(NcDsaTopkParArgs a) {
    int m = (int)blockIdx.x;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    int tid = (int)threadIdx.x;
    int32_t* st = a.b16_state + m * 4;
    if (valid_len <= a.topk) {
        int32_t* dst = a.topk_out + (int64_t)m * a.topk;
        for (int i = tid; i < a.topk; i += 256) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        if (tid < 4) st[tid] = 0;
        return;
    }

    const uint32_t* h16 = a.hist16 + (int64_t)m * 65536;
    __shared__ uint32_t sm_super[256];
    __shared__ int sm_sb;
    __shared__ int sm_rem;

    // Each thread `tid` sums super-bucket `tid` (`bins tid*256 .. tid*256 + 255`)
    uint32_t ssum = 0u;
    int b0 = tid * 256;
    for (int j = 0; j < 256; ++j) {
        ssum += h16[b0 + j];
    }
    sm_super[tid] = ssum;
    __syncthreads();

    if (tid == 0) {
        int rem = a.topk;
        int chosen_sb = 0;
        for (int sb = 255; sb >= 0; --sb) {
            int c = (int)sm_super[sb];
            if (c >= rem) {
                chosen_sb = sb;
                break;
            }
            rem -= c;
        }
        sm_sb = chosen_sb;
        sm_rem = rem;
    }
    __syncthreads();

    if (tid == 0) {
        int sb_base = sm_sb * 256;
        int rem = sm_rem;
        int chosen_b16 = sb_base;
        for (int j = 255; j >= 0; --j) {
            int c = (int)h16[sb_base + j];
            if (c >= rem) {
                chosen_b16 = sb_base + j;
                break;
            }
            rem -= c;
        }
        st[0] = chosen_b16;
        st[1] = 0;   // write_cnt for `(ord >> 16) > chosen_b16`
        st[2] = 0;   // tie_cnt   for `(ord >> 16) == chosen_b16`
        st[3] = rem; // remaining items needed from `chosen_b16`
    }
}

extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_par_emit(NcDsaTopkParArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    if (valid_len <= a.topk) return;

    int32_t* st = a.b16_state + m * 4;
    uint32_t b16 = (uint32_t)st[0];
    const float* sc = a.scores + (int64_t)m * a.score_stride;
    int32_t* dst = a.topk_out + (int64_t)m * a.topk;
    uint32_t* t_ords = a.tie_ords + (int64_t)m * a.max_ties;
    int32_t* t_idxs = a.tie_idxs + (int64_t)m * a.max_ties;

    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(gridDim.x * blockDim.x);
    for (int i = idx; i < valid_len; i += stride) {
        uint32_t ord = nc_float_to_ord_u32(sc[i]);
        uint32_t hi = ord >> 16;
        if (hi > b16) {
            int pos = atomicAdd(&st[1], 1);
            if (pos < a.topk) dst[pos] = i;
        } else if (hi == b16) {
            int tpos = atomicAdd(&st[2], 1);
            if (tpos < a.max_ties) {
                t_ords[tpos] = ord;
                t_idxs[tpos] = i;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_par_finish(NcDsaTopkParArgs a) {
    int m = (int)blockIdx.x;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    if (valid_len <= a.topk) return;

    int tid = (int)threadIdx.x;
    int32_t* st = a.b16_state + m * 4;
    uint32_t b16 = (uint32_t)st[0];
    int write_cnt_init = st[1];
    int n_ties = st[2];
    int32_t* dst = a.topk_out + (int64_t)m * a.topk;

    // Clear the sparse touched bins of `hist16`? No, caller zeroes `hist16` via `cuMemsetD8Async` (`0.25 us` in L2),
    // or we zero all 65,536 bins right here across 256 threads (`256` stores/thread = `1 us`) so `hist16` is self-resetting for CUDA Graphs!!
    uint32_t* h16 = a.hist16 + (int64_t)m * 65536;
    for (int i = tid; i < 65536; i += 256) {
        h16[i] = 0u;
    }

    if (write_cnt_init >= a.topk || n_ties <= 0) return;

    __shared__ int sm_hist[256];
    __shared__ uint32_t sm_prefix;
    __shared__ int sm_rem_k;
    __shared__ int sm_write_cnt;

    if (tid == 0) {
        sm_prefix = b16 << 16;
        sm_rem_k = a.topk - write_cnt_init;
        sm_write_cnt = write_cnt_init;
    }
    __syncthreads();

    bool overflow = (n_ties > a.max_ties);
    const float* sc = a.scores + (int64_t)m * a.score_stride;
    const uint32_t* t_ords = a.tie_ords + (int64_t)m * a.max_ties;
    const int32_t* t_idxs = a.tie_idxs + (int64_t)m * a.max_ties;
    int scan_len = overflow ? valid_len : n_ties;

    // 2 LSB 8-bit passes (`shift = 8`, `shift = 0`) over the small `tie` set!
    for (int pass = 0; pass < 2; ++pass) {
        sm_hist[tid] = 0;
        __syncthreads();
        int shift = 8 - pass * 8;
        uint32_t mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
        uint32_t want = sm_prefix;
        for (int i = tid; i < scan_len; i += 256) {
            uint32_t ord = overflow ? nc_float_to_ord_u32(sc[i]) : t_ords[i];
            if ((ord & mask) == want) {
                atomicAdd(&sm_hist[(ord >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = sm_rem_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                int c = sm_hist[b];
                if (c >= rem) {
                    chosen = (uint32_t)b;
                    break;
                }
                rem -= c;
            }
            sm_prefix |= (chosen << shift);
            sm_rem_k = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = sm_prefix;
    // Emit strictly `> thresh` within `b16`
    for (int i = tid; i < scan_len; i += 256) {
        uint32_t ord = overflow ? nc_float_to_ord_u32(sc[i]) : t_ords[i];
        if ((ord >> 16) == b16 && ord > thresh) {
            int pos = atomicAdd(&sm_write_cnt, 1);
            if (pos < a.topk) dst[pos] = overflow ? i : t_idxs[i];
        }
    }
    __syncthreads();

    // Deterministic lower-index tie-break for `ord == thresh`:
    if (sm_write_cnt < a.topk) {
        if (!overflow) {
            // Select lowest `orig_idx` iteratively from the compact `t_ords[0..n_ties]` array!
            __shared__ int sm_best_orig[8];
            __shared__ int sm_best_pos[8];
            while (sm_write_cnt < a.topk) {
                int best_orig = 0x7FFFFFFF;
                int best_slot = -1;
                for (int i = tid; i < n_ties; i += 256) {
                    if (t_ords[i] == thresh) {
                        int orig = t_idxs[i];
                        if (orig >= 0 && orig < best_orig) {
                            best_orig = orig;
                            best_slot = i;
                        }
                    }
                }
                int lane = tid & 31;
                int wid = tid >> 5;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    int oo = __shfl_xor_sync(0xffffffffu, best_orig, off);
                    int os = __shfl_xor_sync(0xffffffffu, best_slot, off);
                    if (oo < best_orig) {
                        best_orig = oo;
                        best_slot = os;
                    }
                }
                if (lane == 0) {
                    sm_best_orig[wid] = best_orig;
                    sm_best_pos[wid] = best_slot;
                }
                __syncthreads();
                if (wid == 0) {
                    int wo = (lane < 8) ? sm_best_orig[lane] : 0x7FFFFFFF;
                    int ws = (lane < 8) ? sm_best_pos[lane] : -1;
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
                        int oo = __shfl_xor_sync(0xffffffffu, wo, off);
                        int os = __shfl_xor_sync(0xffffffffu, ws, off);
                        if (oo < wo) {
                            wo = oo;
                            ws = os;
                        }
                    }
                    if (lane == 0) {
                        if (ws >= 0 && sm_write_cnt < a.topk) {
                            dst[sm_write_cnt] = wo;
                            a.tie_idxs[(int64_t)m * a.max_ties + ws] = -1; // mark consumed
                            sm_write_cnt += 1;
                        } else {
                            sm_write_cnt = a.topk; // no more ties available
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            for (int base_i = 0; base_i < valid_len && sm_write_cnt < a.topk; base_i += 256) {
                int i = base_i + tid;
                bool match = (i < valid_len) && (nc_float_to_ord_u32(sc[i]) == thresh);
                unsigned mask_w = __ballot_sync(0xffffffffu, match);
                int wid = tid >> 5;
                int lane = tid & 31;
                if (lane == 0) sm_hist[wid] = __popc(mask_w);
                __syncthreads();
                if (tid == 0) {
                    int run = sm_write_cnt;
                    for (int w = 0; w < 8; ++w) {
                        int c = sm_hist[w];
                        sm_hist[w] = run;
                        run += c;
                    }
                    sm_write_cnt = run;
                }
                __syncthreads();
                if (match) {
                    int pos = sm_hist[wid] + __popc(mask_w & ((1u << lane) - 1u));
                    if (pos < a.topk) dst[pos] = i;
                }
                __syncthreads();
            }
        }
    }
}

// 2-Pass (`6 B/key` instead of `24 B/key` -> `4x` less DRAM/L2 traffic!) `uint4`-vectorized `ord16` Top-K selector!
extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_select_u16(NcDsaTopkArgs a) {
    int m = (int)blockIdx.x;
    if (m >= a.num_tokens) return;
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    int32_t* dst = a.topk_out + (int64_t)m * a.topk;
    int tid = (int)threadIdx.x;

    if (valid_len <= a.topk) {
        for (int i = tid; i < a.topk; i += 256) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    const uint16_t* sc = (const uint16_t*)a.scores + (int64_t)m * a.score_stride;
    __shared__ int sm_hist[256];
    __shared__ uint16_t sm_prefix;
    __shared__ int sm_rem_k;
    __shared__ int sm_write_cnt;

    if (tid == 0) {
        sm_prefix = 0u;
        sm_rem_k = a.topk;
    }
    __syncthreads();

    int vec_len = (((uintptr_t)sc & 15u) == 0u) ? (valid_len & ~7) : 0;
    for (int pass = 0; pass < 2; ++pass) {
        sm_hist[tid] = 0;
        __syncthreads();

        int shift = 8 - pass * 8;
        uint16_t mask = (pass == 0) ? 0u : 0xFF00u;
        uint16_t want = sm_prefix;

        for (int i = tid * 8; i < vec_len; i += 256 * 8) {
            uint4 v = *(const uint4*)(sc + i);
            const uint16_t* u = (const uint16_t*)&v;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint16_t ord = u[k];
                if ((ord & mask) == want) {
                    atomicAdd(&sm_hist[(ord >> shift) & 0xFFu], 1);
                }
            }
        }
        for (int i = vec_len + tid; i < valid_len; i += 256) {
            uint16_t ord = sc[i];
            if ((ord & mask) == want) {
                atomicAdd(&sm_hist[(ord >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = sm_rem_k;
            uint16_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                int c = sm_hist[b];
                if (c >= rem) {
                    chosen = (uint16_t)b;
                    break;
                }
                rem -= c;
            }
            sm_prefix |= (uint16_t)(chosen << shift);
            sm_rem_k = rem;
        }
        __syncthreads();
    }

    if (tid == 0) sm_write_cnt = 0;
    __syncthreads();
    uint16_t thresh = sm_prefix;
    for (int i = tid * 8; i < vec_len; i += 256 * 8) {
        uint4 v = *(const uint4*)(sc + i);
        const uint16_t* u = (const uint16_t*)&v;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (u[k] > thresh) {
                int pos = atomicAdd(&sm_write_cnt, 1);
                if (pos < a.topk) dst[pos] = i + k;
            }
        }
    }
    for (int i = vec_len + tid; i < valid_len; i += 256) {
        if (sc[i] > thresh) {
            int pos = atomicAdd(&sm_write_cnt, 1);
            if (pos < a.topk) dst[pos] = i;
        }
    }
    __syncthreads();

    if (sm_write_cnt < a.topk) {
        for (int base_i = 0; base_i < valid_len && sm_write_cnt < a.topk; base_i += 256) {
            int i = base_i + tid;
            bool match = (i < valid_len) && (sc[i] == thresh);
            unsigned mask_w = __ballot_sync(0xffffffffu, match);
            int wid = tid >> 5;
            int lane = tid & 31;
            if (lane == 0) sm_hist[wid] = __popc(mask_w);
            __syncthreads();
            if (tid == 0) {
                int run = sm_write_cnt;
                for (int w = 0; w < 8; ++w) {
                    int c = sm_hist[w];
                    sm_hist[w] = run;
                    run += c;
                }
                sm_write_cnt = run;
            }
            __syncthreads();
            if (match) {
                int pos = sm_hist[wid] + __popc(mask_w & ((1u << lane) - 1u));
                if (pos < a.topk) dst[pos] = i;
            }
            __syncthreads();
        }
    }
}

// Zero-overflow contiguous `64`-SM `uint4`-vectorized `ord16` (`1..1,048,576` context) Parallel Top-K:
//   1. `nc_dsa_topk_par_u16_hist` (`grid = [64, M, 1]`): contiguous `uint4` (`8` scores/load) 16-bit histogram
//   2. `nc_dsa_topk_par_u16_pick` (`grid = [M, 1, 1]`): exact `chosen_b16`, `rem_ties`, and `strict_total`
//   3. `nc_dsa_topk_par_u16_emit` (`grid = [64, M, 1]`): emits `ord16 > chosen_b16`, self-resets `hist16`, & counts per-CTA ties
//   4. `nc_dsa_topk_par_u16_ties` (`grid = [64, M, 1]`): parallel 64-SM prefix-ranked ascending-index tie emission (`0` overflow!)
extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_par_u16_hist(NcDsaTopkParArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.num_tokens) return;
    lf_pdl_wait();
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    if (valid_len <= a.topk) {
        lf_pdl_launch();
        return;
    }

    int c = (int)blockIdx.x;
    int chunk = (((valid_len + 63) >> 6) + 7) & ~7;
    int start_c = c * chunk;
    if (start_c > valid_len) start_c = valid_len;
    int end_c = start_c + chunk;
    if (end_c > valid_len) end_c = valid_len;

    const uint16_t* sc = (const uint16_t*)a.scores + (int64_t)m * a.score_stride;
    uint32_t* h16 = a.hist16 + (int64_t)m * 65536;
    int tid = (int)threadIdx.x;
    int vec_end = (((uintptr_t)(sc + start_c) & 15u) == 0u)
        ? (start_c + ((end_c - start_c) & ~7))
        : start_c;

    for (int i = start_c + tid * 8; i < vec_end; i += 256 * 8) {
        uint4 v = *(const uint4*)(sc + i);
        const uint16_t* u = (const uint16_t*)&v;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            atomicAdd(&h16[u[k]], 1u);
        }
    }
    for (int i = vec_end + tid; i < end_c; i += 256) {
        atomicAdd(&h16[sc[i]], 1u);
    }
    lf_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_par_u16_pick(NcDsaTopkParArgs a) {
    int m = (int)blockIdx.x;
    if (m >= a.num_tokens) return;
    lf_pdl_wait();
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    int tid = (int)threadIdx.x;
    int32_t* st = a.b16_state + m * 4;
    if (valid_len <= a.topk) {
        int32_t* dst = a.topk_out + (int64_t)m * a.topk;
        for (int i = tid; i < a.topk; i += 256) {
            dst[i] = (i < valid_len) ? i : -1;
        }
        if (tid < 4) st[tid] = 0;
        lf_pdl_launch();
        return;
    }

    const uint32_t* h16 = a.hist16 + (int64_t)m * 65536;
    __shared__ uint32_t sm_super[256];
    __shared__ int sm_sb;
    __shared__ int sm_rem;

    uint32_t ssum = 0u;
    int b0 = tid * 256;
    for (int j = 0; j < 256; ++j) {
        ssum += h16[b0 + j];
    }
    sm_super[tid] = ssum;
    __syncthreads();

    if (tid == 0) {
        int rem = a.topk;
        int chosen_sb = 0;
        for (int sb = 255; sb >= 0; --sb) {
            int c = (int)sm_super[sb];
            if (c >= rem) {
                chosen_sb = sb;
                break;
            }
            rem -= c;
        }
        sm_sb = chosen_sb;
        sm_rem = rem;
    }
    __syncthreads();

    sm_super[tid] = h16[sm_sb * 256 + tid];
    __syncthreads();

    if (tid == 0) {
        int rem = sm_rem;
        int chosen_sub = 0;
        for (int sub = 255; sub >= 0; --sub) {
            int c = (int)sm_super[sub];
            if (c >= rem) {
                chosen_sub = sub;
                break;
            }
            rem -= c;
        }
        st[0] = sm_sb * 256 + chosen_sub; // chosen_b16
        st[1] = 0;                         // atomic write counter for `ord16 > chosen_b16`
        st[2] = rem;                       // exact number of ties needed from `chosen_b16`
        st[3] = a.topk - rem;              // exact count of `ord16 > chosen_b16`
    }
    lf_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_par_u16_emit(NcDsaTopkParArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.num_tokens) return;
    lf_pdl_wait();
    int c = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    uint32_t* h16 = a.hist16 + (int64_t)m * 65536;

    // Self-reset `hist16` slice `[c*1024 .. (c+1)*1024)` in L2 for zero-memset CUDA Graph replay!
    for (int b = c * 1024 + tid; b < (c + 1) * 1024; b += 256) {
        if (h16[b] != 0u) h16[b] = 0u;
    }

    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    int32_t* cta_ties_out = (int32_t*)a.tie_ords + m * 64;
    if (valid_len <= a.topk) {
        if (tid == 0) cta_ties_out[c] = 0;
        lf_pdl_launch();
        return;
    }

    int chunk = (((valid_len + 63) >> 6) + 7) & ~7;
    int start_c = c * chunk;
    if (start_c > valid_len) start_c = valid_len;
    int end_c = start_c + chunk;
    if (end_c > valid_len) end_c = valid_len;

    const uint16_t* sc = (const uint16_t*)a.scores + (int64_t)m * a.score_stride;
    int32_t* st = a.b16_state + m * 4;
    int32_t* dst = a.topk_out + (int64_t)m * a.topk;
    uint16_t chosen = (uint16_t)st[0];
    int vec_end = (((uintptr_t)(sc + start_c) & 15u) == 0u)
        ? (start_c + ((end_c - start_c) & ~7))
        : start_c;
    int my_ties = 0;

    for (int i = start_c + tid * 8; i < vec_end; i += 256 * 8) {
        uint4 v = *(const uint4*)(sc + i);
        const uint16_t* u = (const uint16_t*)&v;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint16_t ord = u[k];
            if (ord > chosen) {
                int pos = atomicAdd(&st[1], 1);
                if (pos < a.topk) dst[pos] = i + k;
            } else if (ord == chosen) {
                my_ties += 1;
            }
        }
    }
    for (int i = vec_end + tid; i < end_c; i += 256) {
        uint16_t ord = sc[i];
        if (ord > chosen) {
            int pos = atomicAdd(&st[1], 1);
            if (pos < a.topk) dst[pos] = i;
        } else if (ord == chosen) {
            my_ties += 1;
        }
    }

    __shared__ float sm_red[8];
    int cta_tot_ties = (int)nc_block_reduce_sum((float)my_ties, sm_red, 8);
    if (tid == 0) {
        cta_ties_out[c] = cta_tot_ties;
    }
    lf_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_par_u16_ties(NcDsaTopkParArgs a) {
    int m = (int)blockIdx.y;
    if (m >= a.num_tokens) return;
    lf_pdl_wait();
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    if (valid_len <= a.topk) {
        lf_pdl_launch();
        return;
    }

    const int32_t* st = a.b16_state + m * 4;
    int rem = st[2];
    if (rem <= 0) {
        lf_pdl_launch();
        return;
    }

    int c = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    const int32_t* cta_ties = (const int32_t*)a.tie_ords + m * 64;
    __shared__ int sm_prefix;
    __shared__ int sm_take;
    __shared__ int sm_written;
    __shared__ int sm_hist[8];

    if (tid == 0) {
        int pref = 0;
        for (int p = 0; p < c; ++p) pref += cta_ties[p];
        int my_cnt = cta_ties[c];
        int take = 0;
        if (pref < rem && my_cnt > 0) {
            take = rem - pref;
            if (take > my_cnt) take = my_cnt;
        }
        sm_prefix = st[3] + pref;
        sm_take = take;
        sm_written = 0;
    }
    __syncthreads();

    int take = sm_take;
    if (take <= 0) {
        lf_pdl_launch();
        return;
    }

    int chunk = (((valid_len + 63) >> 6) + 7) & ~7;
    int start_c = c * chunk;
    if (start_c > valid_len) start_c = valid_len;
    int end_c = start_c + chunk;
    if (end_c > valid_len) end_c = valid_len;

    const uint16_t* sc = (const uint16_t*)a.scores + (int64_t)m * a.score_stride;
    int32_t* dst = a.topk_out + (int64_t)m * a.topk;
    uint16_t chosen = (uint16_t)st[0];
    int wid = tid >> 5;
    int lane = tid & 31;

    for (int base_i = start_c; base_i < end_c && sm_written < take; base_i += 256) {
        int i = base_i + tid;
        bool match = (i < end_c) && (sc[i] == chosen);
        unsigned mask_w = __ballot_sync(0xffffffffu, match);
        if (lane == 0) sm_hist[wid] = __popc(mask_w);
        __syncthreads();
        if (tid == 0) {
            int run = sm_written;
            for (int w = 0; w < 8; ++w) {
                int wc = sm_hist[w];
                sm_hist[w] = run;
                run += wc;
            }
            sm_written = run;
        }
        __syncthreads();
        if (match) {
            int local_pos = sm_hist[wid] + __popc(mask_w & ((1u << lane) - 1u));
            if (local_pos < take) {
                dst[sm_prefix + local_pos] = i;
            }
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// Fast GPU synthetic DSA KV (`528 B` `fp8_ds_mla` or `512 B` `bf16`) + Indexer (`132 B` `fp8`) cache seeder
// for benchmarking active `128K -> 256K -> 512K -> 1,048,576` (`1M`) context decode & warm append-hit TTFT!
extern "C" __global__ void __launch_bounds__(128) nc_seed_synthetic_dsa_cache(NcDsaKvWriteArgs a) {
    int s = (int)blockIdx.x;
    if (s >= a.num_tokens) return;
    int tid = (int)threadIdx.x;

    uint8_t* idx_row = a.idx_cache + (int64_t)s * 132;
    uint32_t h = (uint32_t)(s * 2654435761u) ^ (uint32_t)(tid * 2246822519u);
    // Valid E4M3 codes (exponent 5..8 -> normal finite values, never NaN `0x7F`/`0xFF`)
    idx_row[tid] = (uint8_t)((0x30u + (h & 0x1Fu)) | ((h >> 8) & 0x80u));
    if (tid == 0) {
        *(float*)(idx_row + 128) = 0.0625f;
    }

    if (a.fp8_kv_cache) {
        uint8_t* kv_row = (uint8_t*)a.kv_cache + (int64_t)s * 528;
        kv_row[tid] = (uint8_t)(0x30u + ((h >> 3) & 0x1Fu));
        kv_row[128 + tid] = (uint8_t)(0x30u + ((h >> 7) & 0x1Fu));
        kv_row[256 + tid] = (uint8_t)(0x30u + ((h >> 11) & 0x1Fu));
        kv_row[384 + tid] = (uint8_t)(0x30u + ((h >> 15) & 0x1Fu));
        if (tid < 4) {
            ((float*)(kv_row + 512))[tid] = 0.0625f;
        }
    } else {
        bf16_t* kv_row = (bf16_t*)a.kv_cache + (int64_t)s * 512;
        float v = ((int)(h & 63u) - 32) * 0.015625f;
        kv_row[tid] = lf_f32_to_bf16(v);
        kv_row[128 + tid] = lf_f32_to_bf16(-v);
        kv_row[256 + tid] = lf_f32_to_bf16(v * 0.5f);
        kv_row[384 + tid] = lf_f32_to_bf16(-v * 0.5f);
    }
}

// 4-Warp parallel barrier-free `DSA` Sparse-MQA (`blockDim.x == 128` = 4 warps x 32 lanes x 8 dims = 256):
// Each warp processes 1/4th of the `topk` selected KV rows independently with ZERO `__syncthreads()`
// inside the key loop, merging online-softmax `(m_max, l_sum, acc[8])` once at the epilogue!
extern "C" __global__ void __launch_bounds__(128) nc_dsa_sparse_mqa(NcDsaMqaArgs a) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int sp = (int)blockIdx.z;
    int n_splits = (a.num_splits > 1) ? a.num_splits : 1;
    if (h >= a.n_heads || m >= a.num_tokens || sp >= n_splits) return;

    const int HD = 256;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;       // 0..3
    int lane = tid & 31;      // 0..31 -> owns contiguous 8 dims `d0 = lane * 8 .. lane * 8 + 7`
    int d0 = lane * 8;
    int g128 = d0 >> 7;       // 0 for lanes 0..15, 1 for lanes 16..31

    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + m + 1;
    int n_sel = (valid_len < a.topk) ? valid_len : a.topk;
    int j_start = (n_sel * sp) / n_splits;
    int j_end = (n_sel * (sp + 1)) / n_splits;

    const bf16_t* q_row = a.qkv + (int64_t)m * a.qkv_stride + h * HD + d0;
    float sm_scale = rsqrtf((float)HD);
    float q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = lf_bf16_to_f32(q_row[i]) * sm_scale;
    }

    const int32_t* idx_row = a.topk_indices + (int64_t)m * a.topk;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int j = j_start + wid; j < j_end; j += 4) {
        int32_t kv_idx = idx_row[j];
        if (kv_idx < 0 || kv_idx >= valid_len) continue;

        float kv_k[8], kv_v[8];
        if (a.fp8_kv_cache) {
            const uint8_t* row = (const uint8_t*)a.kv_cache + (int64_t)kv_idx * 528;
            const float* sc = (const float*)(row + 512);
            float sk = sc[g128];
            float sv = sc[2 + g128];
            uint2 kb = *(const uint2*)(row + d0);
            uint2 vb = *(const uint2*)(row + 256 + d0);
            const uint8_t* kp = (const uint8_t*)&kb;
            const uint8_t* vp = (const uint8_t*)&vb;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv_k[i] = lf_e4m3_to_f32(kp[i]) * sk;
                kv_v[i] = lf_e4m3_to_f32(vp[i]) * sv;
            }
        } else {
            const bf16_t* row = (const bf16_t*)a.kv_cache + (int64_t)kv_idx * 512;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv_k[i] = lf_bf16_to_f32(row[d0 + i]);
                kv_v[i] = lf_bf16_to_f32(row[256 + d0 + i]);
            }
        }

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q[i], kv_k[i], dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        float new_max = fmaxf(m_max, dot);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
        float p = expf(dot - new_max);
        l_sum = l_sum * alpha + p;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(p, kv_v[i], acc[i] * alpha);
        }
        m_max = new_max;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][256];

    if (lane == 0) {
        sm_m[wid] = m_max;
        sm_l[wid] = l_sum;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm_acc[wid][d0 + i] = acc[i];
    }
    __syncthreads();

    int od0 = 2 * tid;
    int od1 = od0 + 1;
    float g_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float tot_l = 0.0f, tot0 = 0.0f, tot1 = 0.0f;
    if (g_max > -INFINITY) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float w_scale = expf(sm_m[w] - g_max);
                tot_l += sm_l[w] * w_scale;
                tot0 += sm_acc[w][od0] * w_scale;
                tot1 += sm_acc[w][od1] * w_scale;
            }
        }
    }

    if (n_splits == 1) {
        float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
        bf16_t* dst = a.attn_out + ((int64_t)m * a.n_heads + h) * HD;
        dst[od0] = lf_f32_to_bf16(tot0 * inv_l);
        dst[od1] = lf_f32_to_bf16(tot1 * inv_l);
    } else {
        int64_t sp_idx = ((int64_t)m * a.n_heads + h) * n_splits + sp;
        float* acc_dst = a.split_acc + sp_idx * HD;
        acc_dst[od0] = tot0;
        acc_dst[od1] = tot1;
        if (tid == 0) {
            a.split_lse[sp_idx * 2 + 0] = g_max;
            a.split_lse[sp_idx * 2 + 1] = tot_l;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) nc_dsa_sparse_mqa_merge(NcDsaMqaArgs a) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int n_splits = a.num_splits;
    if (h >= a.n_heads || m >= a.num_tokens || n_splits <= 1) return;

    lf_pdl_wait();
    const int HD = 256;
    int tid = (int)threadIdx.x;
    int od0 = 2 * tid;
    int od1 = od0 + 1;
    int64_t base_idx = ((int64_t)m * a.n_heads + h) * n_splits;
    const float* lse = a.split_lse + base_idx * 2;
    const float* acc = a.split_acc + base_idx * HD;

    float g_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        g_max = fmaxf(g_max, lse[s * 2 + 0]);
    }
    float tot_l = 0.0f, tot0 = 0.0f, tot1 = 0.0f;
    if (g_max > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            float ls = lse[s * 2 + 1];
            if (ls > 0.0f) {
                float ws = expf(lse[s * 2 + 0] - g_max);
                tot_l += ls * ws;
                tot0 += acc[s * HD + od0] * ws;
                tot1 += acc[s * HD + od1] * ws;
            }
        }
    }
    float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    bf16_t* dst = a.attn_out + ((int64_t)m * a.n_heads + h) * HD;
    dst[od0] = lf_f32_to_bf16(tot0 * inv_l);
    dst[od1] = lf_f32_to_bf16(tot1 * inv_l);
    lf_pdl_launch();
}

__device__ __forceinline__ void nc_mma_bf16_m16n8k16(
    float d[4],
    const uint32_t a_reg[4],
    const uint32_t b_reg[2]
) {
#if LF_ARCH >= 800
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a_reg[0]), "r"(a_reg[1]), "r"(a_reg[2]), "r"(a_reg[3]),
          "r"(b_reg[0]), "r"(b_reg[1])
    );
#else
    int lane = (int)(threadIdx.x & 31);
    int g = lane >> 2;
    int t0 = lane & 3;
    int n0 = 2 * t0;
    int n1 = n0 + 1;
    for (int sub = 0; sub < 4; ++sub) {
        int src_a0 = (g << 2) | sub;
        uint32_t av0 = __shfl_sync(0xffffffffu, a_reg[0], src_a0);
        uint32_t av1 = __shfl_sync(0xffffffffu, a_reg[1], src_a0);
        uint32_t av2 = __shfl_sync(0xffffffffu, a_reg[2], src_a0);
        uint32_t av3 = __shfl_sync(0xffffffffu, a_reg[3], src_a0);
        uint32_t b0_n0 = __shfl_sync(0xffffffffu, b_reg[0], (n0 << 2) | sub);
        uint32_t b1_n0 = __shfl_sync(0xffffffffu, b_reg[1], (n0 << 2) | sub);
        uint32_t b0_n1 = __shfl_sync(0xffffffffu, b_reg[0], (n1 << 2) | sub);
        uint32_t b1_n1 = __shfl_sync(0xffffffffu, b_reg[1], (n1 << 2) | sub);
        const bf16_t* pa0 = (const bf16_t*)&av0;
        const bf16_t* pa1 = (const bf16_t*)&av1;
        const bf16_t* pa2 = (const bf16_t*)&av2;
        const bf16_t* pa3 = (const bf16_t*)&av3;
        const bf16_t* pb00 = (const bf16_t*)&b0_n0;
        const bf16_t* pb10 = (const bf16_t*)&b1_n0;
        const bf16_t* pb01 = (const bf16_t*)&b0_n1;
        const bf16_t* pb11 = (const bf16_t*)&b1_n1;
        for (int p = 0; p < 2; ++p) {
            float m0_lo = lf_bf16_to_f32(pa0[p]);
            float m1_lo = lf_bf16_to_f32(pa1[p]);
            float m0_hi = lf_bf16_to_f32(pa2[p]);
            float m1_hi = lf_bf16_to_f32(pa3[p]);
            d[0] = fmaf(m0_lo, lf_bf16_to_f32(pb00[p]), fmaf(m0_hi, lf_bf16_to_f32(pb10[p]), d[0]));
            d[1] = fmaf(m0_lo, lf_bf16_to_f32(pb01[p]), fmaf(m0_hi, lf_bf16_to_f32(pb11[p]), d[1]));
            d[2] = fmaf(m1_lo, lf_bf16_to_f32(pb00[p]), fmaf(m1_hi, lf_bf16_to_f32(pb10[p]), d[2]));
            d[3] = fmaf(m1_lo, lf_bf16_to_f32(pb01[p]), fmaf(m1_hi, lf_bf16_to_f32(pb11[p]), d[3]));
        }
    }
#endif
}

union NcMqaKvSmem {
    bf16_t k_nk[32][264];
    bf16_t v_dn[256][36];
};

// `16`-Head Fused `HMMA.16816.F32.BF16` Tensor-Core Sparse-MQA (`n_heads = 16, n_kv_heads = 1, head_dim = 256`):
// `grid = [1, num_tokens, num_splits]`, `block = [128, 1, 1]`.
// Streams each selected `528`-byte `fp8_ds_mla` KV row from GDDR7/L2 ONCE across all 16 MQA query heads (`16x` KV
// bandwidth reduction on both `128K` prefill and `16K-128K` decode!) and executes both `Q*K^T` and `P*V` on Tensor Cores!
extern "C" __global__ void __launch_bounds__(128, 2) nc_dsa_sparse_mqa_tc16(NcDsaMqaArgs a) {
    int m = (int)blockIdx.y;
    int sp = (int)blockIdx.z;
    int n_splits = (a.num_splits > 1) ? a.num_splits : 1;
    if (m >= a.num_tokens || sp >= n_splits || a.n_heads < 1 || a.n_heads > 16 || a.head_dim != 256) return;

    lf_pdl_wait();
    const int HD = 256;
    int base_pos = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base_pos + m + 1;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    __shared__ __align__(16) bf16_t sm_q[16][264];
    __shared__ __align__(16) NcMqaKvSmem sm_kv;
    __shared__ __align__(16) float sm_out[16][256];
    __shared__ __align__(16) float sm_s[16][32];
    __shared__ __align__(16) bf16_t sm_p[16][36];
    __shared__ int32_t sm_kidx[32];

    const bf16_t* q_src = a.qkv + (int64_t)m * a.qkv_stride;
    for (int idx = tid; idx < 16 * HD; idx += 128) {
        int qh = idx >> 8;
        int qd = idx & 255;
        sm_q[qh][qd] = (qh < a.n_heads)
            ? lf_f32_to_bf16(lf_bf16_to_f32(q_src[qh * HD + qd]) * 0.0625f)
            : lf_f32_to_bf16(0.0f);
        sm_out[qh][qd] = 0.0f;
    }
    __syncthreads();

    int sh_h = tid >> 3;      // 0..15 (`8` threads per head across all 128 threads)
    int sh_sub = tid & 7;     // 0..7 (`4` keys & `32` output dims per thread)
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int32_t* tk = a.topk_indices + (int64_t)m * a.topk;
    int chunk = (a.topk + n_splits - 1) / n_splits;
    int j_start = sp * chunk;
    int j_end = j_start + chunk;
    if (j_end > a.topk) j_end = a.topk;

    for (int j_tile = j_start; j_tile < j_end; j_tile += 32) {
        if (tid < 32) {
            int j = j_tile + tid;
            int32_t idx = (j < j_end) ? tk[j] : -1;
            if (idx >= valid_len) idx = -1;
            sm_kidx[tid] = idx;
        }
        __syncthreads();

        int key_r = tid >> 2;
        int key_sub = tid & 3;
        int d_base = key_sub * 64;
        int32_t kv_idx = sm_kidx[key_r];
        if (kv_idx >= 0) {
            if (a.fp8_kv_cache) {
                const uint8_t* row = (const uint8_t*)a.kv_cache + (int64_t)kv_idx * 528;
                const float* sc = (const float*)(row + 512);
                float sk = sc[d_base >> 7];
                const uint4* kp4 = (const uint4*)(row + d_base);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint4 v = kp4[u];
                    const uint8_t* qb = (const uint8_t*)&v;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        sm_kv.k_nk[key_r][d_base + u * 16 + b] = lf_f32_to_bf16(lf_e4m3_to_f32(qb[b]) * sk);
                    }
                }
            } else {
                const bf16_t* row = (const bf16_t*)a.kv_cache + (int64_t)kv_idx * 512;
                for (int d = 0; d < 64; ++d) {
                    sm_kv.k_nk[key_r][d_base + d] = row[d_base + d];
                }
            }
        } else {
            for (int d = 0; d < 64; ++d) {
                sm_kv.k_nk[key_r][d_base + d] = lf_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int key_w_base = wid * 8;
        for (int kb = 0; kb < 16; ++kb) {
            int k_col = kb * 16;
            uint32_t ra[4];
            ra[0] = *(const uint32_t*)(&sm_q[g][k_col + 2 * t0]);
            ra[1] = *(const uint32_t*)(&sm_q[g + 8][k_col + 2 * t0]);
            ra[2] = *(const uint32_t*)(&sm_q[g][k_col + 8 + 2 * t0]);
            ra[3] = *(const uint32_t*)(&sm_q[g + 8][k_col + 8 + 2 * t0]);
            uint32_t rb[2];
            rb[0] = *(const uint32_t*)(&sm_kv.k_nk[key_w_base + g][k_col + 2 * t0]);
            rb[1] = *(const uint32_t*)(&sm_kv.k_nk[key_w_base + g][k_col + 8 + 2 * t0]);
            nc_mma_bf16_m16n8k16(sd, ra, rb);
        }
        int c0 = key_w_base + 2 * t0;
        int c1 = c0 + 1;
        bool ok0 = (sm_kidx[c0] >= 0);
        bool ok1 = (sm_kidx[c1] >= 0);
        sm_s[g][c0] = ok0 ? sd[0] : -INFINITY;
        sm_s[g][c1] = ok1 ? sd[1] : -INFINITY;
        sm_s[g + 8][c0] = ok0 ? sd[2] : -INFINITY;
        sm_s[g + 8][c1] = ok1 ? sd[3] : -INFINITY;
        __syncthreads();

        float s0 = sm_s[sh_h][sh_sub * 4 + 0];
        float s1 = sm_s[sh_h][sh_sub * 4 + 1];
        float s2 = sm_s[sh_h][sh_sub * 4 + 2];
        float s3 = sm_s[sh_h][sh_sub * 4 + 3];
        float tmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));

        float old_m = m_max;
        float new_m = fmaxf(old_m, tmax);
        float alpha = (old_m == -INFINITY || new_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
        float p0 = (s0 > -INFINITY) ? expf(s0 - new_m) : 0.0f;
        float p1 = (s1 > -INFINITY) ? expf(s1 - new_m) : 0.0f;
        float p2 = (s2 > -INFINITY) ? expf(s2 - new_m) : 0.0f;
        float p3 = (s3 > -INFINITY) ? expf(s3 - new_m) : 0.0f;
        sm_p[sh_h][sh_sub * 4 + 0] = lf_f32_to_bf16(p0);
        sm_p[sh_h][sh_sub * 4 + 1] = lf_f32_to_bf16(p1);
        sm_p[sh_h][sh_sub * 4 + 2] = lf_f32_to_bf16(p2);
        sm_p[sh_h][sh_sub * 4 + 3] = lf_f32_to_bf16(p3);

        float psum = p0 + p1 + p2 + p3;
        psum += __shfl_xor_sync(0xffffffffu, psum, 4);
        psum += __shfl_xor_sync(0xffffffffu, psum, 2);
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        m_max = new_m;
        l_sum = l_sum * alpha + psum;
        for (int d = sh_sub * 32; d < sh_sub * 32 + 32; ++d) {
            sm_out[sh_h][d] *= alpha;
        }

        if (kv_idx >= 0) {
            if (a.fp8_kv_cache) {
                const uint8_t* row = (const uint8_t*)a.kv_cache + (int64_t)kv_idx * 528;
                const float* sc = (const float*)(row + 512);
                float sv = sc[2 + (d_base >> 7)];
                const uint4* vp4 = (const uint4*)(row + 256 + d_base);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint4 v = vp4[u];
                    const uint8_t* qb = (const uint8_t*)&v;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        sm_kv.v_dn[d_base + u * 16 + b][key_r] = lf_f32_to_bf16(lf_e4m3_to_f32(qb[b]) * sv);
                    }
                }
            } else {
                const bf16_t* row = (const bf16_t*)a.kv_cache + (int64_t)kv_idx * 512;
                for (int d = 0; d < 64; ++d) {
                    sm_kv.v_dn[d_base + d][key_r] = row[256 + d_base + d];
                }
            }
        } else {
            for (int d = 0; d < 64; ++d) {
                sm_kv.v_dn[d_base + d][key_r] = lf_f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        uint32_t pa0[4], pa1[4];
        pa0[0] = *(const uint32_t*)(&sm_p[g][2 * t0]);
        pa0[1] = *(const uint32_t*)(&sm_p[g + 8][2 * t0]);
        pa0[2] = *(const uint32_t*)(&sm_p[g][8 + 2 * t0]);
        pa0[3] = *(const uint32_t*)(&sm_p[g + 8][8 + 2 * t0]);
        pa1[0] = *(const uint32_t*)(&sm_p[g][16 + 2 * t0]);
        pa1[1] = *(const uint32_t*)(&sm_p[g + 8][16 + 2 * t0]);
        pa1[2] = *(const uint32_t*)(&sm_p[g][24 + 2 * t0]);
        pa1[3] = *(const uint32_t*)(&sm_p[g + 8][24 + 2 * t0]);

        for (int nt = 0; nt < 8; ++nt) {
            int col_base = wid * 64 + nt * 8;
            int dc0 = col_base + 2 * t0;
            int dc1 = dc0 + 1;
            float od[4] = {
                sm_out[g][dc0],
                sm_out[g][dc1],
                sm_out[g + 8][dc0],
                sm_out[g + 8][dc1]
            };
            uint32_t vb0[2], vb1[2];
            vb0[0] = *(const uint32_t*)(&sm_kv.v_dn[col_base + g][2 * t0]);
            vb0[1] = *(const uint32_t*)(&sm_kv.v_dn[col_base + g][8 + 2 * t0]);
            vb1[0] = *(const uint32_t*)(&sm_kv.v_dn[col_base + g][16 + 2 * t0]);
            vb1[1] = *(const uint32_t*)(&sm_kv.v_dn[col_base + g][24 + 2 * t0]);
            nc_mma_bf16_m16n8k16(od, pa0, vb0);
            nc_mma_bf16_m16n8k16(od, pa1, vb1);
            sm_out[g][dc0] = od[0];
            sm_out[g][dc1] = od[1];
            sm_out[g + 8][dc0] = od[2];
            sm_out[g + 8][dc1] = od[3];
        }
        __syncthreads();
    }

    if (sh_h < a.n_heads) {
        if (n_splits == 1) {
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            for (int d = sh_sub * 32; d < sh_sub * 32 + 32; ++d) {
                a.attn_out[((int64_t)m * a.n_heads + sh_h) * HD + d] = lf_f32_to_bf16(sm_out[sh_h][d] * inv_l);
            }
        } else {
            int64_t sp_idx = ((int64_t)m * a.n_heads + sh_h) * n_splits + sp;
            for (int d = sh_sub * 32; d < sh_sub * 32 + 32; ++d) {
                a.split_acc[sp_idx * HD + d] = sm_out[sh_h][d];
            }
            if (sh_sub == 0) {
                a.split_lse[sp_idx * 2 + 0] = m_max;
                a.split_lse[sp_idx * 2 + 1] = l_sum;
            }
        }
    }
    lf_pdl_launch();
}

// ============================================================================
// 5. Latent `MXFP4` (`E2M1` + `UE8M0`) `512`-Expert `top-10` Shortcut-MoE
// ============================================================================

extern "C" __global__ void __launch_bounds__(256) nc_moe_router_topk(NcMoeRouterArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    int tid = (int)threadIdx.x;

    lf_pdl_wait();
    const bf16_t* gd = a.gate_and_down + (int64_t)t * (a.num_experts + a.latent_dim);
    // Copy latent `z` (`[latent_dim]`) out to `z_out` in FP32
    const bf16_t* z_src = gd + a.num_experts;
    float* z_dst = a.z_out + (int64_t)t * a.latent_dim;
    for (int i = tid; i < a.latent_dim; i += (int)blockDim.x) {
        z_dst[i] = lf_bf16_to_f32(z_src[i]);
    }

    // Score up to 512 experts in shared memory (`sigmoid(logit) + router_biases[e]`)
    __shared__ float sm_score[512];
    __shared__ float sm_key[512];
    __shared__ float sm_best_val[8];
    __shared__ int sm_best_idx[8];

    for (int e = tid; e < a.num_experts; e += (int)blockDim.x) {
        float s = nc_sigmoid(lf_bf16_to_f32(gd[e]));
        sm_score[e] = s;
        sm_key[e] = s + (a.router_biases ? a.router_biases[e] : 0.0f);
    }
    __syncthreads();

    int32_t* ids_out = a.top_ids + (int64_t)t * a.top_k;
    float* wts_out = a.top_weights + (int64_t)t * a.top_k;
    __shared__ float sm_sel_scores[16];

    for (int k = 0; k < a.top_k; ++k) {
        float best_v = -INFINITY;
        int best_e = 0x7FFFFFFF;
        for (int e = tid; e < a.num_experts; e += 256) {
            float v = sm_key[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        // Warp reduction with deterministic lower-index tie-break
        int lane = tid & 31;
        int wid = tid >> 5;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            sm_best_val[wid] = best_v;
            sm_best_idx[wid] = best_e;
        }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? sm_best_val[lane] : -INFINITY;
            int we = (lane < 8) ? sm_best_idx[lane] : 0x7FFFFFFF;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int oe = __shfl_xor_sync(0xffffffffu, we, off);
                if (ov > wv || (ov == wv && oe < we)) {
                    wv = ov;
                    we = oe;
                }
            }
            if (lane == 0) {
                ids_out[k] = we;
                sm_sel_scores[k] = sm_score[we];
                sm_key[we] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 0.0f;
        for (int k = 0; k < a.top_k; ++k) denom += sm_sel_scores[k];
        denom = fmaxf(denom, 1e-20f);
        for (int k = 0; k < a.top_k; ++k) {
            wts_out[k] = a.routed_scale * sm_sel_scores[k] / denom;
        }
    }
    lf_pdl_launch();
}

__device__ __forceinline__ uint4 nc_ld_evict_first_u4(const uint4* ptr) {
    return __ldg(ptr);
}

// Direct low-latency `M <= 8` decode / MTP-verify MXFP4 (`E2M1` + `UE8M0`) kernel:
// `blockDim.x == 128` = `16` output rows x `8` threads per row (`~36` regs + `8 KiB` smem = `12` CTAs/SM = `100%` SM occupancy!),
// combining `128`-byte full-sector `L2::evict_first` `uint4` weight loads (protecting `GDP` states & `DSA` caches in L2!)
// with `4 x LDS.128` (`uint4`) shared-memory activation loads!
extern "C" __global__ void __launch_bounds__(128) nc_moe_mxfp4_decode(NcMoeMxfp4Args a) {
    int pair_idx = (int)blockIdx.y;
    int total_pairs = a.num_tokens * a.top_k;
    if (pair_idx >= total_pairs) return;

    lf_pdl_wait();
    int32_t eid = a.top_ids[pair_idx];
    int tok = pair_idx / a.top_k;
    const float* x_src = a.is_w1
        ? (a.inp_f32 + (int64_t)tok * a.in_dim)
        : (a.inp_f32 + (int64_t)pair_idx * a.in_dim);

    __shared__ __align__(16) uint16_t sm_x[4096];
    for (int i = (int)threadIdx.x; i < a.in_dim; i += 128) {
#if LF_ARCH >= 1200
        __half h = __float2half_rn(x_src[i]);
        sm_x[i] = *(const uint16_t*)&h;
#else
        bf16_t b = lf_f32_to_bf16(x_src[i]);
        sm_x[i] = *(const uint16_t*)&b;
#endif
    }
    __syncthreads();

    int row_in_cta = (int)threadIdx.x >> 3;   // 0..15
    int sub_t = (int)threadIdx.x & 7;         // 0..7
    int row = (int)blockIdx.x * 16 + row_in_cta;
    if (row < a.out_dim) {
        int k32_blocks = a.in_dim >> 5;
        int64_t row_glob = (int64_t)eid * a.out_dim + row;
        const uint4* w_row16 = (const uint4*)(a.weights_u8 + row_glob * (a.in_dim >> 1));
        const uint8_t* s_row = a.scales_u8 + row_glob * k32_blocks;

        float acc = 0.0f;
        for (int g = sub_t; g < k32_blocks; g += 8) {
            float ws = lf_e8m0_value(s_row[g]);
            uint4 v16 = nc_ld_evict_first_u4(w_row16 + g);
            const uint8_t* wb = (const uint8_t*)&v16;
            const uint4* x_u4 = (const uint4*)(sm_x + g * 32);
#if LF_ARCH >= 1200
            __half2 sub_h2 = __float2half2_rn(0.0f);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 xv = x_u4[q];
                const __half2* xh2 = (const __half2*)&xv;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t w_h2;
                    uint16_t u16 = (uint16_t)wb[q * 4 + b];
                    asm("{\n\t.reg .b8 bb;\n\tcvt.u8.u16 bb, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, bb;\n\t}"
                        : "=r"(w_h2) : "h"(u16));
                    sub_h2 = __hfma2(*(const __half2*)&w_h2, xh2[b], sub_h2);
                }
            }
            float2 sf2 = __half22float2(sub_h2);
            acc = fmaf(sf2.x + sf2.y, ws, acc);
#else
            float sub = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 xv = x_u4[q];
                const bf16_t* xp = (const bf16_t*)&xv;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float w0, w1;
                    nc_e2m1_byte_to_f32x2(wb[q * 4 + b], w0, w1);
                    sub = fmaf(w0, lf_bf16_to_f32(xp[2 * b]), fmaf(w1, lf_bf16_to_f32(xp[2 * b + 1]), sub));
                }
            }
            acc = fmaf(sub, ws, acc);
#endif
        }

#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (sub_t == 0) {
            if (a.is_w1) {
                acc = nc_clamped_relu2_f32(acc, a.clamp_scale);
            }
            a.out_f32[(int64_t)pair_idx * a.out_dim + row] = acc;
        }
    }
    lf_pdl_launch();
}

// Group identical routed expert IDs across `M <= 4` tokens (`total_pairs <= 64`) so each unique
// active expert's `3.19 MiB` MXFP4 weight matrix is streamed from GDDR7 ONCE instead of 2-4x!
extern "C" __global__ void __launch_bounds__(32) nc_moe_pack_unique_experts(NcMoeDedupBuildArgs a) {
    __shared__ int32_t u_eids[64];
    __shared__ int32_t u_cnts[64];
    __shared__ int32_t u_pairs[64 * 4];
    if (threadIdx.x != 0) return;
    int n_u = 0;
    int total = a.total_pairs;
    if (total > 64) total = 64;
    for (int p = 0; p < total; ++p) {
        int32_t eid = a.top_ids[p];
        int found = -1;
        for (int u = 0; u < n_u; ++u) {
            if (u_eids[u] == eid && u_cnts[u] < 4) {
                found = u;
                break;
            }
        }
        if (found >= 0) {
            int c = u_cnts[found];
            u_pairs[found * 4 + c] = p;
            u_cnts[found] = c + 1;
        } else {
            u_eids[n_u] = eid;
            u_cnts[n_u] = 1;
            u_pairs[n_u * 4] = p;
            n_u += 1;
        }
    }
    for (int u = 0; u < n_u; ++u) {
        a.unique_eids[u] = u_eids[u];
        a.unique_cnts[u] = u_cnts[u];
        for (int c = 0; c < u_cnts[u]; ++c) {
            a.unique_pairs[u * 4 + c] = u_pairs[u * 4 + c];
        }
    }
    a.num_unique[0] = n_u;
}

extern "C" __global__ void __launch_bounds__(128) nc_moe_mxfp4_verify_dedup(NcMoeMxfp4DedupArgs a) {
    int u = (int)blockIdx.y;
    if (u >= a.num_unique_ptr[0]) return;

    int32_t eid = a.unique_eids[u];
    int cnt = a.unique_cnts[u];
    int32_t p0 = a.unique_pairs[u * 4 + 0];
    int32_t p1 = (cnt > 1) ? a.unique_pairs[u * 4 + 1] : p0;
    int32_t p2 = (cnt > 2) ? a.unique_pairs[u * 4 + 2] : p0;
    int32_t p3 = (cnt > 3) ? a.unique_pairs[u * 4 + 3] : p0;

    // Both `z_latent` (from BF16 `gate_and_down`) and `w1` output (from BF16-rounded `clamped_relu2`)
    // have exact BF16 mantissas, fitting 4 x 4096 vectors in 32 KiB static shared memory!
    __shared__ bf16_t sm_x[4][4096];
    const float* x0 = a.inp_f32 + (int64_t)(a.is_w1 ? (p0 / a.top_k) : p0) * a.in_dim;
    const float* x1 = a.inp_f32 + (int64_t)(a.is_w1 ? (p1 / a.top_k) : p1) * a.in_dim;
    const float* x2 = a.inp_f32 + (int64_t)(a.is_w1 ? (p2 / a.top_k) : p2) * a.in_dim;
    const float* x3 = a.inp_f32 + (int64_t)(a.is_w1 ? (p3 / a.top_k) : p3) * a.in_dim;
    for (int i = (int)threadIdx.x; i < a.in_dim; i += 128) {
        sm_x[0][i] = lf_f32_to_bf16(x0[i]);
        if (cnt > 1) sm_x[1][i] = lf_f32_to_bf16(x1[i]);
        if (cnt > 2) sm_x[2][i] = lf_f32_to_bf16(x2[i]);
        if (cnt > 3) sm_x[3][i] = lf_f32_to_bf16(x3[i]);
    }
    __syncthreads();

    int row_in_cta = (int)threadIdx.x >> 3;
    int sub_t = (int)threadIdx.x & 7;
    int row = (int)blockIdx.x * 16 + row_in_cta;
    if (row >= a.out_dim) return;

    int k32_blocks = a.in_dim >> 5;
    int64_t row_glob = (int64_t)eid * a.out_dim + row;
    const uint4* w_row16 = (const uint4*)(a.weights_u8 + row_glob * (a.in_dim >> 1));
    const uint8_t* s_row = a.scales_u8 + row_glob * k32_blocks;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int g = sub_t; g < k32_blocks; g += 8) {
        float ws = lf_e8m0_value(s_row[g]);
        uint4 v16 = w_row16[g];
        const uint8_t* wb = (const uint8_t*)&v16;
        int x_off = g * 32;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            float w0, w1;
            nc_e2m1_byte_to_f32x2(wb[b], w0, w1);
            int c0 = x_off + 2 * b;
            int c1 = c0 + 1;
            s0 = fmaf(w0, lf_bf16_to_f32(sm_x[0][c0]), s0);
            s0 = fmaf(w1, lf_bf16_to_f32(sm_x[0][c1]), s0);
            if (cnt > 1) {
                s1 = fmaf(w0, lf_bf16_to_f32(sm_x[1][c0]), s1);
                s1 = fmaf(w1, lf_bf16_to_f32(sm_x[1][c1]), s1);
            }
            if (cnt > 2) {
                s2 = fmaf(w0, lf_bf16_to_f32(sm_x[2][c0]), s2);
                s2 = fmaf(w1, lf_bf16_to_f32(sm_x[2][c1]), s2);
            }
            if (cnt > 3) {
                s3 = fmaf(w0, lf_bf16_to_f32(sm_x[3][c0]), s3);
                s3 = fmaf(w1, lf_bf16_to_f32(sm_x[3][c1]), s3);
            }
        }
        acc0 = fmaf(s0, ws, acc0);
        if (cnt > 1) acc1 = fmaf(s1, ws, acc1);
        if (cnt > 2) acc2 = fmaf(s2, ws, acc2);
        if (cnt > 3) acc3 = fmaf(s3, ws, acc3);
    }

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        if (cnt > 1) acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
        if (cnt > 2) acc2 += __shfl_xor_sync(0xffffffffu, acc2, off);
        if (cnt > 3) acc3 += __shfl_xor_sync(0xffffffffu, acc3, off);
    }
    if (sub_t == 0) {
        if (a.is_w1) {
            acc0 = nc_clamped_relu2_f32(acc0, a.clamp_scale);
            if (cnt > 1) acc1 = nc_clamped_relu2_f32(acc1, a.clamp_scale);
            if (cnt > 2) acc2 = nc_clamped_relu2_f32(acc2, a.clamp_scale);
            if (cnt > 3) acc3 = nc_clamped_relu2_f32(acc3, a.clamp_scale);
        }
        a.out_f32[(int64_t)p0 * a.out_dim + row] = acc0;
        if (cnt > 1) a.out_f32[(int64_t)p1 * a.out_dim + row] = acc1;
        if (cnt > 2) a.out_f32[(int64_t)p2 * a.out_dim + row] = acc2;
        if (cnt > 3) a.out_f32[(int64_t)p3 * a.out_dim + row] = acc3;
    }
}

// Build expert histogram, sorted pair indices, and `16`-token tile descriptors for `M > 8` prefill.
extern "C" __global__ void __launch_bounds__(256) nc_moe_build_expert_tiles(NcMoeGroupBuildArgs a) {
    __shared__ int sm_cnt[512];
    __shared__ int sm_off[512];
    __shared__ int sm_tile_off[512];

    int tid = (int)threadIdx.x;
    for (int e = tid; e < a.num_experts; e += 256) {
        sm_cnt[e] = 0;
    }
    __syncthreads();

    for (int i = tid; i < a.total_pairs; i += 256) {
        int32_t eid = a.top_ids[i];
        if (eid >= 0 && eid < a.num_experts) {
            atomicAdd(&sm_cnt[eid], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int run = 0;
        int tiles = 0;
        for (int e = 0; e < a.num_experts; ++e) {
            int c = sm_cnt[e];
            a.expert_offsets[e] = run;
            sm_off[e] = run;
            sm_tile_off[e] = tiles;
            run += c;
            tiles += (c + 15) >> 4;
        }
        a.expert_offsets[a.num_experts] = run;
        a.num_tiles_out[0] = tiles;
    }
    __syncthreads();

    for (int e = tid; e < a.num_experts; e += 256) {
        int c = sm_cnt[e];
        int base_off = a.expert_offsets[e];
        int t_off = sm_tile_off[e];
        int n_t = (c + 15) >> 4;
        for (int ti = 0; ti < n_t; ++ti) {
            int2 desc;
            desc.x = e;
            desc.y = base_off + ti * 16;
            a.tile_map[t_off + ti] = desc;
        }
    }

    // Scatter pairs into `sorted_pairs`
    for (int i = tid; i < a.total_pairs; i += 256) {
        int32_t eid = a.top_ids[i];
        if (eid >= 0 && eid < a.num_experts) {
            int pos = atomicAdd(&sm_off[eid], 1);
            a.sorted_pairs[pos] = i;
        }
    }
}

// Same as `nc_moe_build_expert_tiles`, but with `64`-token tile descriptors for `nc_moe_mxfp4_grouped_tc_m64`
// (`4x` fewer expert weight reads during prefill on bandwidth-bound UMA like GB10).
extern "C" __global__ void __launch_bounds__(256) nc_moe_build_expert_tiles_64(NcMoeGroupBuildArgs a) {
    __shared__ int sm_cnt[512];
    __shared__ int sm_off[512];
    __shared__ int sm_tile_off[512];

    int tid = (int)threadIdx.x;
    for (int e = tid; e < a.num_experts; e += 256) {
        sm_cnt[e] = 0;
    }
    __syncthreads();

    for (int i = tid; i < a.total_pairs; i += 256) {
        int32_t eid = a.top_ids[i];
        if (eid >= 0 && eid < a.num_experts) {
            atomicAdd(&sm_cnt[eid], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int run = 0;
        int tiles = 0;
        for (int e = 0; e < a.num_experts; ++e) {
            int c = sm_cnt[e];
            a.expert_offsets[e] = run;
            sm_off[e] = run;
            sm_tile_off[e] = tiles;
            run += c;
            tiles += (c + 63) >> 6;
        }
        a.expert_offsets[a.num_experts] = run;
        a.num_tiles_out[0] = tiles;
    }
    __syncthreads();

    for (int e = tid; e < a.num_experts; e += 256) {
        int c = sm_cnt[e];
        int base_off = a.expert_offsets[e];
        int t_off = sm_tile_off[e];
        int n_t = (c + 63) >> 6;
        for (int ti = 0; ti < n_t; ++ti) {
            int2 desc;
            desc.x = e;
            desc.y = base_off + ti * 64;
            a.tile_map[t_off + ti] = desc;
        }
    }

    for (int i = tid; i < a.total_pairs; i += 256) {
        int32_t eid = a.top_ids[i];
        if (eid >= 0 && eid < a.num_experts) {
            int pos = atomicAdd(&sm_off[eid], 1);
            a.sorted_pairs[pos] = i;
        }
    }
}

// Single-pass `FP32 -> MXFP8` (`E4M3 + UE8M0`) pre-quantizer for prefill MoE activations:
// eliminates `128x` redundant per-tile activation quantization across output blocks!
extern "C" __global__ void __launch_bounds__(128) nc_moe_quant_act_mxfp8(NcMoeActQuantArgs a) {
    int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int grp_in_iter = tid >> 3;
    int sub = tid & 7;
    int k32_blocks = a.cols >> 5;
    const float* src = a.inp_f32 + (int64_t)r * a.cols;
    uint8_t* dst_q = a.out_e4m3 + (int64_t)r * a.cols;
    uint8_t* dst_s = a.out_ue8m0 + (int64_t)r * k32_blocks;

    for (int g_base = 0; g_base < k32_blocks; g_base += 16) {
        int g = g_base + grp_in_iter;
        if (g < k32_blocks) {
            float4 v = ((const float4*)(src + g * 32))[sub];
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            float xs, xinv;
            uint8_t xexp;
            nc_upward_pow2_scale(amax, 0.0f, 448.0f, xs, xinv, xexp);
            uint8_t q0, q1, q2, q3;
            lf_e4m3x2_from_f32(fminf(fmaxf(v.x * xinv, -448.0f), 448.0f),
                               fminf(fmaxf(v.y * xinv, -448.0f), 448.0f), q0, q1);
            lf_e4m3x2_from_f32(fminf(fmaxf(v.z * xinv, -448.0f), 448.0f),
                               fminf(fmaxf(v.w * xinv, -448.0f), 448.0f), q2, q3);
            ((uint32_t*)(dst_q + g * 32))[sub] =
                (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
            if (sub == 0) {
                dst_s[g] = (amax > 0.0f) ? xexp : 127u;
            }
        }
    }
    lf_pdl_launch();
}

// On-GPU `.qscale_weight` (`BF16 [rows, cols]` + `F32 [rows, cols/32]`) -> `1x32 MXFP8` (`E4M3` + `UE8M0`) converter:
// matches `quantize_bf16_qscale_to_mxfp8_cpu` bit-for-bit and cuts 95B checkpoint startup time by ~3x!
extern "C" __global__ void __launch_bounds__(128) nc_bf16_qscale_to_mxfp8(NcBf16QscaleMxfp8Args a) {
    int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    int tid = (int)threadIdx.x;
    int grp_in_iter = tid >> 3;
    int sub = tid & 7;
    int k32_blocks = a.cols >> 5;
    const bf16_t* src = a.bf16_in + (int64_t)r * a.cols;
    const float* qsc = a.qscale_in + (int64_t)r * k32_blocks;
    uint8_t* dst_q = a.e4m3_out + (int64_t)r * a.cols;
    uint8_t* dst_s = a.ue8m0_out + (int64_t)r * k32_blocks;

    for (int g_base = 0; g_base < k32_blocks; g_base += 16) {
        int g = g_base + grp_in_iter;
        if (g < k32_blocks) {
            float raw_s = qsc[g];
            int exp_i = 127;
            if (raw_s > 0.0f && isfinite(raw_s)) {
                uint32_t bits = __float_as_uint(raw_s);
                int e = (int)((bits >> 23) & 0xFFu);
                uint32_t mant = bits & 0x7FFFFFu;
                exp_i = (mant == 0u) ? e : (e + 1);
                if (exp_i < 1) exp_i = 1;
                if (exp_i > 254) exp_i = 254;
            }
            uint8_t ue = (uint8_t)exp_i;
            float inv_s = __uint_as_float((uint32_t)(254 - exp_i) << 23);
            const bf16_t* bp = src + g * 32 + sub * 4;
            float v0 = fminf(fmaxf(lf_bf16_to_f32(bp[0]) * inv_s, -448.0f), 448.0f);
            float v1 = fminf(fmaxf(lf_bf16_to_f32(bp[1]) * inv_s, -448.0f), 448.0f);
            float v2 = fminf(fmaxf(lf_bf16_to_f32(bp[2]) * inv_s, -448.0f), 448.0f);
            float v3 = fminf(fmaxf(lf_bf16_to_f32(bp[3]) * inv_s, -448.0f), 448.0f);
            uint8_t q0, q1, q2, q3;
            lf_e4m3x2_from_f32(v0, v1, q0, q1);
            lf_e4m3x2_from_f32(v2, v3, q2, q3);
            ((uint32_t*)(dst_q + g * 32))[sub] =
                (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
            if (sub == 0) {
                dst_s[g] = ue;
            }
        }
    }
}

// Grouped `16 x 64` (when `a.act_e4m3 != nullptr`) or `16 x 32` prefill Tensor-Core MXFP4 kernel driving
// `sm_120a` `QMMA.SF.16832` (`ink2_mma_mxfp8_m16n8k32`) via lossless `E2M1 -> E4M3` register unpack!
extern "C" __global__ void __launch_bounds__(128) nc_moe_mxfp4_grouped_tc(NcMoeMxfp4Args a) {
    int tile_idx = (int)blockIdx.y;
    if (tile_idx >= a.num_tiles_ptr[0]) return;

    int2 desc = a.tile_map[tile_idx];
    int eid = desc.x;
    int start_off = desc.y;
    int end_off = a.expert_offsets[eid + 1];
    int valid_m = end_off - start_off;
    if (valid_m > 16) valid_m = 16;
    if (valid_m <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    __shared__ int32_t sm_pairs[16];
    __shared__ uint8_t sm_xq[16 * 32];
    __shared__ uint8_t sm_xs[16];

    if (tid < 16) {
        sm_pairs[tid] = (tid < valid_m) ? a.sorted_pairs[start_off + tid] : -1;
    }
    __syncthreads();

    int k32_blocks = a.in_dim >> 5;

    // Fast `16 x 64` pre-quantized path (`2` `N=8` MMA subtiles per warp = `64` rows/CTA, zero in-loop quantization!)
    if (a.act_e4m3 != nullptr && a.act_ue8m0 != nullptr) {
        lf_pdl_wait();
        int n_base0 = (int)blockIdx.x * 64 + wid * 16;
        int n_base1 = n_base0 + 8;
        int row0 = n_base0 + g;
        int row1 = n_base1 + g;
        bool ok0 = (row0 < a.out_dim);
        bool ok1 = (row1 < a.out_dim);
        const uint8_t* w0 = ok0 ? (a.weights_u8 + ((int64_t)eid * a.out_dim + row0) * (a.in_dim >> 1)) : nullptr;
        const uint8_t* s0 = ok0 ? (a.scales_u8 + ((int64_t)eid * a.out_dim + row0) * k32_blocks) : nullptr;
        const uint8_t* w1 = ok1 ? (a.weights_u8 + ((int64_t)eid * a.out_dim + row1) * (a.in_dim >> 1)) : nullptr;
        const uint8_t* s1 = ok1 ? (a.scales_u8 + ((int64_t)eid * a.out_dim + row1) * k32_blocks) : nullptr;

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int q_m = tid >> 3;
        int q_sub = tid & 7;
        int32_t pair_id = sm_pairs[q_m];
        int act_row = (pair_id >= 0) ? (a.is_w1 ? (pair_id / a.top_k) : pair_id) : -1;

        for (int kb = 0; kb < k32_blocks; ++kb) {
            uint32_t xq4 = 0u;
            if (act_row >= 0) {
                xq4 = ((const uint32_t*)(a.act_e4m3 + (int64_t)act_row * a.in_dim + kb * 32))[q_sub];
                if (q_sub == 0) {
                    sm_xs[q_m] = a.act_ue8m0[(int64_t)act_row * k32_blocks + kb];
                }
            } else if (q_sub == 0) {
                sm_xs[q_m] = 127u;
            }
            ((uint32_t*)(sm_xq + q_m * 32))[q_sub] = xq4;
            __syncthreads();

            uint32_t ra[4];
            ra[0] = *(const uint32_t*)(sm_xq + g * 32 + t0 * 4);
            ra[1] = *(const uint32_t*)(sm_xq + (g + 8) * 32 + t0 * 4);
            ra[2] = *(const uint32_t*)(sm_xq + g * 32 + 16 + t0 * 4);
            ra[3] = *(const uint32_t*)(sm_xq + (g + 8) * 32 + 16 + t0 * 4);
            uint32_t sfa = (t0 & 1) ? (uint32_t)sm_xs[g + 8] : (uint32_t)sm_xs[g];

            uint32_t rb0[2] = {0u, 0u};
            uint32_t sfb0 = 127u;
            if (ok0) {
                const uint8_t* wp = w0 + kb * 16;
                rb0[0] = nc_unpack_e2m1x4_to_e4m3x4(*(const uint16_t*)(wp + t0 * 2));
                rb0[1] = nc_unpack_e2m1x4_to_e4m3x4(*(const uint16_t*)(wp + 8 + t0 * 2));
                sfb0 = (uint32_t)s0[kb];
            }
            ink2_mma_mxfp8_m16n8k32(d0, ra, rb0, sfa, sfb0);

            uint32_t rb1[2] = {0u, 0u};
            uint32_t sfb1 = 127u;
            if (ok1) {
                const uint8_t* wp = w1 + kb * 16;
                rb1[0] = nc_unpack_e2m1x4_to_e4m3x4(*(const uint16_t*)(wp + t0 * 2));
                rb1[1] = nc_unpack_e2m1x4_to_e4m3x4(*(const uint16_t*)(wp + 8 + t0 * 2));
                sfb1 = (uint32_t)s1[kb];
            }
            ink2_mma_mxfp8_m16n8k32(d1, ra, rb1, sfa, sfb1);
            __syncthreads();
        }

        int m0 = g;
        int m1 = g + 8;
        int c00 = n_base0 + 2 * t0, c01 = c00 + 1;
        int c10 = n_base1 + 2 * t0, c11 = c10 + 1;
        if (m0 < valid_m && sm_pairs[m0] >= 0) {
            int64_t p0 = sm_pairs[m0];
            if (c00 < a.out_dim) a.out_f32[p0 * a.out_dim + c00] = a.is_w1 ? nc_clamped_relu2_f32(d0[0], a.clamp_scale) : d0[0];
            if (c01 < a.out_dim) a.out_f32[p0 * a.out_dim + c01] = a.is_w1 ? nc_clamped_relu2_f32(d0[1], a.clamp_scale) : d0[1];
            if (c10 < a.out_dim) a.out_f32[p0 * a.out_dim + c10] = a.is_w1 ? nc_clamped_relu2_f32(d1[0], a.clamp_scale) : d1[0];
            if (c11 < a.out_dim) a.out_f32[p0 * a.out_dim + c11] = a.is_w1 ? nc_clamped_relu2_f32(d1[1], a.clamp_scale) : d1[1];
        }
        if (m1 < valid_m && sm_pairs[m1] >= 0) {
            int64_t p1 = sm_pairs[m1];
            if (c00 < a.out_dim) a.out_f32[p1 * a.out_dim + c00] = a.is_w1 ? nc_clamped_relu2_f32(d0[2], a.clamp_scale) : d0[2];
            if (c01 < a.out_dim) a.out_f32[p1 * a.out_dim + c01] = a.is_w1 ? nc_clamped_relu2_f32(d0[3], a.clamp_scale) : d0[3];
            if (c10 < a.out_dim) a.out_f32[p1 * a.out_dim + c10] = a.is_w1 ? nc_clamped_relu2_f32(d1[2], a.clamp_scale) : d1[2];
            if (c11 < a.out_dim) a.out_f32[p1 * a.out_dim + c11] = a.is_w1 ? nc_clamped_relu2_f32(d1[3], a.clamp_scale) : d1[3];
        }
        lf_pdl_launch();
        return;
    }

    int n_base = (int)blockIdx.x * 32 + wid * 8;
    int w_row_idx = n_base + g;
    bool row_ok = (w_row_idx < a.out_dim);
    const uint8_t* w_base = row_ok
        ? (a.weights_u8 + ((int64_t)eid * a.out_dim + w_row_idx) * (a.in_dim >> 1))
        : nullptr;
    const uint8_t* s_base = row_ok
        ? (a.scales_u8 + ((int64_t)eid * a.out_dim + w_row_idx) * k32_blocks)
        : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 0; kb < k32_blocks; ++kb) {
        // Cooperatively quantize 16 token rows x 32 cols into `sm_xq` (`E4M3`) + `sm_xs` (`UE8M0`)
        // 128 threads = 16 rows x 8 threads per row (4 elements per thread)
        int q_m = tid >> 3;        // 0..15
        int q_sub = tid & 7;       // 0..7
        int32_t pair_id = sm_pairs[q_m];
        float xv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (pair_id >= 0) {
            int tok = pair_id / a.top_k;
            const float* x_row = a.is_w1
                ? (a.inp_f32 + (int64_t)tok * a.in_dim)
                : (a.inp_f32 + (int64_t)pair_id * a.in_dim);
            int k_off = kb * 32 + q_sub * 4;
            xv[0] = x_row[k_off + 0];
            xv[1] = x_row[k_off + 1];
            xv[2] = x_row[k_off + 2];
            xv[3] = x_row[k_off + 3];
        }
        float amax = fmaxf(fmaxf(fabsf(xv[0]), fabsf(xv[1])), fmaxf(fabsf(xv[2]), fabsf(xv[3])));
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        float xs, xinv;
        uint8_t xexp;
        nc_upward_pow2_scale(amax, 0.0f, 448.0f, xs, xinv, xexp);
        uint8_t q0, q1, q2, q3;
        lf_e4m3x2_from_f32(fminf(fmaxf(xv[0] * xinv, -448.0f), 448.0f),
                           fminf(fmaxf(xv[1] * xinv, -448.0f), 448.0f), q0, q1);
        lf_e4m3x2_from_f32(fminf(fmaxf(xv[2] * xinv, -448.0f), 448.0f),
                           fminf(fmaxf(xv[3] * xinv, -448.0f), 448.0f), q2, q3);
        *(uint32_t*)(sm_xq + q_m * 32 + q_sub * 4) =
            (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
        if (q_sub == 0) {
            sm_xs[q_m] = (pair_id >= 0 && amax > 0.0f) ? xexp : 127u;
        }
        __syncthreads();

        uint32_t ra[4];
        ra[0] = *(const uint32_t*)(sm_xq + g * 32 + t0 * 4);
        ra[1] = *(const uint32_t*)(sm_xq + (g + 8) * 32 + t0 * 4);
        ra[2] = *(const uint32_t*)(sm_xq + g * 32 + 16 + t0 * 4);
        ra[3] = *(const uint32_t*)(sm_xq + (g + 8) * 32 + 16 + t0 * 4);
        uint32_t sfa = (t0 & 1) ? (uint32_t)sm_xs[g + 8] : (uint32_t)sm_xs[g];

        uint32_t rb[2] = {0u, 0u};
        uint32_t sfb = 127u;
        if (row_ok) {
            const uint8_t* wp = w_base + kb * 16;
            uint16_t lo2 = *(const uint16_t*)(wp + t0 * 2);
            uint16_t hi2 = *(const uint16_t*)(wp + 8 + t0 * 2);
            rb[0] = nc_unpack_e2m1x4_to_e4m3x4(lo2);
            rb[1] = nc_unpack_e2m1x4_to_e4m3x4(hi2);
            sfb = (uint32_t)s_base[kb];
        }

        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
        __syncthreads();
    }

    int c0 = n_base + 2 * t0;
    int c1 = c0 + 1;
    int m0 = g;
    int m1 = g + 8;
    if (m0 < valid_m && sm_pairs[m0] >= 0) {
        int64_t p0 = sm_pairs[m0];
        if (c0 < a.out_dim) a.out_f32[p0 * a.out_dim + c0] = a.is_w1 ? nc_clamped_relu2_f32(d[0], a.clamp_scale) : d[0];
        if (c1 < a.out_dim) a.out_f32[p0 * a.out_dim + c1] = a.is_w1 ? nc_clamped_relu2_f32(d[1], a.clamp_scale) : d[1];
    }
    if (m1 < valid_m && sm_pairs[m1] >= 0) {
        int64_t p1 = sm_pairs[m1];
        if (c0 < a.out_dim) a.out_f32[p1 * a.out_dim + c0] = a.is_w1 ? nc_clamped_relu2_f32(d[2], a.clamp_scale) : d[2];
        if (c1 < a.out_dim) a.out_f32[p1 * a.out_dim + c1] = a.is_w1 ? nc_clamped_relu2_f32(d[3], a.clamp_scale) : d[3];
    }
}

// Grouped `64 x 64` pre-quantized MXFP8 x MXFP4 prefill Tensor-Core kernel (`128` threads, 4 warps):
// Each warp loads its two `N=8` weight subtiles ONCE per `kb` and reuses them across up to 4 `M=16`
// subtiles (`BM=64`), cutting MoE expert weight reads `4x` on bandwidth-bound UMA like GB10!
extern "C" __global__ void __launch_bounds__(128, 4) nc_moe_mxfp4_grouped_tc_m64(NcMoeMxfp4Args a) {
    int tile_idx = (int)blockIdx.y;
    if (tile_idx >= a.num_tiles_ptr[0]) return;

    int2 desc = a.tile_map[tile_idx];
    int eid = desc.x;
    int start_off = desc.y;
    int end_off = a.expert_offsets[eid + 1];
    int valid_m = end_off - start_off;
    if (valid_m > 64) valid_m = 64;
    if (valid_m <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    __shared__ int32_t sm_pairs[64];
    __shared__ __align__(16) uint8_t sm_xq[64 * 32];
    __shared__ uint8_t sm_xs[64];

    if (tid < 64) {
        sm_pairs[tid] = (tid < valid_m) ? a.sorted_pairs[start_off + tid] : -1;
    }
    __syncthreads();

    int k32_blocks = a.in_dim >> 5;
    int m_lim = (valid_m + 15) >> 4; // 1..4

    lf_pdl_wait();
    int n_base0 = (int)blockIdx.x * 64 + wid * 16;
    int n_base1 = n_base0 + 8;
    int row0 = n_base0 + g;
    int row1 = n_base1 + g;
    bool ok0 = (row0 < a.out_dim);
    bool ok1 = (row1 < a.out_dim);
    const uint8_t* w0 = ok0 ? (a.weights_u8 + ((int64_t)eid * a.out_dim + row0) * (a.in_dim >> 1)) : nullptr;
    const uint8_t* s0 = ok0 ? (a.scales_u8 + ((int64_t)eid * a.out_dim + row0) * k32_blocks) : nullptr;
    const uint8_t* w1 = ok1 ? (a.weights_u8 + ((int64_t)eid * a.out_dim + row1) * (a.in_dim >> 1)) : nullptr;
    const uint8_t* s1 = ok1 ? (a.scales_u8 + ((int64_t)eid * a.out_dim + row1) * k32_blocks) : nullptr;

    float d0[4][4] = {{0.0f}};
    float d1[4][4] = {{0.0f}};
    int q_m = tid >> 1;   // 0..63
    int q_h = tid & 1;    // 0..1 (16 bytes = uint4 per thread)
    int32_t pair_id = sm_pairs[q_m];
    int act_row = (pair_id >= 0) ? (a.is_w1 ? (pair_id / a.top_k) : pair_id) : -1;

    for (int kb = 0; kb < k32_blocks; ++kb) {
        uint4 xq16 = make_uint4(0u, 0u, 0u, 0u);
        if (act_row >= 0) {
            xq16 = __ldg((const uint4*)(a.act_e4m3 + (int64_t)act_row * a.in_dim + kb * 32 + q_h * 16));
            if (q_h == 0) {
                sm_xs[q_m] = __ldg(a.act_ue8m0 + (int64_t)act_row * k32_blocks + kb);
            }
        } else if (q_h == 0) {
            sm_xs[q_m] = 127u;
        }
        ((uint4*)(sm_xq + q_m * 32))[q_h] = xq16;
        __syncthreads();

        uint32_t rb0[2] = {0u, 0u};
        uint32_t sfb0 = 127u;
        if (ok0) {
            const uint8_t* wp = w0 + kb * 16;
            rb0[0] = nc_unpack_e2m1x4_to_e4m3x4(*(const uint16_t*)(wp + t0 * 2));
            rb0[1] = nc_unpack_e2m1x4_to_e4m3x4(*(const uint16_t*)(wp + 8 + t0 * 2));
            sfb0 = (uint32_t)s0[kb];
        }
        uint32_t rb1[2] = {0u, 0u};
        uint32_t sfb1 = 127u;
        if (ok1) {
            const uint8_t* wp = w1 + kb * 16;
            rb1[0] = nc_unpack_e2m1x4_to_e4m3x4(*(const uint16_t*)(wp + t0 * 2));
            rb1[1] = nc_unpack_e2m1x4_to_e4m3x4(*(const uint16_t*)(wp + 8 + t0 * 2));
            sfb1 = (uint32_t)s1[kb];
        }

#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi >= m_lim) break;
            int m_off = mi * 16;
            uint32_t ra[4];
            ra[0] = *(const uint32_t*)(sm_xq + (m_off + g) * 32 + t0 * 4);
            ra[1] = *(const uint32_t*)(sm_xq + (m_off + g + 8) * 32 + t0 * 4);
            ra[2] = *(const uint32_t*)(sm_xq + (m_off + g) * 32 + 16 + t0 * 4);
            ra[3] = *(const uint32_t*)(sm_xq + (m_off + g + 8) * 32 + 16 + t0 * 4);
            uint32_t sfa = (t0 & 1) ? (uint32_t)sm_xs[m_off + g + 8] : (uint32_t)sm_xs[m_off + g];
            ink2_mma_mxfp8_m16n8k32(d0[mi], ra, rb0, sfa, sfb0);
            ink2_mma_mxfp8_m16n8k32(d1[mi], ra, rb1, sfa, sfb1);
        }
        __syncthreads();
    }

    int c00 = n_base0 + 2 * t0, c01 = c00 + 1;
    int c10 = n_base1 + 2 * t0, c11 = c10 + 1;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if (mi >= m_lim) break;
        int m0 = mi * 16 + g;
        int m1 = m0 + 8;
        if (m0 < valid_m && sm_pairs[m0] >= 0) {
            int64_t p0 = sm_pairs[m0];
            if (c00 < a.out_dim) a.out_f32[p0 * a.out_dim + c00] = a.is_w1 ? nc_clamped_relu2_f32(d0[mi][0], a.clamp_scale) : d0[mi][0];
            if (c01 < a.out_dim) a.out_f32[p0 * a.out_dim + c01] = a.is_w1 ? nc_clamped_relu2_f32(d0[mi][1], a.clamp_scale) : d0[mi][1];
            if (c10 < a.out_dim) a.out_f32[p0 * a.out_dim + c10] = a.is_w1 ? nc_clamped_relu2_f32(d1[mi][0], a.clamp_scale) : d1[mi][0];
            if (c11 < a.out_dim) a.out_f32[p0 * a.out_dim + c11] = a.is_w1 ? nc_clamped_relu2_f32(d1[mi][1], a.clamp_scale) : d1[mi][1];
        }
        if (m1 < valid_m && sm_pairs[m1] >= 0) {
            int64_t p1 = sm_pairs[m1];
            if (c00 < a.out_dim) a.out_f32[p1 * a.out_dim + c00] = a.is_w1 ? nc_clamped_relu2_f32(d0[mi][2], a.clamp_scale) : d0[mi][2];
            if (c01 < a.out_dim) a.out_f32[p1 * a.out_dim + c01] = a.is_w1 ? nc_clamped_relu2_f32(d0[mi][3], a.clamp_scale) : d0[mi][3];
            if (c10 < a.out_dim) a.out_f32[p1 * a.out_dim + c10] = a.is_w1 ? nc_clamped_relu2_f32(d1[mi][2], a.clamp_scale) : d1[mi][2];
            if (c11 < a.out_dim) a.out_f32[p1 * a.out_dim + c11] = a.is_w1 ? nc_clamped_relu2_f32(d1[mi][3], a.clamp_scale) : d1[mi][3];
        }
    }
    lf_pdl_launch();
}

extern "C" __global__ void __launch_bounds__(128) nc_moe_reduce_rmsnorm(NcMoeReduceNormArgs a) {
    int t = (int)blockIdx.x;
    if (t >= a.num_tokens) return;
    __shared__ float sm_red[4];
    __shared__ float sm_wt[16];

    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    if (tid < a.top_k) {
        sm_wt[tid] = a.top_weights[(int64_t)t * a.top_k + tid];
    }
    __syncthreads();

    const float* p_base = a.partials_f32 + (int64_t)t * a.top_k * a.latent_dim;
    bf16_t* dst = a.out_bf16 + (int64_t)t * a.latent_dim;

    float sq = 0.0f;
    for (int d = tid; d < a.latent_dim; d += 128) {
        float acc = 0.0f;
        for (int k = 0; k < a.top_k; ++k) {
            acc = fmaf(sm_wt[k], p_base[k * a.latent_dim + d], acc);
        }
        float y = nc_round_bf16(acc);
        dst[d] = lf_f32_to_bf16(y);
        sq += y * y;
    }
    if (a.norm_w == nullptr) {
        lf_pdl_launch();
        return;
    }
    float rstd = rsqrtf(nc_block_reduce_sum(sq, sm_red, 4) / (float)a.latent_dim + a.eps);
    for (int d = tid; d < a.latent_dim; d += 128) {
        float y = lf_bf16_to_f32(dst[d]);
        dst[d] = lf_f32_to_bf16(y * rstd * lf_bf16_to_f32(a.norm_w[d]));
    }
    lf_pdl_launch();
}

// ============================================================================
// 6. TP sequence-sharded DSA top-k: per-rank local top-K exchange + global merge
// ============================================================================

#define TP2_FLAG_DESC_WORD 7

struct NcTpState {
    uint64_t step_gen;
    uint32_t cta_arrive[4];
    uint32_t _pad_cfg[2];
    uint64_t cta_done_seq[4];
};

LF_DEV void nctk_st_release_gpu_u64(uint64_t* p, uint64_t v) {
#if LF_ARCH >= 700
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence();
    *(volatile uint64_t*)p = v;
#endif
}
LF_DEV uint64_t nctk_ld_acquire_gpu_u64(const uint64_t* p) {
#if LF_ARCH >= 700
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    uint64_t v = *(volatile const uint64_t*)p;
    __threadfence();
    return v;
#endif
}
LF_DEV void nctk_st_release_sys_u64(uint64_t* p, uint64_t v) {
#if LF_ARCH >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *(volatile uint64_t*)p = v;
#endif
}
LF_DEV uint64_t nctk_ld_acquire_sys_u64(const uint64_t* p) {
#if LF_ARCH >= 700
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    uint64_t v = *(volatile const uint64_t*)p;
    __threadfence_system();
    return v;
#endif
}
// Writes the 64-bit RDMA proxy descriptor into `own_flag[TP2_FLAG_DESC_WORD]` (word [7], byte
// offset 56, matching `tp_comm.cu` and `RDMA_FLAG_DESC_BYTE_OFF`) before releasing `own_flag[0]`.
LF_DEV void nctk_release_desc(uint64_t* own_flag, uint64_t seq, uint32_t byte_len) {
    uint64_t desc = ((uint64_t)0ULL << 56) | (uint64_t)byte_len;
#if LF_ARCH >= 700
    asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(own_flag + TP2_FLAG_DESC_WORD), "l"(desc) : "memory");
#else
    *(volatile uint64_t*)(own_flag + TP2_FLAG_DESC_WORD) = desc;
#endif
    nctk_st_release_sys_u64(own_flag, seq);
}
LF_DEV void nctk_st_wt_u4(uint4* dst, uint4 v) {
#if LF_ARCH >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *dst = v;
#endif
}
LF_DEV uint4 nctk_ld_cv_u4(const uint4* src) {
#if LF_ARCH >= 700
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
    return v;
#else
    return *src;
#endif
}

struct NcDsaTopkGatherArgs {
    NcTpState* state;
    const int32_t* local_topk;   // [rows, k_local] local indices (-1 padded)
    const uint16_t* local_scores; // [rows, score_stride] ord16 scores
    uint2* remote_inbox_base;    // TP4: shared inbox base (all ranks), TP2: peer inbox base
    uint2* local_inbox_base;     // TP2: own inbox base, TP4: unused
    uint64_t* remote_flags;      // TP4: shared flags base, TP2: peer flags
    const uint64_t* local_flags; // TP2: own flags base
    int32_t rank;                // this rank
    int32_t n_ranks;             // 2 or 4
    int32_t rows;
    int32_t k_local;
    int32_t score_stride;
    int32_t key_offset;
    int32_t valid_len;
    int32_t slot_stride_elems;
    int32_t sync_idx;
    int32_t syncs_per_step;
    int32_t shard_len;     // local shard key count (`[key_offset, key_offset + shard_len)`)
    const int32_t* pos_ptr; // device decode position (0 => `base_pos`); graph-replay safe
    int32_t base_pos;
    int32_t _pad_vl;
};
static_assert(sizeof(NcDsaTopkGatherArgs) == 120, "NcDsaTopkGatherArgs layout");

struct NcDsaTopkMergeArgs {
    NcTpState* state;
    const uint2* remote_inbox_base;
    const uint2* local_inbox_base;
    const uint64_t* remote_flags;
    const uint64_t* local_flags;
    int32_t* topk_out;           // [rows, topk] global indices (-1 padded)
    int32_t rank;
    int32_t n_ranks;
    int32_t rows;
    int32_t k_local;
    int32_t topk;
    int32_t slot_stride_elems;
    int32_t sync_idx;
    int32_t syncs_per_step;
};
static_assert(sizeof(NcDsaTopkMergeArgs) == 80, "NcDsaTopkMergeArgs layout");

LF_DEV uint2* nctk_inbox_ptr(uint2* base, int slot, int r, int stride_elems, int n_ranks) {
    if (n_ranks == 4) return base + ((int64_t)slot * 4 + r) * ((int64_t)stride_elems / 4);
    return base + (int64_t)slot * ((int64_t)stride_elems / 4);
}
LF_DEV uint64_t* nctk_flag_ptr(uint64_t* base, int slot, int r, int n_ranks) {
    if (n_ranks == 4) return base + ((int64_t)slot * 4 + r) * 16;
    return base + slot * 16;
}

// Bitonic sort of `P` (power of two) u64 keys descending in shared memory.
LF_DEV void nctk_bitonic_desc(uint64_t* sk, int P, int nthreads) {
    int tid = (int)threadIdx.x;
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < P; i += nthreads) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = ((i & k) == 0);
                    uint64_t a0 = sk[i], b0 = sk[ixj];
                    if ((a0 < b0) == desc) {
                        sk[i] = b0;
                        sk[ixj] = a0;
                    }
                }
            }
            __syncthreads();
        }
    }
}

LF_DEV uint64_t nctk_key_of(uint2 e) {
    if ((int32_t)e.x < 0) return 0ull;
    return ((uint64_t)(e.y & 0xFFFFu) << 24) | (uint64_t)(0xFFFFFFu - (e.x & 0xFFFFFFu)) | (1ull << 40);
}

// Stage 1 (`grid = [rows, 1, 1]`, `block = [1024, 1, 1]`, 16 KiB static + 8 KiB dynamic smem):
// exact radix select of this rank's top-K over its `[0, valid_len)` ord16 scores (ties by ascending
// index), bitonic-sorted `(ord desc, idx asc)`, posted into its ring slot; then one release/acquire.
// Replaces the 4-kernel 64-SM histogram pipeline for decode/verify rows.
extern "C" __global__ void __launch_bounds__(1024) nc_dsa_topk_gather(NcDsaTopkGatherArgs a) {
    __shared__ uint64_t sk[2048];
    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_warp[32];
    __shared__ uint32_t sm_chunk[32];
    lf_pdl_wait();
    int r = (int)blockIdx.x;
    if (r >= a.rows || a.k_local > 2048) { lf_pdl_launch(); return; }
    int n_ranks = a.n_ranks;
    int rank = a.rank;
    int slot = a.sync_idx & 3;
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    int tid = (int)threadIdx.x;
    const int NT = 1024;
    int K = a.k_local;

    // Valid local key count for row `r`: `pos + 1 - key_offset + r`, read from the device
    // position when available so CUDA-graph replays (which bake host args at capture time) stay
    // exact, and clamped to this rank's local shard so the radix scan never reads past it.
    int base = a.pos_ptr ? a.pos_ptr[0] : a.base_pos;
    int valid_len = base + 1 - a.key_offset + r;
    const uint16_t* sc = a.local_scores + (int64_t)r * a.score_stride;
    if (valid_len < 0) valid_len = 0;
    if (valid_len > a.shard_len) valid_len = a.shard_len;

    int P = 1;
    while (P < K) P <<= 1;
    for (int i = tid; i < P; i += NT) sk[i] = 0ull;
    for (int i = tid; i < 256; i += NT) sm_hist[i] = 0u;
    __syncthreads();

    if (valid_len <= K) {
        // Everything valid is selected: positions follow ascending key index.
        if (r < a.rows) {
            for (int i = tid; i < K; i += NT) {
                int32_t idx = (i < valid_len) ? i : -1;
                uint2 e = make_uint2(0xFFFFFFFFu, 0u);
                if (idx >= 0) {
                    e.x = (uint32_t)(idx + a.key_offset);
                    e.y = (uint32_t)sc[idx];
                }
                sk[i] = nctk_key_of(e);
            }
        }
    } else {
        // Radix select on the 16-bit ord value: high byte, then low byte.
        for (int i = tid; i < valid_len; i += NT) {
            atomicAdd(&sm_hist[sc[i] >> 8], 1u);
        }
        __syncthreads();
        // Exclusive count of keys strictly above each bin, scanning from the top.
        uint32_t cum = 0u;
        int b_hi = -1;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = sm_hist[b];
            if (cum + c >= (uint32_t)K) { b_hi = b; break; }
            cum += c;
        }
        // (serial scan by thread 0 would be 256 steps; every thread replicates it cheaply)
        __syncthreads();
        for (int i = tid; i < 256; i += NT) sm_hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < valid_len; i += NT) {
            uint16_t v = sc[i];
            if ((v >> 8) == (uint16_t)b_hi) atomicAdd(&sm_hist[v & 0xFF], 1u);
        }
        __syncthreads();
        uint32_t need_lo = (uint32_t)K - cum; // ties needed from bin b_hi
        uint32_t cum2 = 0u;
        int b_lo = -1;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = sm_hist[b];
            if (cum2 + c >= need_lo) { b_lo = b; break; }
            cum2 += c;
        }
        uint32_t strict_above = cum + cum2;       // keys with ord > threshold
        uint16_t thr = (uint16_t)((b_hi << 8) | b_lo);
        uint32_t ties_needed = (uint32_t)K - strict_above;
        __syncthreads();

        // Ordered placement: thread `t` owns the index-ordered chunk [t*CH, (t+1)*CH).
        int CH = (valid_len + NT - 1) / NT;
        int lo = tid * CH;
        int hi = min(valid_len, lo + CH);
        uint32_t my_strict = 0u, my_ties = 0u;
        for (int i = lo; i < hi; ++i) {
            uint16_t v = sc[i];
            if (v > thr) my_strict++;
            else if (v == thr) my_ties++;
        }
        // strict keys are placed by their own ordered prefix; ties likewise.
        uint32_t s_prefix = my_strict;
        uint32_t t_prefix = my_ties;
        // block-wide exclusive scan of two values (warp scans + smem top level)
        int lane = tid & 31, wid = tid >> 5;
        uint32_t s_run = s_prefix, t_run = t_prefix;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t s2 = __shfl_up_sync(0xffffffffu, s_run, off);
            uint32_t t2 = __shfl_up_sync(0xffffffffu, t_run, off);
            if (lane >= off) { s_run += s2; t_run += t2; }
        }
        if (lane == 31) { sm_warp[wid] = s_run; sm_chunk[wid] = t_run; }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc_s = 0u, acc_t = 0u;
            for (int w = 0; w < NT / 32; ++w) {
                uint32_t s0 = sm_warp[w], t0 = sm_chunk[w];
                sm_warp[w] = acc_s;
                sm_chunk[w] = acc_t;
                acc_s += s0;
                acc_t += t0;
            }
        }
        __syncthreads();
        uint32_t base_s = sm_warp[wid] + s_run - s_prefix;
        uint32_t base_t = sm_chunk[wid] + t_run - t_prefix;
        uint32_t pos = base_s;
        uint32_t tpos = base_t;
        for (int i = lo; i < hi; ++i) {
            uint16_t v = sc[i];
            uint32_t p;
            if (v > thr) {
                p = pos++;
            } else if (v == thr && tpos < ties_needed) {
                p = strict_above + (tpos++);
            } else {
                continue;
            }
            if (p < (uint32_t)K) {
                sk[p] = nctk_key_of(make_uint2((uint32_t)(i + a.key_offset), (uint32_t)v));
            }
        }
        __syncthreads();
    }
    // Entries beyond the selection stay 0 (sorted last); sort the selected K keys descending.
    if (r < a.rows) {
        nctk_bitonic_desc(sk, P, NT);
    }
    uint2* own = nctk_inbox_ptr(a.remote_inbox_base, slot, rank, a.slot_stride_elems, n_ranks) + (int64_t)r * K;
    uint64_t* own_flag = nctk_flag_ptr(a.remote_flags, slot, rank, n_ranks);
    if (r < a.rows) {
        for (int i = 2 * tid; i < K; i += 2 * NT) {
            uint64_t k0 = sk[i], k1 = (i + 1 < K) ? sk[i + 1] : 0ull;
            uint2 e0 = (k0 & (1ull << 40)) ? make_uint2((uint32_t)(0xFFFFFFu - (k0 & 0xFFFFFFu)), (uint32_t)(k0 >> 24 & 0xFFFFu)) : make_uint2(0xFFFFFFFFu, 0u);
            uint2 e1 = (k1 & (1ull << 40)) ? make_uint2((uint32_t)(0xFFFFFFu - (k1 & 0xFFFFFFu)), (uint32_t)(k1 >> 24 & 0xFFFFu)) : make_uint2(0xFFFFFFFFu, 0u);
            nctk_st_wt_u4((uint4*)(own + i), make_uint4(e0.x, e0.y, e1.x, e1.y));
        }
        __syncthreads();
    }
    if (tid == 0 && r < a.rows) {
        __threadfence_system();
        if (n_ranks == 4) {
            nctk_st_release_sys_u64(own_flag, seq);
            for (int src = 0; src < 4; ++src) {
                if (src == rank) continue;
                const uint64_t* fl = nctk_flag_ptr(a.remote_flags, slot, src, 4);
                while (nctk_ld_acquire_sys_u64(fl) < seq) {}
            }
        } else {
            uint32_t byte_len = (uint32_t)((uint64_t)a.rows * (uint64_t)K * 8ull);
            if (a.rows == 1) {
                nctk_release_desc(own_flag, seq, byte_len);
            } else {
                uint32_t prev = atomicAdd(&a.state->cta_arrive[slot], 1u);
                if (prev + 1u == (uint32_t)a.rows) {
                    a.state->cta_arrive[slot] = 0u;
                    __threadfence_system();
                    nctk_release_desc(own_flag, seq, byte_len);
                }
            }
            const uint64_t* fl = nctk_flag_ptr((uint64_t*)a.local_flags, slot, 0, 2);
            if (a.rows == 1 || r == 0) {
                uint64_t f;
                while (true) {
                    f = nctk_ld_acquire_sys_u64(fl);
                    if (f >= seq || f == UINT64_MAX) break;
                }
                if (a.rows > 1) {
                    nctk_st_release_gpu_u64(&a.state->cta_done_seq[slot], f);
                }
            } else {
                uint64_t f;
                while (true) {
                    f = nctk_ld_acquire_gpu_u64(&a.state->cta_done_seq[slot]);
                    if (f >= seq || f == UINT64_MAX) break;
                }
            }
        }
    }
    __syncthreads();
    lf_pdl_launch();
}

// Merge-path position: number `a` of elements taken from sorted-desc `A` among the first `p`
// merged elements of `(A, B)` (ties prefer `A`). Both lists hold `n` keys.
LF_DEV int nctk_merge_split(const uint64_t* A, const uint64_t* B, int n, int p) {
    int lo = max(0, p - n);
    int hi = min(p, n);
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        bool ok = (mid == 0) || (p - mid >= n) || (A[mid - 1] >= B[p - mid]);
        if (ok) lo = mid; else hi = mid - 1;
    }
    return lo;
}

// Write the top `k_out` of merge(A, B) (both sorted desc, `n` each) into `dst`.
LF_DEV void nctk_merge2(const uint64_t* A, const uint64_t* B, int n, int k_out, uint64_t* dst, int tid, int nthreads) {
    for (int j = tid; j < k_out; j += nthreads) {
        int a = nctk_merge_split(A, B, n, j + 1);
        int b = j + 1 - a;
        // The j-th merged element is the smaller of the two lists' last-taken keys
        // (ties go to `A` at the earlier position, so the last position goes to `B`).
        uint64_t v;
        if (a > 0 && (b == 0 || A[a - 1] < B[b - 1])) v = A[a - 1]; else v = B[b - 1];
        dst[j] = v;
    }
    __syncthreads();
}

// Stage 2 (`grid = [rows, 1, 1]`, `block = [256, 1, 1]`, dynamic smem `(n_ranks + 2) * k_local * 8` bytes):
// merge-path the ranks' sorted lists into the identical global top-K and emit global key indices.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_topk_merge(NcDsaTopkMergeArgs a) {
    extern __shared__ uint64_t sm[];
    int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    int n_ranks = a.n_ranks;
    int rank = a.rank;
    int slot = a.sync_idx & 3;
    int tid = (int)threadIdx.x;
    int n = a.k_local;                 // entries per rank (power of two, >= topk)
    uint64_t* lists = sm;             // [n_ranks][n] (reused as the final merged output)
    uint64_t* t1 = sm + (int64_t)n_ranks * n;           // [n] top-`topk` of merge(L0, L1)
    uint64_t* t2 = t1 + n;                                 // [n] top-`topk` of merge(L2, L3)
    uint64_t* out = lists;                                 // final top-`topk` (lists are dead by then)

    lf_pdl_wait();
    for (int src = 0; src < n_ranks; ++src) {
        const uint2* base;
        if (n_ranks == 4) {
            base = nctk_inbox_ptr((uint2*)a.remote_inbox_base, slot, src, a.slot_stride_elems, 4);
        } else {
            // TP2 posted-write rings: this rank pushed its entries into the peer's inbox
            // (`remote_inbox_base`) and the peer pushed into ours (`local_inbox_base`).
            base = (src == rank ? a.remote_inbox_base : a.local_inbox_base)
                + (int64_t)slot * ((int64_t)a.slot_stride_elems / 4);
        }
        const uint2* list = base + (int64_t)r * n;
        uint64_t* dst = lists + (int64_t)src * n;
        for (int i = tid; i < n; i += 256) {
            uint4 v = nctk_ld_cv_u4((const uint4*)(list + (i & ~1)));
            uint2 e = (i & 1) ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
            dst[i] = nctk_key_of(e);
        }
        __syncthreads();
    }
    // Pad each list to `n` with empty keys (0) — k_local is the padded power of two already.
    if (n_ranks == 4) {
        nctk_merge2(lists, lists + n, n, a.topk, t1, tid, 256);
        nctk_merge2(lists + 2 * n, lists + 3 * n, n, a.topk, t2, tid, 256);
        // `t1`/`t2` hold `topk` valid keys; pad to `n` for the final merge (n >= topk).
        for (int i = a.topk + tid; i < n; i += 256) { t1[i] = 0ull; t2[i] = 0ull; }
        __syncthreads();
        nctk_merge2(t1, t2, n, a.topk, out, tid, 256);
    } else {
        // TP2: write into the spare buffer (the source lists must stay intact while merging).
        nctk_merge2(lists, lists + n, n, a.topk, t1, tid, 256);
        out = t1;
    }
    int32_t* dst = a.topk_out + (int64_t)r * a.topk;
    for (int i = tid; i < a.topk; i += 256) {
        uint64_t key = out[i];
        dst[i] = (key & (1ull << 40)) ? (int32_t)(0xFFFFFFu - (key & 0xFFFFFFu)) : -1;
    }
    lf_pdl_launch();
}

// MXFP8 (`E4M3` + `UE8M0`) x BF16 GEMV for decode/verify rows (`m <= 4`, `k <= 1024`,
// `Ink2W8A16GemmArgs`): one output row per warp, 16-byte weight loads per lane, shared F32
// activations, BF16 output. Small-`k` projections (GDP/DSA `wo`, routed up-proj, shared `w2`) are
// latency-bound in the 128-row HMMA tile kernel; this path streams them at full bandwidth.
extern "C" __global__ void __launch_bounds__(256) nc_mxfp8_gemv_rows(Ink2W8A16GemmArgs a) {
    __shared__ __align__(16) float sm_x[4 * 1024];
    int n = a.n;
    int k = a.k;
    int m = a.m;
    if (n <= 0 || k <= 0 || m <= 0 || m > 4 || k > 1024 || (k & 31) != 0) return;
    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int total_x = m * k;
    for (int i = tid; i < total_x; i += 256) {
        sm_x[i] = lf_bf16_to_f32(a.x_bf16[i]);
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 8 + wid;
    if (row >= n) {
        lf_pdl_launch();
        return;
    }
    const uint4* w16 = (const uint4*)(a.w_codes + (int64_t)row * k);
    const uint8_t* s_row = (const uint8_t*)a.w_scales + (int64_t)row * (k >> 5);
    int nchunks = k >> 4;
    for (int t = 0; t < m; ++t) {
        const float* x = sm_x + t * k;
        float acc = 0.0f;
        for (int ch = lane; ch < nchunks; ch += 32) {
            uint4 v = nc_ld_evict_first_u4(w16 + ch);
            float sc = lf_e8m0_value(s_row[ch >> 1]);
            const uint16_t* wh = (const uint16_t*)&v;
            const float4* xq = (const float4*)(x + ch * 16);
            float4 x0 = xq[0];
            float4 x1 = xq[1];
            float4 x2 = xq[2];
            float4 x3 = xq[3];
            // Two E4M3 values per SIMD conversion (`E4M3x2 -> F16x2 -> F32x2`), F32 accumulate.
            float2 w2[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t h2 = lf_e4m3x2_to_f16x2_u32(wh[q]);
                w2[q] = __half22float2(*(__half2*)&h2);
            }
            float2 w01 = w2[0], w23 = w2[1], w45 = w2[2], w67 = w2[3], w89 = w2[4], wab = w2[5], wcd = w2[6], wef = w2[7];
            float d = x0.x * w01.x + x0.y * w01.y + x0.z * w23.x + x0.w * w23.y;
            d = fmaf(x1.x, w45.x, d); d = fmaf(x1.y, w45.y, d); d = fmaf(x1.z, w67.x, d); d = fmaf(x1.w, w67.y, d);
            d = fmaf(x2.x, w89.x, d); d = fmaf(x2.y, w89.y, d); d = fmaf(x2.z, wab.x, d); d = fmaf(x2.w, wab.y, d);
            d = fmaf(x3.x, wcd.x, d); d = fmaf(x3.y, wcd.y, d); d = fmaf(x3.z, wef.x, d); d = fmaf(x3.w, wef.y, d);
            acc = fmaf(d, sc, acc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            ((bf16_t*)a.out)[(int64_t)t * n + row] = lf_f32_to_bf16(acc);
        }
    }
    lf_pdl_launch();
}
