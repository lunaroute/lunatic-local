// Shared C argument mirrors and device helpers for Qwen4 (`q4_*`) sm_120a CUDA kernels.
#pragma once
#include "common.cuh"
#include <math.h>

struct Q4EmbedHcArgs {
    const int32_t* tokens;
    const bf16_t* embed_w;
    bf16_t* res_hc;
    int32_t m;
    int32_t hidden;
    int32_t hc;
    int32_t _pad;
};
static_assert(sizeof(Q4EmbedHcArgs) == 40, "Q4EmbedHcArgs size");

struct Q4HcNormArgs {
    bf16_t* res_hc;
    const bf16_t* blk_out;
    const bf16_t* shexp_out;
    const float* inject;
    const float* w_norm;
    bf16_t* xn_out;
    int32_t m;
    int32_t hidden;
    int32_t hc;
    float eps;
};
static_assert(sizeof(Q4HcNormArgs) == 64, "Q4HcNormArgs size");

struct Q4HcMixArgs {
    const bf16_t* xn_bf16;
    const void* w_down_codes;
    const uint8_t* w_down_scales;
    const void* w_up_codes;
    const uint8_t* w_up_scales;
    float* part_buf;
    bf16_t* lo_bf16;
    const void* gate_f32;
    float* inject_out;
    bf16_t* mixed_out;
    bf16_t* tap_out;
    int32_t m;
    int32_t hidden;
    int32_t hc;
    int32_t lr;
    int32_t has_inject;
    int32_t is_mxfp8;
    int32_t tap_stride;
    int32_t tap_col_off;
};
static_assert(sizeof(Q4HcMixArgs) == 120, "Q4HcMixArgs size");

struct Q4PleArgs {
    bf16_t* res_hc;
    const bf16_t* ple_kv;
    const float* norm_key;
    const float* norm_query;
    const float* norm_conv;
    const float* conv1d_w;
    bf16_t* conv_hist;
    bf16_t* gated_buf;
    bf16_t* normed_buf;
    const int32_t* d_accepted;
    const uint64_t* slot_hist_ptrs;
    int32_t m;
    int32_t hidden;
    int32_t hc;
    int32_t kern;
    int32_t dil;
    int32_t accepted;
    int32_t update_hist;
    float eps;
};
static_assert(sizeof(Q4PleArgs) == 120, "Q4PleArgs size");

struct Q4GdnPrepArgs {
    const bf16_t* qkvz;
    const bf16_t* ba;
    const float* conv1d_w;
    const float* dt_bias;
    const float* ssm_a;
    bf16_t* conv_state;
    const uint64_t* slot_conv_ptrs;
    float* q_out;
    float* k_out;
    float* v_out;
    float* beta_out;
    float* decay_out;
    int32_t m;
    int32_t n_k_heads;
    int32_t n_v_heads;
    int32_t d_state;
    int32_t kern;
    int32_t update_conv;
    float eps;
    int32_t _pad;
};
static_assert(sizeof(Q4GdnPrepArgs) == 128, "Q4GdnPrepArgs size");

struct Q4GdnDeltaArgs {
    const float* q_in;
    const float* k_in;
    const float* v_in;
    const float* beta_in;
    const float* decay_in;
    const bf16_t* qkvz;
    const float* ssm_norm;
    void* ssm_state;
    const uint64_t* slot_ssm_ptrs;
    float* attn_raw;
    bf16_t* gated_out;
    int32_t seq_tokens;
    int32_t batch_b;
    int32_t n_k_heads;
    int32_t n_v_heads;
    int32_t d_state;
    int32_t state_is_bf16;
    int32_t update_state;
    int32_t sigmoid_gate;
    float eps;
    int32_t _pad;
};
static_assert(sizeof(Q4GdnDeltaArgs) == 128, "Q4GdnDeltaArgs size");

struct Q4GdnCommitAllArgs {
    const float* k_taps;
    const float* v_taps;
    const float* beta_taps;
    const float* decay_taps;
    const bf16_t* qkv_taps;
    const uint64_t* ssm_ptrs;
    const uint64_t* conv_ptrs;
    const int32_t* d_accepted;
    int32_t max_w;
    int32_t qkvz_stride;
    int32_t n_k_heads;
    int32_t n_v_heads;
    int32_t d_state;
    int32_t kern;
    int32_t state_is_bf16;
    int32_t _pad;
};
static_assert(sizeof(Q4GdnCommitAllArgs) == 96, "Q4GdnCommitAllArgs size");

struct Q4QsaPrepArgs {
    const bf16_t* qkv_idx;
    const float* q_norm;
    const float* k_norm;
    const float* idx_q_norm;
    const float* idx_k_norm;
    void* k_cache;
    void* v_cache;
    __half* kv_scales;
    float* idx_k_tail;
    uint8_t* idx_k_pool;
    __half* idx_k_pscale;
    bf16_t* q_out;
    bf16_t* gate_out;
    bf16_t* idx_q_out;
    const int32_t* d_pos;
    const uint64_t* slot_kv_base;
    int32_t m;
    int32_t start_pos;
    int32_t nh;
    int32_t nkv;
    int32_t hd;
    int32_t idx_nh;
    int32_t idx_hd;
    int32_t rotary_dim;
    int32_t kpool;
    int32_t tail_cap;
    int32_t kv_fp8;
    int32_t batched;
    float rope_theta;
    float eps;
    void* hot_k;
    void* hot_v;
    __half* hot_scales;
    int32_t hot_cap;
    int32_t _hot_pad;
};
static_assert(sizeof(Q4QsaPrepArgs) == 216, "Q4QsaPrepArgs size");

struct Q4QsaAttendArgs {
    const bf16_t* q_in;
    const bf16_t* gate_in;
    const bf16_t* idx_q_in;
    const void* k_cache;
    const void* v_cache;
    const __half* kv_scales;
    const uint8_t* idx_k_pool;
    const __half* idx_k_pscale;
    float* pool_scores;
    int32_t* sel_indices;
    int32_t* sel_counts;
    float* split_lse;
    float* split_acc;
    const int32_t* d_pos;
    const uint64_t* slot_kv_base;
    bf16_t* out_bf16;
    int32_t m;
    int32_t start_pos;
    int32_t nh;
    int32_t nkv;
    int32_t hd;
    int32_t idx_nh;
    int32_t idx_hd;
    int32_t kpool;
    int32_t top_pools;
    int32_t scores_stride;
    int32_t sel_stride;
    int32_t num_splits;
    int32_t kv_fp8;
    int32_t batched;
    const void* hot_k;
    const void* hot_v;
    const __half* hot_scales;
    int32_t hot_cap;
    int32_t _hot_pad;
};
static_assert(sizeof(Q4QsaAttendArgs) == 216, "Q4QsaAttendArgs size");

struct Q4ShexpArgs {
    const void* w13_out;
    const bf16_t* gate_inp_w;
    const bf16_t* x_in;
    bf16_t* mid_out;
    const float* moe_partials;
    const bf16_t* shexp_out;
    bf16_t* ffn_out;
    int32_t m;
    int32_t hidden;
    int32_t inter;
    int32_t top_k;
};
static_assert(sizeof(Q4ShexpArgs) == 72, "Q4ShexpArgs size");

struct Q4Df2ConvArgs {
    const bf16_t* x_in;
    const bf16_t* residual;
    const bf16_t* norm_w;
    const bf16_t* base_k;
    const bf16_t* dyn_k;
    bf16_t* out_conv;
    bf16_t* out_res;
    int32_t m;
    int32_t hidden;
    int32_t kern;
    int32_t group_size;
    int32_t side;
    float eps;
};
static_assert(sizeof(Q4Df2ConvArgs) == 80, "Q4Df2ConvArgs size");

struct Q4Df2AttnArgs {
    const bf16_t* q_raw;
    const bf16_t* kv_raw;
    const bf16_t* q_norm;
    const bf16_t* k_norm;
    bf16_t* k_ring;
    bf16_t* v_ring;
    bf16_t* k_noise;
    bf16_t* v_noise;
    const int32_t* d_pos;
    const int32_t* d_count;
    const int32_t* d_slot_ids;
    bf16_t* out_bf16;
    int32_t pos_offset;
    int32_t count;
    int32_t nh;
    int32_t nkv;
    int32_t hd;
    int32_t win;
    float rope_theta;
    float eps;
    int32_t causal;
    int32_t _pad;
};
static_assert(sizeof(Q4Df2AttnArgs) == 136, "Q4Df2AttnArgs size");

struct Q4Df2SelectArgs {
    const float* logits_f32;
    const int32_t* sl_ids;
    const bf16_t* h_proj;
    const bf16_t* pred_book;
    const bf16_t* succ_book;
    float* top_vals;
    int32_t* top_ids;
    const int32_t* d_anchor;
    const int32_t* d_accepted;
    int32_t* d_pos;
    int32_t* d_verify_toks;
    int32_t* round_out_host;
    const bf16_t* embed_w;
    const bf16_t* mask_embed;
    bf16_t* block_out;
    int32_t steps;
    int32_t sl_len;
    int32_t rank;
    int32_t top_k;
    int32_t hidden;
    float out_mult;
    int32_t valid_vocab;
    float post_softcap;
    float* confidences;
};
static_assert(sizeof(Q4Df2SelectArgs) == 160, "Q4Df2SelectArgs size");

struct Q4QuantNvfp4Args {
    const void* src;
    const float* src_scale;
    uint8_t* dst_codes;
    uint8_t* dst_scales;
    float* dst_amax;
    uint32_t* scratch_max;
    int32_t rows;
    int32_t cols;
    int32_t scale_cols;
    int32_t blk_size;
};
static_assert(sizeof(Q4QuantNvfp4Args) == 64, "Q4QuantNvfp4Args size");

struct Q4MtpPrepArgs {
    const int32_t* tok_ids;
    const bf16_t* embed_w;
    const bf16_t* h_in;
    const float* enorm_w;
    const float* hnorm_w;
    bf16_t* eh_cat_out;
    int32_t m;
    int32_t hidden;
    int32_t hc;
    float eps;
};
static_assert(sizeof(Q4MtpPrepArgs) == 64, "Q4MtpPrepArgs size");

struct Q4MslotBindArgs {
    const int32_t* slot_ids;
    const uint64_t* table_ple;
    const uint64_t* table_gdn_s;
    const uint64_t* table_gdn_c;
    const uint64_t* table_qsa;
    uint64_t* out_ple;
    uint64_t* out_gdn_s;
    uint64_t* out_gdn_c;
    uint64_t* out_qsa;
    int32_t batch_b;
    int32_t max_slots;
    int32_t n_gdn;
    int32_t n_qsa;
};
static_assert(sizeof(Q4MslotBindArgs) == 88, "Q4MslotBindArgs size");

LF_DEV float q4_softplus(float x) {
    return (x > 20.f) ? x : log1pf(expf(x));
}

LF_DEV uint32_t q4_e4m3x2_to_f16x2(uint16_t c2) {
#if LF_ARCH >= 890
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(c2));
    return r;
#else
    __half h0 = lf_e4m3_to_f16((uint8_t)(c2 & 0xFFu));
    __half h1 = lf_e4m3_to_f16((uint8_t)(c2 >> 8));
    uint32_t r;
    __half* hp = (__half*)&r;
    hp[0] = h0;
    hp[1] = h1;
    return r;
#endif
}

LF_DEV uint8_t q4_e4m3_from_f32_sat(float x) {
    return lf_e4m3_from_f32(x);
}

LF_DEV float q4_rope_theta(int j, int rotary_dim, float base) {
    // base^(-2j / rotary_dim) = expf(-2j * logf(base) / rotary_dim)
    return powf(base, -2.f * (float)j / (float)rotary_dim);
}
