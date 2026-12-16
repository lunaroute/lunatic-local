// Shared C argument mirrors and device helpers for Inkling 2 (`ink2_*`) CUDA kernels.
#pragma once
#include "common.cuh"
#include <math.h>

struct Ink2EmbedArgs {
    const int32_t* tokens;
    const bf16_t* embed_w;
    const bf16_t* norm_w;
    bf16_t* out;
    int32_t num_tokens;
    int32_t hidden;
    float eps;
    int32_t _pad;
};

struct Ink2RmsNormArgs {
    const void* x;
    const bf16_t* weight;
    bf16_t* out;
    int32_t rows;
    int32_t dim;
    float eps;
    int32_t input_is_f32;
};

struct Ink2QkClipArgs {
    const bf16_t* x;
    const bf16_t* scale;
    bf16_t* out;
    const int32_t* pos_ptr;
    int32_t tokens;
    int32_t n_heads;
    int32_t dim;
    int32_t start_pos;
    int32_t log_floor;
    float log_alpha;
    float threshold;
    float eps;
    int32_t _pad;
};

struct Ink2AttnResArgs {
    const void* sources[10];
    const bf16_t* partial_addend;
    const float* queries;
    float* out;
    int32_t num_sources;
    int32_t n_q;
    int32_t tokens;
    int32_t hidden;
    int32_t normalize_values;
    int32_t src_is_f32;
    float eps;
    int32_t _pad;
};

struct Ink2ControllerArgs {
    const float* dest;
    const float* msg;
    const bf16_t* down_w;
    const bf16_t* gain_w;
    const bf16_t* forget_w;
    bf16_t* scratch_h;
    float* out;
    int32_t tokens;
    int32_t hidden;
    int32_t rank;
    float eps;
};

struct Ink2ResidualAddArgs {
    const bf16_t* partial_in;
    const bf16_t* attn_out;
    const bf16_t* mlp_out;
    bf16_t* partial_out;
    int32_t n_elems;
    int32_t _pad;
};

struct Ink2SoftcapLogitsArgs {
    const void* raw_logits;
    float* out_logits;
    int32_t tokens;
    int32_t vocab_size;
    int32_t unpadded_vocab;
    int32_t input_is_bf16;
    float softcap;
    int32_t _pad;
};

struct Ink2SconvArgs {
    const bf16_t* x;
    const bf16_t* weight;
    const bf16_t* dyn_w;
    bf16_t* cache;
    bf16_t* out;
    int32_t tokens;
    int32_t dim;
    int32_t n_heads;
    int32_t kernel;
    int32_t is_dynamic;
    int32_t update_cache;
};

struct Ink2SconvCommitArgs {
    const bf16_t* verify_x;
    bf16_t* cache;
    int32_t accepted;
    int32_t dim;
    int32_t kernel;
    int32_t _pad;
};

struct Ink2UnpackQkvArgs {
    const bf16_t* packed;
    bf16_t* q_out;
    bf16_t* r_out;
    bf16_t* gate_out;
    bf16_t* sink_out;
    bf16_t* k_out;
    bf16_t* v_out;
    int32_t tokens;
    int32_t q_dim;
    int32_t r_dim;
    int32_t n_heads;
    int32_t kv_dim;
    int32_t has_kv;
};

struct Ink2GqaArgs {
    const bf16_t* q_clipped;
    const bf16_t* k_conv;
    const bf16_t* v_conv;
    const bf16_t* r_clipped;
    const bf16_t* rel_proj;
    const bf16_t* gate_raw;
    const bf16_t* sink_raw;
    bf16_t* k_cache;
    bf16_t* v_cache;
    bf16_t* out;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t tokens;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t d_rel;
    int32_t rel_extent;
    int32_t is_local;
    int32_t sliding_window;
    int32_t cache_is_ring;
    int32_t cache_cap;
    float qk_clip;
    float rms_eps;
    int32_t _pad;
};

struct Ink2RouteArgs {
    const void* logits;
    const float* bias;
    int32_t* out_ids;
    float* out_weights;
    int32_t tokens;
    int32_t n_experts;
    int32_t top_k;
    int32_t logits_is_bf16;
    float route_scale;
    int32_t _pad;
};

struct Ink2MoeBuildOffsetsArgs {
    const int32_t* ids;
    int32_t* dst2src;
    int32_t* expert_offsets;
    int32_t total_pairs;
    int32_t n_experts;
};

struct Ink2MoeNvfp4Args {
    const bf16_t* x;
    const int32_t* ids;
    const float* weights;
    const int32_t* dst2src;
    const int32_t* expert_offsets;
    const uint8_t* w13;
    const uint8_t* w13_scale;
    const float* w13_amax;
    const float* w13_denom;
    const uint8_t* w2;
    const uint8_t* w2_scale;
    const float* w2_amax;
    const float* w2_denom;
    uint8_t* x_q;
    uint8_t* x_scale;
    float* x_amax;
    bf16_t* mid_bf16;
    uint8_t* mid_q;
    uint8_t* mid_scale;
    float* mid_amax;
    float* partials;
    bf16_t* out;
    int32_t tokens;
    int32_t hidden;
    int32_t inter;
    int32_t top_k;
    int32_t n_experts;
    float gate_cap;
    float up_cap;
    int32_t _pad;
};

struct Ink2MoeMxfp8Args {
    const bf16_t* x;
    const int32_t* ids;
    const float* weights;
    const int32_t* dst2src;
    const int32_t* expert_offsets;
    const uint8_t* w13;
    const uint8_t* w13_scale;
    const uint8_t* w2;
    const uint8_t* w2_scale;
    uint8_t* x_q;
    uint8_t* x_scale;
    bf16_t* mid_bf16;
    uint8_t* mid_q;
    uint8_t* mid_scale;
    float* partials;
    bf16_t* out;
    int32_t tokens;
    int32_t hidden;
    int32_t inter;
    int32_t top_k;
    int32_t n_experts;
    float gate_cap;
    float up_cap;
    int32_t _pad;
};

struct Ink2VisEmbedArgs {
    const bf16_t* patches_bthwc;
    bf16_t* pixels_out;
    int32_t* pos_yx_out;
    int32_t h_super;
    int32_t w_super;
    int32_t merge_size;
    int32_t patch_size;
    int32_t t_frames;
    int32_t _pad;
};

struct Ink2VisPosArgs {
    bf16_t* hidden;
    const bf16_t* pos_emb;
    const bf16_t* cls_emb;
    const bf16_t* cls_pos;
    int32_t h_super;
    int32_t w_super;
    int32_t merge_size;
    int32_t grid_size;
    int32_t width;
    int32_t _pad;
};

struct Ink2VisNormArgs {
    const bf16_t* x;
    const bf16_t* weight;
    const bf16_t* bias;
    bf16_t* out;
    int32_t rows;
    int32_t width;
    float eps;
    int32_t _pad;
};

struct Ink2VisAttnArgs {
    bf16_t* q;
    bf16_t* k;
    const bf16_t* v;
    const int32_t* pos_yx;
    bf16_t* out;
    int32_t seq_len;
    int32_t n_heads;
    int32_t head_dim;
    int32_t _pad;
};

struct Ink2VisElemArgs {
    bf16_t* x;
    const bf16_t* y;
    const bf16_t* z;
    bf16_t* out;
    int32_t rows;
    int32_t width;
    int32_t h_super;
    int32_t w_super;
    int32_t merge_size;
    int32_t _pad;
};

struct Ink2MtpMixArgs {
    const bf16_t* taps[8];
    const bf16_t* fuse_alpha;
    const bf16_t* norm_w;
    bf16_t* out;
    int32_t tokens;
    int32_t num_taps;
    int32_t alpha_row;
    int32_t hidden;
    float eps;
    int32_t _pad;
};

struct Ink2MtpAttnArgs {
    bf16_t* q;
    bf16_t* k;
    const bf16_t* v;
    const bf16_t* q_norm;
    const bf16_t* k_norm;
    bf16_t* ctx_k;
    bf16_t* ctx_v;
    bf16_t* out;
    const int32_t* pos_ptr;
    int32_t ctx_len;
    int32_t bs;
    int32_t n_q;
    int32_t n_kv;
    int32_t head_dim;
    int32_t is_local;
    int32_t sliding_window;
    int32_t cache_is_ring;
    int32_t cache_cap;
    float rope_theta;
    float eps;
    int32_t mode;
};

struct Ink2MtpRnnArgs {
    bf16_t* state;
    const int32_t* prev_tok;
    const bf16_t* markov_w1;
    const bf16_t* h_norm;
    const bf16_t* f_rnn;
    bf16_t* rnn_in_out;
    const bf16_t* rnn_bias;
    bf16_t* latent_out;
    int32_t rank;
    int32_t hidden;
    int32_t mode;
    int32_t _pad;
};

struct Ink2MtpRnnFusedArgs {
    const bf16_t* state_in;
    bf16_t* state_out;
    const int32_t* prev_tok;
    const bf16_t* markov_w1;
    const bf16_t* h_norm;
    const bf16_t* f_rnn;
    const bf16_t* rnn_proj_w;
    const bf16_t* rnn_bias;
    bf16_t* latent_out;
    int32_t rank;
    int32_t hidden;
    int32_t batch_pack;
    int32_t _pad;
};

struct Ink2MtpHeadArgs {
    const int32_t* anchor_tok;
    const bf16_t* embed_w;
    const bf16_t* embed_norm_w;
    const bf16_t* mask_embed;
    bf16_t* hidden_out;
    bf16_t* rnn_state;
    const float* base_logits;
    const float* bias_logits;
    const bf16_t* fold_bias;
    float* out_logits;
    int32_t* out_tok;
    const float* temp_ptr;
    const uint64_t* rng_ptr;
    int32_t bs;
    int32_t hidden;
    int32_t rank;
    int32_t vocab_size;
    int32_t unpadded_vocab;
    int32_t step_idx;
    float eps;
    float softcap;
};

struct Ink2AttnResNormArgs {
    const void* sources[10];
    const bf16_t* partial_addend;
    const float* queries;
    const bf16_t* norm_weights[3];
    bf16_t* norm_outs[3];
    int32_t num_sources;
    int32_t n_q;
    int32_t tokens;
    int32_t hidden;
    int32_t normalize_values;
    float ares_eps;
    float norm_eps;
    int32_t _pad;
};

struct Ink2AttnPrepArgs {
    const bf16_t* qpack;
    const bf16_t* k_in;
    const bf16_t* v_in;
    const bf16_t* q_scale;
    const bf16_t* rel_scale;
    const bf16_t* k_sconv_w;
    const bf16_t* v_sconv_w;
    const bf16_t* k_dyn_w;
    const bf16_t* v_dyn_w;
    const bf16_t* k_conv_cache;
    const bf16_t* v_conv_cache;
    const int32_t* pos_ptr;
    bf16_t* q_clipped;
    bf16_t* r_clipped;
    bf16_t* gate_out;
    bf16_t* sink_out;
    bf16_t* save_k;
    bf16_t* save_v;
    bf16_t* k_cache;
    bf16_t* v_cache;
    int32_t tokens;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t d_rel;
    int32_t kernel;
    int32_t is_dynamic;
    int32_t has_packed_kv;
    int32_t start_pos;
    int32_t log_floor;
    int32_t cache_is_ring;
    int32_t cache_cap;
    float log_alpha;
    float qk_clip;
    float rel_clip;
    float clip_eps;
    float rms_eps;
    int32_t _pad;
};

struct Ink2Sconv2dArgs {
    const bf16_t* x;
    const bf16_t* weight;
    const bf16_t* cache;
    bf16_t* out;
    bf16_t* save_x;
    const bf16_t* partial_prev;
    const bf16_t* attn_in;
    bf16_t* partial_out;
    bf16_t* save_block_out;
    int32_t tokens;
    int32_t dim;
    int32_t kernel;
    int32_t is_boundary;
};

struct Ink2CtrlBatchArgs {
    const float* dests[3];
    const float* msgs[3];
    const bf16_t* down_ws[3];
    const bf16_t* gain_ws[3];
    const bf16_t* forget_ws[3];
    const bf16_t* norm_ws[3];
    bf16_t* norm_cats;
    bf16_t* scratch_hs;
    float* ctrl_outs;
    bf16_t* norm_outs[3];
    int32_t tokens;
    int32_t hidden;
    int32_t rank;
    int32_t n_mods;
    float ctrl_eps;
    float norm_eps;
};

struct Ink2RouteFusedArgs {
    const bf16_t* x;
    const bf16_t* gate_w;
    const float* bias;
    float* logits_scratch;
    int32_t* out_ids;
    float* out_weights;
    int32_t* dst2src;
    int32_t* expert_offsets;
    int32_t tokens;
    int32_t hidden;
    int32_t n_experts;
    int32_t top_k;
    float route_scale;
    int32_t _pad;
};

struct Ink2MtpFoldSampleArgs {
    const bf16_t* latent;
    const bf16_t* fold_weight;
    const bf16_t* fold_bias;
    const float* base_logits;
    float* out_logits;
    float* part_vals;
    int32_t* part_idxs;
    int32_t* out_tok;
    const float* temp_ptr;
    const uint64_t* rng_ptr;
    int32_t vocab_size;
    int32_t unpadded_vocab;
    int32_t rank;
    int32_t step_idx;
    int32_t num_parts;
    int32_t write_logits;
    float softcap;
    int32_t _pad;
};

struct Ink2MoeRepackArgs {
    const uint8_t* src;
    uint8_t* dst;
    int32_t n_experts;
    int32_t rows;
    int32_t row_bytes;
    int32_t _pad;
};
static_assert(sizeof(Ink2MoeRepackArgs) == 32, "Ink2MoeRepackArgs layout");

struct Ink2MoePackBArgs {
    const uint8_t* src_q;
    const uint8_t* src_scale;
    const int32_t* dst2src;
    const int32_t* expert_offsets;
    uint8_t* dst_b;
    int32_t n_experts;
    int32_t top_k_div;
    int32_t row_bytes;
    int32_t scale_cols;
    int32_t chunk_shift;
    int32_t is_mxfp8;
    int32_t _pad;
};
static_assert(sizeof(Ink2MoePackBArgs) == 72, "Ink2MoePackBArgs layout");

struct Ink2MoePrepFusedArgs {
    const bf16_t* x;
    const bf16_t* gate_w;
    const float* bias;
    float* logits_scratch;
    int32_t* out_ids;
    float* out_weights;
    int32_t* dst2src;
    int32_t* expert_offsets;
    uint8_t* x_q;
    uint8_t* x_scale;
    float* x_amax;
    int32_t tokens;
    int32_t hidden;
    int32_t n_experts;
    int32_t top_k;
    float route_scale;
    int32_t is_mxfp8;
};
static_assert(sizeof(Ink2MoePrepFusedArgs) == 112, "Ink2MoePrepFusedArgs layout");

struct Ink2AttnResDualNormCatArgs {
    const void* dest_sources[10];
    const bf16_t* dest_addend;
    const float* dest_queries;
    const void* bank_sources[4];
    const float* msg_queries;
    float* dest_out;
    float* msg_out;
    bf16_t* norm_cats_out;
    int32_t num_dest_sources;
    int32_t num_bank_sources;
    int32_t n_dest_q;
    int32_t n_mods;
    int32_t tokens;
    int32_t hidden;
    int32_t normalize_values;
    float ares_eps;
    float ctrl_eps;
    int32_t _pad;
};
static_assert(sizeof(Ink2AttnResDualNormCatArgs) == 200, "Ink2AttnResDualNormCatArgs layout");

struct Ink2MtpFoldFp8Args {
    const bf16_t* latent;
    const uint8_t* fold_weight;
    const float* fold_scale;
    const bf16_t* fold_bias;
    const float* base_logits;
    float* out_logits;
    float* part_vals;
    int32_t* part_idxs;
    int32_t* out_tok;
    const float* temp_ptr;
    const uint64_t* rng_ptr;
    int32_t vocab_size;
    int32_t unpadded_vocab;
    int32_t rank;
    int32_t step_idx;
    int32_t num_parts;
    int32_t write_logits;
    float softcap;
    int32_t _pad;
};

struct Ink2Fp8QuantArgs {
    const bf16_t* src_bf16;
    uint8_t* dst_codes;
    float* dst_scales;
    int32_t rows;
    int32_t cols;
};

struct Ink2W8A16GemmArgs {
    const bf16_t* x_bf16;
    const uint8_t* w_codes;
    const float* w_scales;
    void* out;
    uint64_t scratch;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t mode;
    float softcap;
    int32_t _pad;
};

struct Ink2Fp8TcGemmArgs {
    const uint8_t* x_q;
    const uint8_t* x_scale;
    const uint8_t* w_codes;
    const float* w_scales;
    void* out;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t mode;
    float softcap;
    int32_t unpadded_n;
};
static_assert(sizeof(Ink2Fp8TcGemmArgs) == 64, "Ink2Fp8TcGemmArgs layout");

// SM120 hardware `QMMA.SF.16832` (`m16n8k32` E4M3 × E4M3 + UE8M0 1X scales),
// SM80/SM86 Ampere `2 x HMMA.16816.F16` Tensor-Core acceleration, and portable fallback.
LF_DEV void ink2_mma_mxfp8_m16n8k32(
    float (&d)[4],
    const uint32_t (&ra)[4],
    const uint32_t (&rb)[2],
    uint32_t sfa,
    uint32_t sfb
) {
#if LF_ARCH >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]),
          "r"(rb[0]), "r"(rb[1]),
          "r"(sfa), "r"(sfb)
    );
#elif LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int sh = (t0 & 1) * 16;
    int src_lo = (g << 2) | (t0 >> 1);
    int src_hi = (g << 2) | (2 + (t0 >> 1));

    uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa, g << 2) & 0xFFu;
    uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa, (g << 2) | 1) & 0xFFu;
    uint32_t sfb_n0 = __shfl_sync(0xffffffffu, sfb, (2 * t0) << 2) & 0xFFu;
    uint32_t sfb_n1 = __shfl_sync(0xffffffffu, sfb, (2 * t0 + 1) << 2) & 0xFFu;

    float raw[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int v2 = 0; v2 < 2; ++v2) {
        uint32_t a_r0 = v2 == 0 ? ra[0] : ra[2];
        uint32_t a_r1 = v2 == 0 ? ra[1] : ra[3];
        uint32_t b_c0 = v2 == 0 ? rb[0] : rb[1];

        uint32_t ha0 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, a_r0, src_lo) >> sh));
        uint32_t ha1 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, a_r1, src_lo) >> sh));
        uint32_t ha2 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, a_r0, src_hi) >> sh));
        uint32_t ha3 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, a_r1, src_hi) >> sh));
        uint32_t hb0 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, b_c0, src_lo) >> sh));
        uint32_t hb1 = lf_e4m3x2_to_f16x2_u32((uint16_t)(__shfl_sync(0xffffffffu, b_c0, src_hi) >> sh));

        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(raw[0]), "+f"(raw[1]), "+f"(raw[2]), "+f"(raw[3])
            : "r"(ha0), "r"(ha1), "r"(ha2), "r"(ha3), "r"(hb0), "r"(hb1));
    }

    float sa0 = lf_e8m0_value((uint8_t)sfa_m0);
    float sa1 = lf_e8m0_value((uint8_t)sfa_m1);
    float sb0 = (sfb_n0 == 0u) ? 0.f : lf_e8m0_value((uint8_t)sfb_n0);
    float sb1 = (sfb_n1 == 0u) ? 0.f : lf_e8m0_value((uint8_t)sfb_n1);
    d[0] += (raw[0] * sa0) * sb0;
    d[1] += (raw[1] * sa0) * sb1;
    d[2] += (raw[2] * sa1) * sb0;
    d[3] += (raw[3] * sa1) * sb1;
#else
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa, g << 2) & 0xFFu;
    uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa, (g << 2) | 1) & 0xFFu;
    float sa0 = lf_e8m0_value((uint8_t)sfa_m0);
    float sa1 = lf_e8m0_value((uint8_t)sfa_m1);

    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t0 + col_off;
        int src_lane_base = n << 2;
        uint32_t sfb_n = __shfl_sync(0xffffffffu, sfb, src_lane_base) & 0xFFu;
        float sb = lf_e8m0_value((uint8_t)sfb_n);
        float blk0 = 0.f, blk1 = 0.f;
        bool b_all_zero = (sfb_n == 0);
        for (int v2 = 0; v2 < 2; ++v2) {
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t a_w0 = __shfl_sync(0xffffffffu, v2 == 0 ? ra[0] : ra[2], (g << 2) | kt);
                uint32_t a_w1 = __shfl_sync(0xffffffffu, v2 == 0 ? ra[1] : ra[3], (g << 2) | kt);
                uint32_t b_w  = __shfl_sync(0xffffffffu, v2 == 0 ? rb[0] : rb[1], src_lane_base | kt);
                if ((b_w & 0x7f7f7f7fu) != 0) b_all_zero = false;
                for (int byte_i = 0; byte_i < 4; ++byte_i) {
                    float bv = lf_e4m3_to_f32((b_w >> (8 * byte_i)) & 0xFFu);
                    blk0 += lf_e4m3_to_f32((a_w0 >> (8 * byte_i)) & 0xFFu) * bv;
                    blk1 += lf_e4m3_to_f32((a_w1 >> (8 * byte_i)) & 0xFFu) * bv;
                }
            }
        }
        if (!b_all_zero) {
            d[col_off] += blk0 * sa0 * sb;
            d[2 + col_off] += blk1 * sa1 * sb;
        }
    }
#endif
}

struct Ink2VocabRedArgs {
    const float* logits;
    const float* draft_logits;
    const int32_t* anchor_tok;
    float* part_vals;
    int32_t* part_idxs;
    int32_t* out_tok;
    const float* temp_ptr;
    const uint64_t* rng_ptr;
    int32_t rows;
    int32_t vocab_size;
    int32_t unpadded_vocab;
    int32_t num_parts;
};

struct Ink2SpecAcceptArgs {
    int32_t* round_io;
    int32_t bs;
    int32_t width;
};

struct Ink2ShortlistGatherArgs {
    const int32_t* pairs;
    int32_t* sl_ids;
    const uint8_t* src_u_codes;
    const float* src_u_scales;
    uint8_t* dst_u_codes;
    float* dst_u_scales;
    const uint8_t* src_f_codes;
    const float* src_f_scales;
    const bf16_t* src_f_bias;
    uint8_t* dst_f_codes;
    float* dst_f_scales;
    bf16_t* dst_f_bias;
    int32_t count;
    int32_t hidden;
    int32_t rank;
    int32_t vocab_size;
};

struct Ink2RowsGemmSeg {
    const uint8_t* w_codes;
    const void* w_scales;
    const bf16_t* x_bf16;
    void* out;
    int32_t n;
    int32_t tile_end;
    int32_t flags; // bit0 = is_mxfp8, bit1 = is_bf16_w, bit2 = evict_first
    int32_t _pad;
};
static_assert(sizeof(Ink2RowsGemmSeg) == 48, "Ink2RowsGemmSeg layout");

struct Ink2RowsGemmArgs {
    Ink2RowsGemmSeg seg[3];
    int32_t* argmax_idxs;
    int32_t seg_count;
    int32_t m;
    int32_t k;
    int32_t mode; // 0 = bf16, 1 = f32, 2 = softcap f32, 3 = tile argmax
    float softcap;
    int32_t unpadded_n;
};
static_assert(sizeof(Ink2RowsGemmArgs) == 176, "Ink2RowsGemmArgs layout");

struct Ink2LoopBankPassArgs {
    const void* bank_sources[4];
    const float* all_queries;
    float* msg_f32_out;
    bf16_t* msg_norm_out;
    int32_t num_bank_sources;
    int32_t num_msgs;
    int32_t tokens;
    int32_t hidden;
    float ares_eps;
    float ctrl_eps;
};
static_assert(sizeof(Ink2LoopBankPassArgs) == 80, "Ink2LoopBankPassArgs layout");

struct Ink2CtrlClusterFp8Args {
    const float* dests[3];
    const bf16_t* dest_norms[3];
    const float* msgs[3];
    const bf16_t* msg_norms[3];
    const uint8_t* down_codes[3];
    const float* down_scales[3];
    const uint8_t* gf_codes[3];
    const float* gf_scales[3];
    const bf16_t* norm_ws[3];
    bf16_t* norm_outs[3];
    bf16_t* scratch_hs;
    float* ctrl_outs;
    uint32_t* ctrs;
    int32_t dest_norm_stride;
    int32_t msg_norm_stride;
    int32_t tokens;
    int32_t hidden;
    int32_t rank;
    int32_t n_mods;
    float norm_eps;
    int32_t _pad;
};
static_assert(sizeof(Ink2CtrlClusterFp8Args) == 296, "Ink2CtrlClusterFp8Args layout");

struct Ink2PrefetchL2Args {
    const void* ptrs[4];
    uint32_t sizes[4];
};
static_assert(sizeof(Ink2PrefetchL2Args) == 48, "Ink2PrefetchL2Args layout");

LF_DEV uint64_t ink2_evict_first_policy() {
    return 0ull;
}

LF_DEV void ink2_cp_async16_evict(void* smem, const void* g, uint64_t policy) {
    (void)policy;
#if LF_ARCH >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(lf_smem_u32(smem)), "l"(g) : "memory");
#else
    *(int4*)smem = *(const int4*)g;
#endif
}

LF_DEV void ink2_prefetch_l2_bulk(const void* g, uint32_t bytes) {
#if LF_ARCH >= 900
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(g), "r"(bytes) : "memory");
#elif LF_ARCH >= 800
    for (uint32_t off = 0; off < bytes; off += 128u) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)g + off));
    }
#else
    (void)g;
    (void)bytes;
#endif
}

// Block-wide sum reduction over up to 32 warps.
LF_DEV float ink2_block_sum(float v, float* smem) {
    v = lf_warp_sum(v);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float sum = (lane < nwarps) ? smem[lane] : 0.f;
    sum = lf_warp_sum(sum);
    __syncthreads();
    return sum;
}

// Inkling learned Q and relative scales are part of the vector whose L2 norm
// is clipped. Position-dependent temperature is applied after the projection.
template<bool Warp>
LF_DEV void ink2_clip_head(const bf16_t* src, const bf16_t* scale, bf16_t* dst,
                           int dim, float limit, float eps, float tau, float* scratch) {
    const int lane = threadIdx.x;
    const int stride = Warp ? 32 : blockDim.x;
    auto scaled = [&](int d) {
        return lf_bf(src[d]) * (scale ? lf_bf(scale[d]) : 1.f);
    };
    // Keep the common one-coordinate-per-thread case in registers.
    const float first = lane < dim ? scaled(lane) : 0.f;
    float sq = first * first;
    for (int d = lane + stride; d < dim; d += stride) {
        float x = scaled(d);
        sq += x * x;
    }
    sq = Warp ? lf_warp_sum(sq) : ink2_block_sum(sq, scratch);
    const float factor = fminf(1.f, limit / (sqrtf(sq) + eps)) * tau;
    if (lane < dim) dst[lane] = lf_tobf(first * factor);
    for (int d = lane + stride; d < dim; d += stride) {
        dst[d] = lf_tobf(scaled(d) * factor);
    }
}

// Block-wide max reduction over up to 32 warps.
LF_DEV float ink2_block_max(float v, float* smem) {
    v = lf_warp_max(v);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float mx = (lane < nwarps) ? smem[lane] : 0.f;
    mx = lf_warp_max(mx);
    __syncthreads();
    return mx;
}

LF_DEV float ink2_capped_swiglu(float g, float u, float gamma, float gate_cap, float up_cap) {
    float sig = 1.f / (1.f + expf(-g));
    float gc = gate_cap > 0.f ? gate_cap * tanhf(g / gate_cap) : g;
    float uc = up_cap > 0.f ? up_cap * tanhf(u / up_cap) : u;
    return gc * sig * uc * gamma;
}
