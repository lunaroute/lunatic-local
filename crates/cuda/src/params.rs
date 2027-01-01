//! `#[repr(C)]` argument structs for all Inkling 2 (`ink2_*`) CUDA kernels.
//! All 64-bit `DPtr` fields precede 32-bit scalar fields so there is zero implicit padding.

pub type DPtr = u64;
pub unsafe trait KernelArgs: Copy {}


macro_rules! impl_kargs {
    ($($t:ty),* $(,)?) => {
        $(
            // SAFETY: #[repr(C)] struct with 64-bit pointers followed by 32-bit scalars, matching C.
            unsafe impl KernelArgs for $t {}
        )*
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2EmbedArgs {
    pub tokens: DPtr,       // const i32* [T]
    pub embed_w: DPtr,      // const bf16* [vocab, H]
    pub norm_w: DPtr,       // const bf16* [H] (0 = skip norm)
    pub out: DPtr,          // bf16* [T, H]
    pub num_tokens: i32,
    pub hidden: i32,
    pub eps: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2RmsNormArgs {
    pub x: DPtr,            // const bf16* or const f32* [rows, dim]
    pub weight: DPtr,       // const bf16* [dim] (0 = no affine)
    pub out: DPtr,          // bf16* [rows, dim]
    pub rows: i32,
    pub dim: i32,
    pub eps: f32,
    pub input_is_f32: i32,  // 1 if x is f32*, 0 if bf16*
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2QkClipArgs {
    pub x: DPtr,            // const bf16* [tokens, n_heads, dim]
    pub scale: DPtr,        // const bf16* [n_heads, dim] (0 = none)
    pub out: DPtr,          // bf16* [tokens, n_heads, dim]
    pub pos_ptr: DPtr,      // const i32* [1] (0 = use start_pos)
    pub tokens: i32,
    pub n_heads: i32,
    pub dim: i32,
    pub start_pos: i32,
    pub log_floor: i32,     // <= 0 disables tau scaling
    pub log_alpha: f32,
    pub threshold: f32,
    pub eps: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2AttnResArgs {
    pub sources: [DPtr; 10], // const bf16* (or f32* when src_is_f32=1) [tokens, hidden]
    pub partial_addend: DPtr,// const bf16* [tokens, hidden] (0 = none)
    pub queries: DPtr,       // const f32* [n_q, hidden] (already scaled by hidden^-0.5)
    pub out: DPtr,           // f32* [n_q, tokens, hidden]
    pub num_sources: i32,
    pub n_q: i32,
    pub tokens: i32,
    pub hidden: i32,
    pub normalize_values: i32,
    pub src_is_f32: i32,
    pub eps: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2ControllerArgs {
    pub dest: DPtr,          // const f32* [tokens, hidden]
    pub msg: DPtr,           // const f32* [tokens, hidden]
    pub down_w: DPtr,        // const bf16* [rank, 2 * hidden]
    pub gain_w: DPtr,        // const bf16* [hidden, rank]
    pub forget_w: DPtr,      // const bf16* [hidden, rank]
    pub scratch_h: DPtr,     // bf16* [tokens, rank]
    pub out: DPtr,           // f32* [tokens, hidden]
    pub tokens: i32,
    pub hidden: i32,
    pub rank: i32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2ResidualAddArgs {
    pub partial_in: DPtr,    // const bf16* [tokens, hidden] (0 = boundary: attn + mlp)
    pub attn_out: DPtr,      // const bf16* [tokens, hidden]
    pub mlp_out: DPtr,       // const bf16* [tokens, hidden]
    pub partial_out: DPtr,   // bf16* [tokens, hidden]
    pub n_elems: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2SoftcapLogitsArgs {
    pub raw_logits: DPtr,    // const f32* or const bf16* [tokens, vocab_size]
    pub out_logits: DPtr,    // f32* [tokens, vocab_size]
    pub tokens: i32,
    pub vocab_size: i32,
    pub unpadded_vocab: i32,
    pub input_is_bf16: i32,
    pub softcap: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2SconvArgs {
    pub x: DPtr,             // const bf16* [tokens, dim]
    pub weight: DPtr,        // const bf16* static: [dim, kernel], dynamic: [kernel, dim]
    pub dyn_w: DPtr,         // const bf16* [tokens, n_heads, kernel] (0 if static)
    pub cache: DPtr,         // bf16* [kernel - 1, dim]
    pub out: DPtr,           // bf16* [tokens, dim]
    pub tokens: i32,
    pub dim: i32,
    pub n_heads: i32,
    pub kernel: i32,
    pub is_dynamic: i32,
    pub update_cache: i32,   // 1 = update cache in place; 0 = leave cache untouched (verify mode)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2SconvCommitArgs {
    pub verify_x: DPtr,      // const bf16* [verify_tokens, dim] (or u64* ptr-pair table in batched mode)
    pub cache: DPtr,         // bf16* [kernel - 1, dim] (in-place update by `accepted` rows)
    pub accepted: i32,
    pub dim: i32,
    pub kernel: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2UnpackQkvArgs {
    pub packed: DPtr,        // const bf16* [tokens, pack_cols]
    pub q_out: DPtr,         // bf16* [tokens, q_dim]
    pub r_out: DPtr,         // bf16* [tokens, r_dim]
    pub gate_out: DPtr,      // bf16* [tokens, q_dim]
    pub sink_out: DPtr,      // bf16* [tokens, n_heads]
    pub k_out: DPtr,         // bf16* [tokens, kv_dim] (0 if !has_kv)
    pub v_out: DPtr,         // bf16* [tokens, kv_dim] (0 if !has_kv)
    pub tokens: i32,
    pub q_dim: i32,
    pub r_dim: i32,
    pub n_heads: i32,
    pub kv_dim: i32,
    pub has_kv: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2GqaArgs {
    pub q_clipped: DPtr,     // const bf16* [tokens, n_heads, head_dim]
    pub k_conv: DPtr,        // const bf16* [tokens, n_kv_heads, head_dim]
    pub v_conv: DPtr,        // const bf16* [tokens, n_kv_heads, head_dim]
    pub r_clipped: DPtr,     // const bf16* [tokens, n_heads, d_rel]
    pub rel_proj: DPtr,      // const bf16* [d_rel, rel_extent]
    pub gate_raw: DPtr,      // const bf16* [tokens, n_heads * head_dim]
    pub sink_raw: DPtr,      // const bf16* [tokens, n_heads]
    pub k_cache: DPtr,       // bf16* [cache_cap, n_kv_heads * head_dim]
    pub v_cache: DPtr,       // bf16* [cache_cap, n_kv_heads * head_dim]
    pub out: DPtr,           // bf16* [tokens, n_heads * head_dim]
    pub pos_ptr: DPtr,       // const i32* [1] (0 = use start_pos)
    pub start_pos: i32,
    pub tokens: i32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub d_rel: i32,
    pub rel_extent: i32,
    pub is_local: i32,
    pub sliding_window: i32,
    pub cache_is_ring: i32,  // 1 if k_cache/v_cache wrap modulo `sliding_window + max_step` or `cache_cap`
    pub cache_cap: i32,
    pub qk_clip: f32,
    pub rms_eps: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2RouteArgs {
    pub logits: DPtr,        // const f32* or const bf16* [tokens, n_experts]
    pub bias: DPtr,          // const f32* [n_experts] (0 = none)
    pub out_ids: DPtr,       // i32* [tokens, top_k]
    pub out_weights: DPtr,   // f32* [tokens, top_k]
    pub tokens: i32,
    pub n_experts: i32,
    pub top_k: i32,
    pub logits_is_bf16: i32,
    pub route_scale: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoeBuildOffsetsArgs {
    pub ids: DPtr,             // const i32* [tokens * top_k]
    pub dst2src: DPtr,         // i32* [tokens * top_k] (sorted pair_idx)
    pub expert_offsets: DPtr,  // i32* [n_experts + 1]
    pub total_pairs: i32,
    pub n_experts: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoeNvfp4Args {
    pub x: DPtr,               // const bf16* [tokens, hidden]
    pub ids: DPtr,             // const i32* [tokens, top_k]
    pub weights: DPtr,         // const f32* [tokens, top_k]
    pub dst2src: DPtr,         // const i32* [tokens * top_k]
    pub expert_offsets: DPtr,  // const i32* [n_experts + 1]
    pub w13: DPtr,             // const u8* [n_experts, 2 * inter, hidden / 2]
    pub w13_scale: DPtr,       // const u8* [n_experts, 2 * inter, hidden / 16]
    pub w13_amax: DPtr,        // const f32* [n_experts]
    pub w13_denom: DPtr,       // const f32* [1]
    pub w2: DPtr,              // const u8* [n_experts, hidden, inter / 2]
    pub w2_scale: DPtr,        // const u8* [n_experts, hidden, inter / 16]
    pub w2_amax: DPtr,          // const f32* [n_experts]
    pub w2_denom: DPtr,        // const f32* [1]
    pub x_q: DPtr,             // u8* scratch [tokens, hidden / 2]
    pub x_scale: DPtr,         // u8* scratch [tokens, hidden / 16]
    pub x_amax: DPtr,          // f32* scratch [tokens]
    pub mid_bf16: DPtr,        // bf16* scratch [tokens * top_k, inter]
    pub mid_q: DPtr,           // u8* scratch [tokens * top_k, inter / 2]
    pub mid_scale: DPtr,       // u8* scratch [tokens * top_k, inter / 16]
    pub mid_amax: DPtr,        // f32* scratch [tokens * top_k]
    pub partials: DPtr,        // f32* scratch [tokens * top_k, hidden]
    pub out: DPtr,             // bf16* [tokens, hidden]
    pub tokens: i32,
    pub hidden: i32,
    pub inter: i32,
    pub top_k: i32,
    pub n_experts: i32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoeMxfp8Args {
    pub x: DPtr,               // const bf16* [tokens, hidden]
    pub ids: DPtr,             // const i32* [tokens, top_k]
    pub weights: DPtr,         // const f32* [tokens, top_k]
    pub dst2src: DPtr,         // const i32* [tokens * top_k]
    pub expert_offsets: DPtr,  // const i32* [n_experts + 1]
    pub w13: DPtr,             // const u8* [n_experts, 2 * inter, hidden]
    pub w13_scale: DPtr,       // const u8* [n_experts, 2 * inter, hidden / 32]
    pub w2: DPtr,              // const u8* [n_experts, hidden, inter]
    pub w2_scale: DPtr,        // const u8* [n_experts, hidden, inter / 32]
    pub x_q: DPtr,             // u8* scratch [tokens, hidden]
    pub x_scale: DPtr,         // u8* scratch [tokens, hidden / 32]
    pub mid_bf16: DPtr,        // bf16* scratch [tokens * top_k, inter]
    pub mid_q: DPtr,           // u8* scratch [tokens * top_k, inter]
    pub mid_scale: DPtr,       // u8* scratch [tokens * top_k, inter / 32]
    pub partials: DPtr,        // f32* scratch [tokens * top_k, hidden]
    pub out: DPtr,             // bf16* [tokens, hidden]
    pub tokens: i32,
    pub hidden: i32,
    pub inter: i32,
    pub top_k: i32,
    pub n_experts: i32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub _pad: i32, // bit 0: MMA repack; bit 2: Qwen4 (uncapped SwiGLU, route after W2)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2VisEmbedArgs {
    pub patches_bthwc: DPtr, // const bf16* [h_super * w_super, t_frames, side, side, 3]
    pub pixels_out: DPtr,    // bf16* [1 + h_super * w_super * m * m, p * p * 3]
    pub pos_yx_out: DPtr,    // i32* [1 + h_super * w_super * m * m, 2]
    pub h_super: i32,
    pub w_super: i32,
    pub merge_size: i32,
    pub patch_size: i32,
    pub t_frames: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2VisPosArgs {
    pub hidden: DPtr,        // bf16* [seq_len, width] (in-place add + CLS row 0 override)
    pub pos_emb: DPtr,       // const bf16* [grid_size * grid_size, width]
    pub cls_emb: DPtr,       // const bf16* [width]
    pub cls_pos: DPtr,       // const bf16* [width]
    pub h_super: i32,
    pub w_super: i32,
    pub merge_size: i32,
    pub grid_size: i32,
    pub width: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2VisNormArgs {
    pub x: DPtr,             // const bf16* [rows, width]
    pub weight: DPtr,        // const bf16* [width]
    pub bias: DPtr,          // const bf16* [width] (0 = none)
    pub out: DPtr,           // bf16* [rows, width]
    pub rows: i32,
    pub width: i32,
    pub eps: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2VisAttnArgs {
    pub q: DPtr,             // bf16* [seq_len, width] (rotated in place)
    pub k: DPtr,             // bf16* [seq_len, width] (rotated in place)
    pub v: DPtr,             // const bf16* [seq_len, width]
    pub pos_yx: DPtr,        // const i32* [seq_len, 2]
    pub out: DPtr,           // bf16* [seq_len, width]
    pub seq_len: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2VisElemArgs {
    pub x: DPtr,             // bf16* / const bf16*
    pub y: DPtr,             // const bf16* (bias or residual or gamma)
    pub z: DPtr,             // const bf16* (gamma for layerscale)
    pub out: DPtr,           // bf16*
    pub rows: i32,
    pub width: i32,
    pub h_super: i32,
    pub w_super: i32,
    pub merge_size: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MtpMixArgs {
    pub taps: [DPtr; 8],     // const bf16* [tokens, hidden]
    pub fuse_alpha: DPtr,    // const bf16* [(num_layers + 1) * num_taps]
    pub norm_w: DPtr,        // const bf16* [hidden]
    pub out: DPtr,           // bf16* [tokens, hidden]
    pub tokens: i32,
    pub num_taps: i32,
    pub alpha_row: i32,
    pub hidden: i32,
    pub eps: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MtpAttnArgs {
    pub q: DPtr,             // bf16* [bs, n_q * head_dim]
    pub k: DPtr,             // bf16* [bs, n_kv * head_dim]
    pub v: DPtr,             // const bf16* [bs, n_kv * head_dim]
    pub q_norm: DPtr,        // const bf16* [head_dim] (0 = skip)
    pub k_norm: DPtr,        // const bf16* [head_dim]
    pub ctx_k: DPtr,         // bf16* [cache_cap, n_kv * head_dim]
    pub ctx_v: DPtr,         // bf16* [cache_cap, n_kv * head_dim]
    pub out: DPtr,           // bf16* [bs, n_q * head_dim]
    pub pos_ptr: DPtr,       // const i32* [1] (0 = use ctx_len)
    pub ctx_len: i32,
    pub bs: i32,
    pub n_q: i32,
    pub n_kv: i32,
    pub head_dim: i32,
    pub is_local: i32,
    pub sliding_window: i32,
    pub cache_is_ring: i32,
    pub cache_cap: i32,
    pub rope_theta: f32,
    pub eps: f32,
    pub mode: i32,           // 0 = write ctx_k/ctx_v for `bs` committed rows; 1 = draft block GQA
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MtpRnnArgs {
    pub state: DPtr,         // bf16* [rank] (updated in place)
    pub prev_tok: DPtr,      // const i32* [1]
    pub markov_w1: DPtr,     // const bf16* [vocab, rank]
    pub h_norm: DPtr,        // const bf16* [hidden]
    pub f_rnn: DPtr,         // const bf16* [hidden]
    pub rnn_in_out: DPtr,    // bf16* [2 * rank + 2 * hidden] (mode 0) or proj_in [3 * rank] (mode 1)
    pub rnn_bias: DPtr,      // const bf16* [3 * rank]
    pub latent_out: DPtr,    // bf16* [rank]
    pub rank: i32,
    pub hidden: i32,
    pub mode: i32,           // 0 = pack rnn_in; 1 = apply bias + rnn_gates -> update state + write latent
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MtpRnnFusedArgs {
    pub state_in: DPtr,      // const bf16* [B, rank]
    pub state_out: DPtr,     // bf16* [B, rank] (ping-pong destination)
    pub prev_tok: DPtr,      // const i32* ([1] when batch_pack == 0, else [B, bs])
    pub markov_w1: DPtr,     // const bf16* [vocab, rank]
    pub h_norm: DPtr,        // const bf16* ([hidden] when batch_pack == 0, else [B, gamma, hidden])
    pub f_rnn: DPtr,         // const bf16* ([hidden] when batch_pack == 0, else const bf16* const* [B])
    pub rnn_proj_w: DPtr,    // const bf16* [3 * rank, 2 * rank + 2 * hidden]
    pub rnn_bias: DPtr,      // const bf16* [3 * rank]
    pub latent_out: DPtr,    // bf16* [B, rank]
    pub rank: i32,
    pub hidden: i32,
    pub batch_pack: i32,     // 0 = single-slot, else `(step_idx << 8) | bs`
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MtpHeadArgs {
    pub anchor_tok: DPtr,    // const i32* [1] (d_draft_toks[0])
    pub embed_w: DPtr,       // const bf16* [vocab, hidden]
    pub embed_norm_w: DPtr,  // const bf16* [hidden]
    pub mask_embed: DPtr,    // const bf16* [hidden]
    pub hidden_out: DPtr,    // bf16* [bs, hidden]
    pub rnn_state: DPtr,     // bf16* [rank] (zeroed in init_block)
    pub base_logits: DPtr,   // const f32* [vocab]
    pub bias_logits: DPtr,   // const f32* [vocab]
    pub fold_bias: DPtr,     // const bf16* [vocab]
    pub out_logits: DPtr,    // f32* [vocab]
    pub out_tok: DPtr,       // i32* [1] (d_draft_toks[step])
    pub temp_ptr: DPtr,      // const f32* [1] (temperature)
    pub rng_ptr: DPtr,       // const u64* [1] (rng seed)
    pub bs: i32,
    pub hidden: i32,
    pub rank: i32,
    pub vocab_size: i32,
    pub unpadded_vocab: i32,
    pub step_idx: i32,
    pub eps: f32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2AttnResNormArgs {
    pub sources: [DPtr; 10],     // const bf16* [tokens, hidden]
    pub partial_addend: DPtr,    // const bf16* [tokens, hidden] (0 = none)
    pub queries: DPtr,           // const f32* [n_q, hidden] (pre-scaled by hidden^-0.5)
    pub norm_weights: [DPtr; 3], // const bf16* [hidden] per q
    pub norm_outs: [DPtr; 3],    // bf16* [tokens, hidden] per q
    pub num_sources: i32,
    pub n_q: i32,
    pub tokens: i32,
    pub hidden: i32,
    pub normalize_values: i32,
    pub ares_eps: f32,
    pub norm_eps: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2AttnPrepArgs {
    pub qpack: DPtr,        // const bf16* [tokens, pack_cols]
    pub k_in: DPtr,         // const bf16* [tokens, kv_dim] (when has_packed_kv == 0)
    pub v_in: DPtr,         // const bf16* [tokens, kv_dim] (when has_packed_kv == 0)
    pub q_scale: DPtr,      // const bf16* [n_heads, head_dim]
    pub rel_scale: DPtr,    // const bf16* [n_heads, d_rel]
    pub k_sconv_w: DPtr,    // const bf16*
    pub v_sconv_w: DPtr,    // const bf16*
    pub k_dyn_w: DPtr,      // const bf16* [tokens, n_kv_heads, kernel] (0 if static)
    pub v_dyn_w: DPtr,      // const bf16* [tokens, n_kv_heads, kernel] (0 if static)
    pub k_conv_cache: DPtr, // const bf16* [kernel - 1, kv_dim]
    pub v_conv_cache: DPtr, // const bf16* [kernel - 1, kv_dim]
    pub pos_ptr: DPtr,      // const i32* [1] (0 = use start_pos)
    pub q_clipped: DPtr,    // bf16* [tokens, n_heads, head_dim]
    pub r_clipped: DPtr,    // bf16* [tokens, n_heads, d_rel]
    pub gate_out: DPtr,     // bf16* [tokens, q_dim]
    pub sink_out: DPtr,     // bf16* [tokens, n_heads]
    pub save_k: DPtr,       // bf16* [tokens, kv_dim] (0 = skip)
    pub save_v: DPtr,       // bf16* [tokens, kv_dim] (0 = skip)
    pub k_cache: DPtr,      // bf16* [cache_cap, kv_dim]
    pub v_cache: DPtr,      // bf16* [cache_cap, kv_dim]
    pub tokens: i32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub d_rel: i32,
    pub kernel: i32,
    pub is_dynamic: i32,
    pub has_packed_kv: i32,
    pub start_pos: i32,
    pub log_floor: i32,
    pub cache_is_ring: i32,
    pub cache_cap: i32,
    pub log_alpha: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub clip_eps: f32,
    pub rms_eps: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2Sconv2dArgs {
    pub x: DPtr,              // const bf16* [tokens, dim]
    pub weight: DPtr,         // const bf16* [dim, kernel]
    pub cache: DPtr,          // const bf16* [kernel - 1, dim]
    pub out: DPtr,            // bf16* [tokens, dim] (0 = skip if fused residual only)
    pub save_x: DPtr,         // bf16* [tokens, dim] (0 = skip)
    pub partial_prev: DPtr,   // const bf16* [tokens, dim]
    pub attn_in: DPtr,        // const bf16* [tokens, dim] (0 = no residual finalize)
    pub partial_out: DPtr,    // bf16* [tokens, dim] (0 = no residual finalize)
    pub save_block_out: DPtr, // bf16* [tokens, dim] (0 = skip; written on boundary)
    pub tokens: i32,
    pub dim: i32,
    pub kernel: i32,
    pub is_boundary: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2CtrlBatchArgs {
    pub dests: [DPtr; 3],     // const f32* [tokens, hidden] per mod
    pub msgs: [DPtr; 3],      // const f32* [tokens, hidden] per mod
    pub down_ws: [DPtr; 3],   // const bf16* [rank, 2 * hidden] per mod
    pub gain_ws: [DPtr; 3],   // const bf16* [hidden, rank] per mod
    pub forget_ws: [DPtr; 3], // const bf16* [hidden, rank] per mod
    pub norm_ws: [DPtr; 3],   // const bf16* [hidden] per mod
    pub norm_cats: DPtr,      // bf16* [n_mods, tokens, 2 * hidden]
    pub scratch_hs: DPtr,     // bf16* [n_mods, tokens, rank]
    pub ctrl_outs: DPtr,      // f32* [n_mods, tokens, hidden]
    pub norm_outs: [DPtr; 3], // bf16* [tokens, hidden] per mod
    pub tokens: i32,
    pub hidden: i32,
    pub rank: i32,
    pub n_mods: i32,
    pub ctrl_eps: f32,
    pub norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2RouteFusedArgs {
    pub x: DPtr,              // const bf16* [tokens, hidden]
    pub gate_w: DPtr,         // const bf16* [n_experts, hidden]
    pub bias: DPtr,           // const f32* [n_experts] (0 = none)
    pub logits_scratch: DPtr, // f32* [tokens, n_experts]
    pub out_ids: DPtr,        // i32* [tokens, top_k]
    pub out_weights: DPtr,    // f32* [tokens, top_k]
    pub dst2src: DPtr,        // i32* [tokens * top_k]
    pub expert_offsets: DPtr, // i32* [n_experts + 1]
    pub tokens: i32,
    pub hidden: i32,
    pub n_experts: i32,
    pub top_k: i32,
    pub route_scale: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MtpFoldSampleArgs {
    pub latent: DPtr,       // const bf16* [rank]
    pub fold_weight: DPtr,  // const bf16* [vocab_size, rank]
    pub fold_bias: DPtr,    // const bf16* [vocab_size]
    pub base_logits: DPtr,  // const f32* [vocab_size]
    pub out_logits: DPtr,   // f32* [vocab_size]
    pub part_vals: DPtr,    // f32* [num_parts]
    pub part_idxs: DPtr,    // i32* [num_parts]
    pub out_tok: DPtr,      // i32* [1]
    pub temp_ptr: DPtr,     // const f32* [1]
    pub rng_ptr: DPtr,      // const u64* [1]
    pub vocab_size: i32,
    pub unpadded_vocab: i32,
    pub rank: i32,
    pub step_idx: i32,
    pub num_parts: i32,
    pub write_logits: i32,
    pub softcap: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MtpFoldFp8Args {
    pub latent: DPtr,       // const bf16* [rank]
    pub fold_weight: DPtr,  // const u8* [vocab_size, rank] (e4m3)
    pub fold_scale: DPtr,   // const f32* [vocab_size]
    pub fold_bias: DPtr,    // const bf16* [vocab_size]
    pub base_logits: DPtr,  // const f32* [vocab_size]
    pub out_logits: DPtr,   // f32* [vocab_size]
    pub part_vals: DPtr,    // f32* [num_parts]
    pub part_idxs: DPtr,    // i32* [num_parts]
    pub out_tok: DPtr,      // i32* [1]
    pub temp_ptr: DPtr,     // const f32* [1]
    pub rng_ptr: DPtr,      // const u64* [1]
    pub vocab_size: i32,
    pub unpadded_vocab: i32,
    pub rank: i32,
    pub step_idx: i32,
    pub num_parts: i32,
    pub write_logits: i32,
    pub softcap: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2Fp8QuantArgs {
    pub src_bf16: DPtr,     // const bf16* [rows, cols]
    pub dst_codes: DPtr,    // u8* [rows, cols] (e4m3)
    pub dst_scales: DPtr,   // f32* [rows]
    pub rows: i32,
    pub cols: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2W8A16GemmArgs {
    pub x_bf16: DPtr,       // const bf16* [m, k]
    pub w_codes: DPtr,      // const u8* [n, k] (e4m3)
    pub w_scales: DPtr,     // const f32* [n]
    pub out: DPtr,          // bf16* (mode 0) or f32* (mode 1, 2) [m, n]
    pub scratch: DPtr,      // optional split-K partials + self-resetting arrival counters
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub mode: i32,          // 0 = BF16, 1 = F32, 2 = softcap F32
    pub softcap: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2VocabRedArgs {
    pub logits: DPtr,       // const f32* [rows, vocab_size]
    pub draft_logits: DPtr, // const f32* [gamma, vocab_size] (stochastic verify)
    pub anchor_tok: DPtr,   // const i32* [bs] (`[anchor, d_1..d_gamma]`)
    pub part_vals: DPtr,    // f32* [rows * num_parts * 4]
    pub part_idxs: DPtr,    // i32* [rows * num_parts]
    pub out_tok: DPtr,      // i32*
    pub temp_ptr: DPtr,     // const f32* [1]
    pub rng_ptr: DPtr,      // const u64* [1]
    pub rows: i32,
    pub vocab_size: i32,
    pub unpadded_vocab: i32,
    pub num_parts: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoeRepackArgs {
    pub src: DPtr,          // const u8* [n_experts, rows, row_bytes]
    pub dst: DPtr,          // u8* repacked tcgen05 tiles
    pub n_experts: i32,
    pub rows: i32,
    pub row_bytes: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoePackBArgs {
    pub src_q: DPtr,          // const u8* [src_rows, row_bytes]
    pub src_scale: DPtr,      // const u8* [src_rows, scale_cols]
    pub dst2src: DPtr,        // const i32* [total_pairs]
    pub expert_offsets: DPtr, // const i32* [n_experts + 1]
    pub dst_b: DPtr,          // u8* packed B tiles + SF512 scales
    pub n_experts: i32,
    pub top_k_div: i32,
    pub row_bytes: i32,
    pub scale_cols: i32,
    pub chunk_shift: i32,
    pub is_mxfp8: i32,
    pub _pad: i32,
}

pub const INK2_TC_DYN_SMEM: u32 = 147_456; // 144 KiB dynamic smem for sm_100a/sm_103a tcgen05 MoE

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2MoePrepFusedArgs {
    pub x: DPtr,              // const bf16* [tokens, hidden]
    pub gate_w: DPtr,         // const bf16* [n_experts, hidden]
    pub bias: DPtr,           // const f32* [n_experts] (0 = none)
    pub logits_scratch: DPtr, // f32* [tokens, n_experts]
    pub out_ids: DPtr,        // i32* [tokens, top_k]
    pub out_weights: DPtr,    // f32* [tokens, top_k]
    pub dst2src: DPtr,        // i32* [tokens * top_k]
    pub expert_offsets: DPtr, // i32* [n_experts + 2] (`[n_experts + 1]` = retirement counter)
    pub x_q: DPtr,            // u8* [tokens, hidden / 2 (nvfp4) or hidden (mxfp8)]
    pub x_scale: DPtr,        // u8* [tokens, hidden / 16 (nvfp4) or hidden / 32 (mxfp8)]
    pub x_amax: DPtr,         // f32* [tokens] (nvfp4; 0 for mxfp8)
    pub tokens: i32,
    pub hidden: i32,
    pub n_experts: i32,
    pub top_k: i32,
    pub route_scale: f32,
    pub is_mxfp8: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2AttnResDualNormCatArgs {
    pub dest_sources: [DPtr; 10], // const bf16* [tokens, hidden]
    pub dest_addend: DPtr,        // const bf16* [tokens, hidden] (0 = none)
    pub dest_queries: DPtr,       // const f32* [n_dest_q, hidden]
    pub bank_sources: [DPtr; 4],  // const bf16* [tokens, hidden]
    pub msg_queries: DPtr,        // const f32* [n_mods, hidden]
    pub dest_out: DPtr,           // f32* [n_dest_q * tokens, hidden]
    pub msg_out: DPtr,            // f32* [n_mods * tokens, hidden]
    pub norm_cats_out: DPtr,      // bf16* [n_mods * tokens, 2 * hidden]
    pub num_dest_sources: i32,
    pub num_bank_sources: i32,
    pub n_dest_q: i32,            // 1 or 3
    pub n_mods: i32,              // 1 or 3
    pub tokens: i32,
    pub hidden: i32,
    pub normalize_values: i32,
    pub ares_eps: f32,
    pub ctrl_eps: f32,
    pub _pad: i32,
}

#[inline]
pub const fn tc_sf512_offset(r: usize, kb: usize) -> usize {
    (r & 31) * 16 + ((r & 127) >> 5) * 4 + (kb & 3)
}

pub fn repack_codes_tc(src: &[u8], n_experts: usize, rows: usize, row_bytes: usize) -> Vec<u8> {
    assert_eq!(rows % 128, 0, "tcgen05 repack rows {rows} must be a multiple of 128");
    assert_eq!(row_bytes % 32, 0, "tcgen05 repack row_bytes {row_bytes} must be a multiple of 32");
    assert_eq!(src.len(), n_experts * rows * row_bytes);
    let m_tiles = rows / 128;
    let n_steps = row_bytes / 32;
    let mut dst = vec![0u8; src.len()];
    for e in 0..n_experts {
        for mt in 0..m_tiles {
            for ks in 0..n_steps {
                let tile_off = ((e * m_tiles + mt) * n_steps + ks) * 4096;
                for g in 0..16 {
                    for j in 0..8 {
                        let r = mt * 128 + g * 8 + j;
                        let src_row = (e * rows + r) * row_bytes + ks * 32;
                        for c in 0..2 {
                            let dst_off = tile_off + g * 256 + c * 128 + j * 16;
                            dst[dst_off..dst_off + 16]
                                .copy_from_slice(&src[src_row + c * 16..src_row + c * 16 + 16]);
                        }
                    }
                }
            }
        }
    }
    dst
}

pub fn repack_scales_tc(src: &[u8], n_experts: usize, rows: usize, scale_cols: usize) -> Vec<u8> {
    assert_eq!(rows % 128, 0, "tcgen05 repack rows {rows} must be a multiple of 128");
    assert_eq!(scale_cols % 4, 0, "tcgen05 repack scale_cols {scale_cols} must be a multiple of 4");
    assert_eq!(src.len(), n_experts * rows * scale_cols);
    let m_tiles = rows / 128;
    let n_sf = scale_cols / 4;
    let mut dst = vec![0u8; src.len()];
    for e in 0..n_experts {
        for mt in 0..m_tiles {
            for st in 0..n_sf {
                let tile_off = ((e * m_tiles + mt) * n_sf + st) * 512;
                for r_local in 0..128 {
                    let r = mt * 128 + r_local;
                    let src_off = (e * rows + r) * scale_cols + st * 4;
                    for kb in 0..4 {
                        dst[tile_off + tc_sf512_offset(r_local, kb)] = src[src_off + kb];
                    }
                }
            }
        }
    }
    dst
}

impl_kargs!(
    Ink2EmbedArgs,
    Ink2RmsNormArgs,
    Ink2QkClipArgs,
    Ink2AttnResArgs,
    Ink2AttnResNormArgs,
    Ink2ControllerArgs,
    Ink2CtrlBatchArgs,
    Ink2ResidualAddArgs,
    Ink2SoftcapLogitsArgs,
    Ink2SconvArgs,
    Ink2Sconv2dArgs,
    Ink2SconvCommitArgs,
    Ink2UnpackQkvArgs,
    Ink2AttnPrepArgs,
    Ink2GqaArgs,
    Ink2RouteArgs,
    Ink2RouteFusedArgs,
    Ink2MoeBuildOffsetsArgs,
    Ink2MoeNvfp4Args,
    Ink2MoeMxfp8Args,
    Ink2MoeRepackArgs,
    Ink2MoePackBArgs,
    Ink2MoePrepFusedArgs,
    Ink2AttnResDualNormCatArgs,
    Ink2VisEmbedArgs,
    Ink2VisPosArgs,
    Ink2VisNormArgs,
    Ink2VisAttnArgs,
    Ink2VisElemArgs,
    Ink2MtpMixArgs,
    Ink2MtpAttnArgs,
    Ink2MtpRnnArgs,
    Ink2MtpRnnFusedArgs,
    Ink2MtpHeadArgs,
    Ink2MtpFoldSampleArgs,
    Ink2MtpFoldFp8Args,
    Ink2Fp8QuantArgs,
    Ink2W8A16GemmArgs,
    Ink2Fp8TcGemmArgs,
    Ink2VocabRedArgs,
    Ink2SpecAcceptArgs,
    Ink2ShortlistGatherArgs,
    Ink2RowsGemmArgs,
    Ink2LoopBankPassArgs,
    Ink2CtrlClusterFp8Args,
    Ink2PrefetchL2Args,
    QscLinearArgs,
    QscQuantXArgs,
    QscMoeArgs,
    QscScreenArgs,
    QscSplitKReduceArgs,
    Tp2StepArgs,
    Tp2AllReduceArgs,
    Tp2VocabRedArgs,
    Q4HcArgs,
    Q4QscPleArgs,
    Q4GdnArgs,
    Q4QsaArgs,
    Q4MoeArgs,
    Q4ArgmaxArgs,
    FlintElemArgs,
    FlintAttnArgs,
    FlintMoeArgs,
    Q4EmbedHcArgs,
    Q4HcNormArgs,
    Q4HcMixArgs,
    Q4PleArgs,
    Q4GdnPrepArgs,
    Q4GdnDeltaArgs,
    Q4GdnCommitAllArgs,
    Q4QsaPrepArgs,
    Q4QsaAttendArgs,
    Q4ShexpArgs,
    Q4Df2ConvArgs,
    Q4Df2AttnArgs,
    Q4Df2SelectArgs,
    Q4QuantNvfp4Args,
    Q4PackMxfp8Args,
    Q4MtpPrepArgs,
    Q4MslotBindArgs,
);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2SpecAcceptArgs {
    pub round_io: DPtr,
    pub bs: i32,
    pub width: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2ShortlistGatherArgs {
    pub pairs: DPtr,
    pub sl_ids: DPtr,
    pub src_u_codes: DPtr,
    pub src_u_scales: DPtr,
    pub dst_u_codes: DPtr,
    pub dst_u_scales: DPtr,
    pub src_f_codes: DPtr,
    pub src_f_scales: DPtr,
    pub src_f_bias: DPtr,
    pub dst_f_codes: DPtr,
    pub dst_f_scales: DPtr,
    pub dst_f_bias: DPtr,
    pub count: i32,
    pub hidden: i32,
    pub rank: i32,
    pub vocab_size: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2Fp8TcGemmArgs {
    pub x_q: DPtr,
    pub x_scale: DPtr,
    pub w_codes: DPtr,
    pub w_scales: DPtr,
    pub out: DPtr,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub mode: i32,
    pub softcap: f32,
    pub unpadded_n: i32,
}
const _: () = assert!(std::mem::size_of::<Ink2Fp8TcGemmArgs>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2RowsGemmSeg {
    pub w_codes: DPtr,
    pub w_scales: DPtr,
    pub x_bf16: DPtr,
    pub out: DPtr,
    pub n: i32,
    pub tile_end: i32,
    pub flags: i32, // bit0 = is_mxfp8, bit1 = is_bf16_w, bit2 = evict_first
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Ink2RowsGemmSeg>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2RowsGemmArgs {
    pub seg: [Ink2RowsGemmSeg; 3],
    pub argmax_idxs: DPtr,
    pub seg_count: i32,
    pub m: i32,
    pub k: i32,
    pub mode: i32, // 0 = bf16, 1 = f32, 2 = softcap f32, 3 = tile argmax
    pub softcap: f32,
    pub unpadded_n: i32,
}
const _: () = assert!(std::mem::size_of::<Ink2RowsGemmArgs>() == 176);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2LoopBankPassArgs {
    pub bank_sources: [DPtr; 4],
    pub all_queries: DPtr,
    pub msg_f32_out: DPtr,
    pub msg_norm_out: DPtr,
    pub num_bank_sources: i32,
    pub num_msgs: i32,
    pub tokens: i32,
    pub hidden: i32,
    pub ares_eps: f32,
    pub ctrl_eps: f32,
}
const _: () = assert!(std::mem::size_of::<Ink2LoopBankPassArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2CtrlClusterFp8Args {
    pub dests: [DPtr; 3],
    pub dest_norms: [DPtr; 3],
    pub msgs: [DPtr; 3],
    pub msg_norms: [DPtr; 3],
    pub down_codes: [DPtr; 3],
    pub down_scales: [DPtr; 3],
    pub gf_codes: [DPtr; 3],
    pub gf_scales: [DPtr; 3],
    pub norm_ws: [DPtr; 3],
    pub norm_outs: [DPtr; 3],
    pub scratch_hs: DPtr,
    pub ctrl_outs: DPtr,
    pub ctrs: DPtr,
    pub dest_norm_stride: i32,
    pub msg_norm_stride: i32,
    pub tokens: i32,
    pub hidden: i32,
    pub rank: i32,
    pub n_mods: i32,
    pub norm_eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Ink2CtrlClusterFp8Args>() == 296);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ink2PrefetchL2Args {
    pub ptrs: [DPtr; 8],
    pub sizes: [u32; 8],
}
const _: () = assert!(std::mem::size_of::<Ink2PrefetchL2Args>() == 96);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscLinearArgs {
    pub codes: DPtr,
    pub params: DPtr,
    pub x: DPtr,
    pub x_q8_ds: DPtr,
    pub tensor_sc: DPtr,
    pub out: DPtr,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub fmt: i32,
    pub mode: i32,
    pub softcap: f32,
    pub unpadded_n: i32,
    pub x_is_q8: i32,
}
const _: () = assert!(std::mem::size_of::<QscLinearArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscQuantXArgs {
    pub x_bf16: DPtr,
    pub x_q8: DPtr,
    pub x_ds: DPtr,
    pub rows: i32,
    pub cols: i32,
}
const _: () = assert!(std::mem::size_of::<QscQuantXArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscMoeArgs {
    pub x_bf16: DPtr,
    pub x_q8: DPtr,
    pub x_ds: DPtr,
    pub dst2src: DPtr,
    pub expert_offsets: DPtr,
    pub weights: DPtr,
    pub w13_codes: DPtr,
    pub w13_params: DPtr,
    pub w13_exp_scale: DPtr,
    pub w2_codes: DPtr,
    pub w2_params: DPtr,
    pub w2_exp_scale: DPtr,
    pub mid_q8: DPtr,
    pub mid_ds: DPtr,
    pub partials: DPtr,
    pub tokens: i32,
    pub hidden: i32,
    pub inter: i32,
    pub top_k: i32,
    pub n_experts: i32,
    pub w13_fmt: i32,
    pub w2_fmt: i32,
    pub act_kind: i32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub w3_codes: DPtr,
    pub w3_params: DPtr,
    pub w3_fmt: i32,
    pub _pad_w3: i32,
}
const _: () = assert!(std::mem::size_of::<QscMoeArgs>() == 184);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscScreenArgs {
    pub hi4: DPtr,       // const u8* [rows, n_blocks, 128] (or raw Q6_K codes during repack)
    pub lo2: DPtr,       // const u8* [rows, n_blocks, 64]
    pub params: DPtr,    // const u8* [rows, n_blocks, 18]
    pub x_q8: DPtr,      // const i8* [m, k]
    pub x_ds: DPtr,      // const float2* [m, k / 16]
    pub x_abs: DPtr,     // float* [m, k / 16]
    pub upper: DPtr,     // float* [m, rows] (aliased to d_logits)
    pub meta: DPtr,      // u64* [m, 4]: [best_lb, best_c, best_exact, thr_bits]
    pub out_vals: DPtr,  // float* [m] (optional, 0 = skip)
    pub out_idxs: DPtr,  // u32* [m] (writes best_row + vocab_off)
    pub tensor_sc: DPtr, // const float* (0 = 1.0f)
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub vocab_off: i32,
}
const _: () = assert!(std::mem::size_of::<QscScreenArgs>() == 104);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscSplitKReduceArgs {
    pub partials: DPtr,    // const f32* [split_k, total_elems]
    pub out: DPtr,         // bf16* (mode=0) or f32* (mode=1,2) [total_elems]
    pub total_elems: i32,  // m * n
    pub split_k: i32,
    pub mode: i32,
    pub unpadded_n: i32,
    pub n: i32,
    pub softcap: f32,
}
const _: () = assert!(std::mem::size_of::<QscSplitKReduceArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Tp2StepArgs {
    pub state: DPtr,
}
const _: () = assert!(std::mem::size_of::<Tp2StepArgs>() == 8);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Tp2AllReduceArgs {
    pub state: DPtr,
    pub local_in: DPtr,
    pub residual_in: DPtr,
    pub norm_w: DPtr,
    pub remote_inbox_base: DPtr,
    pub local_inbox_base: DPtr,
    pub remote_flags: DPtr,
    pub local_flags: DPtr,
    pub sum_out: DPtr,
    pub norm_out: DPtr,
    pub q8_out: DPtr,
    pub q8_ds_out: DPtr,
    pub rows: i32,
    pub hidden: i32,
    pub slot_stride_elems: i32,
    pub sync_idx: i32,
    pub syncs_per_step: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<Tp2AllReduceArgs>() == 120);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Tp2VocabRedArgs {
    pub state: DPtr,
    pub local_logits: DPtr,
    pub draft_toks: DPtr,
    pub remote_pkt_base: DPtr,
    pub local_pkt_base: DPtr,
    pub remote_flags: DPtr,
    pub local_flags: DPtr,
    pub out_toks: DPtr,
    pub rows: i32,
    pub local_vocab: i32,
    pub vocab_offset: i32,
    pub unpadded_vocab: i32,
    pub sync_idx: i32,
    pub syncs_per_step: i32,
    pub spec_margin: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Tp2VocabRedArgs>() == 96);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PpTransferArgs {
    pub state_seq: DPtr,
    pub src: DPtr,
    pub dst: DPtr,
    pub ring_base: DPtr,
    pub ready_flags: DPtr,
    pub free_flags: DPtr,
    pub elems: i32,
    pub slot_stride_elems: i32,
    pub fixed_slot: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<PpTransferArgs>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PpPleGatherArgs {
    pub state_seq: DPtr,
    pub local_bf16: DPtr,
    pub shared_bf16: DPtr,
    pub dst_bf16: DPtr,
    pub ready_flags: DPtr,
    pub free_flags: DPtr,
    pub m: i32,
    pub local_dim: i32,
    pub full_dim: i32,
    pub col_offset: i32,
    pub rank_id: i32,
    pub world_size: i32,
    pub slot_stride_elems: i32,
    pub stage0_tp_size: i32,
}
const _: () = assert!(std::mem::size_of::<PpPleGatherArgs>() == 80);
impl_kargs!(PpTransferArgs, PpPleGatherArgs);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4HcArgs {
    pub tokens: DPtr,
    pub embed_w: DPtr,
    pub res_hc: DPtr,
    pub sub_in: DPtr,
    pub norm_w: DPtr,
    pub inject_w: DPtr,
    pub out_f32: DPtr,
    pub out_bf16: DPtr,
    pub out_q8: DPtr,
    pub out_ds: DPtr,
    pub m: i32,
    pub n_embd: i32,
    pub hc: i32,
    pub low_rank: i32,
    pub stride: i32,
    pub flags: i32,
    pub eps: f32,
    pub inv_hc: f32,
}
const _: () = assert!(std::mem::size_of::<Q4HcArgs>() == 112);

// ===================== Qwen4 (`sm_120a`) Kernel Argument Structs =====================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4EmbedHcArgs {
    pub tokens: DPtr,       // const i32* [M]
    pub embed_w: DPtr,      // const bf16* [vocab, hidden]
    pub res_hc: DPtr,       // bf16* [M, hc * hidden]
    pub m: i32,
    pub hidden: i32,
    pub hc: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Q4EmbedHcArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4HcNormArgs {
    pub res_hc: DPtr,       // bf16* [M, hc * hidden] (in/out when blk_out != 0)
    pub blk_out: DPtr,      // const bf16* [M, hidden] (0 = norm only)
    pub shexp_out: DPtr,    // const bf16* [M, hidden] (0 = none)
    pub inject: DPtr,       // const f32* [M, hc] (pre-sigmoid raw lo_inj / hc)
    pub w_norm: DPtr,       // const f32* [hc * hidden] (pre-folded 1 + w)
    pub xn_out: DPtr,       // bf16* [M, hc * hidden]
    pub m: i32,
    pub hidden: i32,
    pub hc: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<Q4HcNormArgs>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4HcMixArgs {
    pub xn_bf16: DPtr,      // const bf16* [M, hc * hidden]
    pub w_down_codes: DPtr, // const u8* (MXFP8) or const bf16* [lr + hc_inj, hc * hidden]
    pub w_down_scales: DPtr,// const u8* (UE8M0) [lr + hc_inj, hc * hidden / 32] (0 if BF16)
    pub w_up_codes: DPtr,   // const u8* (MXFP8) or const bf16* [hc * hidden, lr] (16-row interleaved)
    pub w_up_scales: DPtr,  // const u8* (UE8M0) [hc * hidden, lr / 32] (0 if BF16)
    pub part_buf: DPtr,     // f32* [8, M, 260] Split-K partials (or lo_inj_f32 [M, lr + hc_inj])
    pub lo_bf16: DPtr,      // bf16* [M, lr]
    pub gate_f32: DPtr,     // f32* or bf16* [M, hc * hidden] (for M > 16 prefill)
    pub inject_out: DPtr,   // f32* [M, hc] (0 if !has_inject)
    pub mixed_out: DPtr,    // bf16* [M, hidden]
    pub tap_out: DPtr,      // bf16* [M, tap_stride] + tap_col_off (0 = no DFlash2 tap)
    pub m: i32,
    pub hidden: i32,
    pub hc: i32,
    pub lr: i32,
    pub has_inject: i32,
    pub is_mxfp8: i32,
    pub tap_stride: i32,
    pub tap_col_off: i32,
}
const _: () = assert!(std::mem::size_of::<Q4HcMixArgs>() == 120);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4QscPleArgs {
    pub row_indices: DPtr,
    pub ple_codes: DPtr,
    pub ple_params: DPtr,
    pub out_bf16: DPtr,
    pub out_q8: DPtr,
    pub out_ds: DPtr,
    pub ple_key: DPtr,
    pub ple_val: DPtr,
    pub res_hc: DPtr,
    pub norms_cat: DPtr,
    pub conv_w: DPtr,
    pub conv_state: DPtr,
    pub gated: DPtr,
    pub normed: DPtr,
    pub frame: DPtr,
    pub m: i32,
    pub n_embd: i32,
    pub hc: i32,
    pub local_heads: i32,
    pub head_dim: i32,
    pub row_offset: i32,
    pub fmt_and_flags: i32,
    pub _pad: i32,
    pub scale: f32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<Q4QscPleArgs>() == 160);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4GdnArgs {
    pub qkvz: DPtr,
    pub ba: DPtr,
    pub conv_w: DPtr,
    pub conv_state: DPtr,
    pub ssm_dt: DPtr,
    pub ssm_a: DPtr,
    pub ssm_norm: DPtr,
    pub qkv_silu: DPtr,
    pub gb: DPtr,
    pub gdn_state: DPtr,
    pub delta_out: DPtr,
    pub out_bf16: DPtr,
    pub out_q8: DPtr,
    pub out_ds: DPtr,
    pub frame: DPtr,
    pub m: i32,
    pub gdn_idx: i32,
    pub n_gdn: i32,
    pub n_k_heads: i32,
    pub n_v_heads: i32,
    pub d_state: i32,
    pub flags: i32,
    pub eps: f32,
    pub row_slot: DPtr,
    pub row_pos: DPtr,
    pub kv_slot_stride: i64,
}
const _: () = assert!(std::mem::size_of::<Q4GdnArgs>() == 176);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4QsaArgs {
    pub q_gate: DPtr,
    pub k_in: DPtr,
    pub v_in: DPtr,
    pub qk_norms: DPtr,
    pub q_out: DPtr,
    pub gate_out: DPtr,
    pub kv_cache: DPtr,
    pub idx_q: DPtr,
    pub idx_k_in: DPtr,
    pub idx_norms: DPtr,
    pub idx_raw: DPtr,
    pub idx_pool: DPtr,
    pub idx_scores: DPtr,
    pub idx_sel: DPtr,
    pub part_o: DPtr,
    pub part_ml: DPtr,
    pub out_bf16: DPtr,
    pub out_q8: DPtr,
    pub out_ds: DPtr,
    pub frame: DPtr,
    pub m: i32,
    pub layer: i32,
    pub ctx: i32,
    pub n_head: i32,
    pub n_kv: i32,
    pub hd: i32,
    pub n_rot: i32,
    pub idx_n_head: i32,
    pub idx_hd: i32,
    pub top_blk: i32,
    pub split_k_and_flags: i32,
    pub eps: f32,
    pub rope_base: f32,
    pub kq_scale: f32,
    pub row_slot: DPtr,
    pub row_pos: DPtr,
    pub kv_slot_stride: i64,
}
const _: () = assert!(std::mem::size_of::<Q4QsaArgs>() == 240);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4MoeArgs {
    pub router_logits: DPtr,
    pub out_ids: DPtr,
    pub out_weights: DPtr,
    pub expert_offsets: DPtr,
    pub dst2src: DPtr,
    pub sh_gate: DPtr,
    pub sh_up: DPtr,
    pub sh_bf16: DPtr,
    pub sh_q8: DPtr,
    pub sh_ds: DPtr,
    pub exp_partials: DPtr,
    pub sh_down: DPtr,
    pub cur_f32: DPtr,
    pub shexp_gate_w: DPtr,
    pub inject_w: DPtr,
    pub res_hc_or_bf16: DPtr,
    pub m: i32,
    pub n_embd: i32,
    pub n_experts: i32,
    pub top_k: i32,
    pub sh_inter: i32,
    pub hc: i32,
    pub write_bf16_partial: i32,
    pub route_scale: f32,
}
const _: () = assert!(std::mem::size_of::<Q4MoeArgs>() == 160);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4ArgmaxArgs {
    pub logits: DPtr,
    pub part_vals: DPtr,
    pub part_idxs: DPtr,
    pub out_toks: DPtr,
    pub m: i32,
    pub vocab: i32,
    pub num_parts: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Q4ArgmaxArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FlintElemArgs {
    pub tokens: DPtr,
    pub embed_w: DPtr,
    pub h: DPtr,
    pub sub_in: DPtr,
    pub norm_w: DPtr,
    pub out_bf16: DPtr,
    pub out_q8: DPtr,
    pub out_ds: DPtr,
    pub m: i32,
    pub dim: i32,
    pub flags: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<FlintElemArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FlintAttnArgs {
    pub q: DPtr,
    pub k_in: DPtr,
    pub v_in: DPtr,
    pub qk_norms: DPtr,
    pub sinks: DPtr,
    pub kv_cache: DPtr,
    pub part_o: DPtr,
    pub part_ml: DPtr,
    pub out_bf16: DPtr,
    pub out_q8: DPtr,
    pub out_ds: DPtr,
    pub frame: DPtr,
    pub m: i32,
    pub layer_slot: i32,
    pub kv_len: i32,
    pub n_head: i32,
    pub n_kv: i32,
    pub n_swa: i32,
    pub split_k_and_flags: i32,
    pub eps: f32,
    pub rope_base: f32,
    pub kq_scale: f32,
}
const _: () = assert!(std::mem::size_of::<FlintAttnArgs>() == 136);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FlintMoeArgs {
    pub router_logits: DPtr,
    pub out_ids: DPtr,
    pub out_weights: DPtr,
    pub expert_offsets: DPtr,
    pub dst2src: DPtr,
    pub gate_in: DPtr,
    pub up_in: DPtr,
    pub sw_bf16: DPtr,
    pub sw_q8: DPtr,
    pub sw_ds: DPtr,
    pub exp_partials: DPtr,
    pub sh_down: DPtr,
    pub sh_gate_w: DPtr,
    pub sh_input: DPtr,
    pub h_or_bf16: DPtr,
    pub next_norm_w: DPtr,
    pub next_bf16: DPtr,
    pub next_q8: DPtr,
    pub next_ds: DPtr,
    pub m: i32,
    pub dim: i32,
    pub n_experts: i32,
    pub top_k: i32,
    pub gating_and_flags: i32,
    pub route_scale: f32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<FlintMoeArgs>() == 184);

// ===================== Muse Glimmer 1.5 (`muse-glimmer`) Kernel Argument Structs =====================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerEmbArgs {
    pub raw_emb: DPtr,    // const float* [m, dim]
    pub h: DPtr,          // float* [m, dim] (out: unweighted RMSNorm residual x)
    pub pre_norm_w: DPtr, // const float* [dim]
    pub out_bf16: DPtr,   // bf16_t* [m, dim]
    pub out_q8: DPtr,     // int8_t* [m, dim]
    pub out_ds: DPtr,     // float2* [m, dim/16]
    pub m: i32,
    pub dim: i32,
    pub eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<GlimmerEmbArgs>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerPostArgs {
    pub sub_in: DPtr,      // const float* or bf16_t* [m, dim] (bit0 of flags = bf16)
    pub h: DPtr,           // float* [m, dim] (in/out residual x)
    pub post_norm_w: DPtr, // const float* [dim]
    pub pre_norm_w: DPtr,  // const float* [dim]
    pub out_bf16: DPtr,    // bf16_t* [m, dim]
    pub out_q8: DPtr,      // int8_t* [m, dim]
    pub out_ds: DPtr,      // float2* [m, dim/16]
    pub tap_out: DPtr,     // bf16_t* [m, tap_row_stride] base (or 0)
    pub m: i32,
    pub dim: i32,
    pub flags: i32,        // bit0: sub_in is bf16
    pub tap_col_off: i32,  // element offset inside tap row (tap_idx * dim)
    pub tap_row_stride: i32,
    pub eps_post: f32,
    pub eps_pre: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<GlimmerPostArgs>() == 96);



#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerQ4kAttnArgs {
    pub q: DPtr,        // float* [m, n_head*128] (in: raw Q; out: normalized+RoPE Q)
    pub k_in: DPtr,     // const float* [m, n_kv*128]
    pub v_in: DPtr,     // const float* [m, n_kv*128]
    pub qk_norms: DPtr, // const float* [256] (q_norm[128], k_norm[128])
    pub kv_cache: DPtr, // uint32_t* packed F16 KV [layer_slot, kv_len, 2*n_kv, 64 u32]
    pub part_o: DPtr,   // float* [split_k * m * n_head * 128]
    pub part_ml: DPtr,  // float2* [split_k * m * n_head]
    pub out_bf16: DPtr, // bf16_t* [m, n_head*128]
    pub out_q8: DPtr,   // int8_t* [m, n_head*128]
    pub out_ds: DPtr,   // float2* [m, n_head*8]
    pub gate: DPtr,     // const float* [m, n_head*128] (optional, 0 = none)
    pub frame: DPtr,    // const int32_t* frame: frame[0] = pos0 (device-updated for CUDA Graphs)
    pub m: i32,
    pub n_head: i32,
    pub n_kv: i32,
    pub layer_slot: i32,
    pub kv_len: i32,
    pub n_swa: i32,
    pub split_k: i32,
    pub flags: i32,     // bit0: is_swa, bit1: use_rope
    pub eps: f32,
    pub rope_base: f32,
    pub scale: f32,
    pub _pad: i32,
    pub q_src: DPtr, // optional split-K Q partial planes (0 = read a.q directly)
    pub q_split: i32,
    pub k_split: i32,
    pub v_split: i32,
    pub gate_split: i32,
}
const _: () = assert!(std::mem::size_of::<GlimmerQ4kAttnArgs>() == 168);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerTpArgs {
    pub state: DPtr,     // TpNState* (same layout as Tp2State)
    pub local_in: DPtr,  // const float* [rows, hidden] (or local logits [rows, local_vocab])
    pub sum_out: DPtr,   // float* [rows, hidden]
    pub inboxes: DPtr,   // host-mapped float* reserved slot payload rings
    pub flags: DPtr,     // host-mapped uint64_t* release/acquire flags
    pub pkts: DPtr,      // host-mapped 16B vocab packet rings
    pub out_toks: DPtr,  // int32_t* [rows]
    pub rank: i32,
    pub n_ranks: i32,
    pub slot_stride_elems: i32,
    pub rows: i32,
    pub hidden: i32,
    pub sync_idx: i32,
    pub syncs_per_step: i32,
    pub local_vocab: i32,
    pub vocab_offset: i32,
    pub unpadded_vocab: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<GlimmerTpArgs>() == 104);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerGemmArgs {
    pub codes: DPtr,    // const uint8_t* [n, k/256 * 128]
    pub params: DPtr,   // const uint8_t* [n, k/256 * 16]
    pub x_q8: DPtr,     // const int8_t* [m, k]
    pub x_ds: DPtr,     // const float2* [m, k/16]
    pub out: DPtr,      // float* [m, n] (split_k == 1)
    pub partials: DPtr, // float* [split_k, m, n] (split_k > 1)
    pub n: i32,
    pub k: i32,
    pub m: i32,
    pub split_k: i32,
    pub out_is_bf16: i32,
    pub compact_base: i32, // zero or one plus the FP16 scale base in tiled headers
}
const _: () = assert!(std::mem::size_of::<GlimmerGemmArgs>() == 72);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerGemmGroup {
    pub proj: [GlimmerGemmArgs; 4],
    pub end: [i32; 4], // exclusive CTA offsets in the flattened grid
}
const _: () = assert!(std::mem::size_of::<GlimmerGemmGroup>() == 304);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerSwigluArgs {
    pub gate: DPtr,
    pub up: DPtr,
    pub out_bf16: DPtr,
    pub out_q8: DPtr,
    pub out_ds: DPtr,
    pub dim: i32,
    pub split_k: i32,
}
const _: () = assert!(std::mem::size_of::<GlimmerSwigluArgs>() == 48);

impl_kargs!(GlimmerEmbArgs, GlimmerPostArgs, GlimmerQ4kAttnArgs, GlimmerTpArgs, GlimmerGemmArgs, GlimmerGemmGroup, GlimmerSwigluArgs);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4PleArgs {
    pub res_hc: DPtr,       // bf16* [M, hc * hidden] (in/out)
    pub ple_kv: DPtr,       // const bf16* [M, (hc + 1) * hidden] ([key_raw: hc*H | val: H])
    pub norm_key: DPtr,     // const f32* [hc * hidden]
    pub norm_query: DPtr,   // const f32* [hc * hidden]
    pub norm_conv: DPtr,    // const f32* [hc * hidden]
    pub conv1d_w: DPtr,     // const f32* [hc * hidden, kern]
    pub conv_hist: DPtr,    // bf16* [hist, hc * hidden] (oldest first)
    pub gated_buf: DPtr,    // bf16* [M, hc * hidden]
    pub normed_buf: DPtr,   // bf16* [M, hc * hidden]
    pub d_accepted: DPtr,   // const i32* (0 = use `accepted` scalar)
    pub slot_hist_ptrs: DPtr,// const u64* [M] (0 = single-slot `conv_hist`)
    pub m: i32,
    pub hidden: i32,
    pub hc: i32,
    pub kern: i32,
    pub dil: i32,
    pub accepted: i32,
    pub update_hist: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<Q4PleArgs>() == 120);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4PleDevGatherArgs {
    pub multipliers: [u64; 8],
    pub shard_ptrs: DPtr,            // const u64* [n_shards]
    pub prefix_rows: DPtr,           // const u32* [n_shards]
    pub tok_ids: DPtr,
    pub d_prev: DPtr,
    pub fp8_lut: DPtr,
    pub out_bf16: DPtr,
    pub d_accepted: DPtr,
    pub head_offsets: [u32; 32],
    pub head_vocab_sizes: [u32; 32],
    pub m: i32,
    pub n_shards: i32,
    pub ngram_size: i32,
    pub heads_per_ngram: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub eos_token_id: u32,
    pub is_fp8: i32,
}
impl Default for Q4PleDevGatherArgs {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}
const _: () = assert!(std::mem::size_of::<Q4PleDevGatherArgs>() == 408);
impl_kargs!(Q4PleDevGatherArgs);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4GdnPrepArgs {
    pub qkvz: DPtr,         // const bf16* [M, conv_dim + val_dim]
    pub ba: DPtr,           // const bf16* [M, 2 * n_v_heads] (or inside qkvz when ba == 0)
    pub conv1d_w: DPtr,     // const f32* [conv_dim, kern]
    pub dt_bias: DPtr,      // const f32* [n_v_heads]
    pub ssm_a: DPtr,        // const f32* [n_v_heads] (-exp(A_log))
    pub conv_state: DPtr,   // bf16* [kern - 1, conv_dim]
    pub slot_conv_ptrs: DPtr,// const u64* [M] (0 = single-slot)
    pub q_out: DPtr,        // f32* [M, n_k_heads * d_state] (pre-scaled by 1/sqrt(d_state))
    pub k_out: DPtr,        // f32* [M, n_k_heads * d_state]
    pub v_out: DPtr,        // f32* [M, n_v_heads * d_state]
    pub beta_out: DPtr,     // f32* [M, n_v_heads]
    pub decay_out: DPtr,    // f32* [M, n_v_heads] (exp(g))
    pub m: i32,
    pub n_k_heads: i32,
    pub n_v_heads: i32,
    pub d_state: i32,
    pub kern: i32,
    pub update_conv: i32,
    pub eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Q4GdnPrepArgs>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4GdnDeltaArgs {
    pub q_in: DPtr,         // const f32* [M, n_k_heads * d_state]
    pub k_in: DPtr,         // const f32* [M, n_k_heads * d_state]
    pub v_in: DPtr,         // const f32* [M, n_v_heads * d_state]
    pub beta_in: DPtr,      // const f32* [M, n_v_heads]
    pub decay_in: DPtr,     // const f32* [M, n_v_heads]
    pub qkvz: DPtr,         // const bf16* [M, conv_dim + val_dim] (reads z at offset conv_dim)
    pub ssm_norm: DPtr,     // const f32* [d_state]
    pub ssm_state: DPtr,    // f32* or bf16* [n_v_heads, d_state, d_state]
    pub slot_ssm_ptrs: DPtr,// const u64* [B] (0 = single-slot)
    pub attn_raw: DPtr,     // f32* [M, n_v_heads * d_state]
    pub gated_out: DPtr,    // bf16* [M, n_v_heads * d_state]
    pub seq_tokens: i32,    // M for single-slot, 1 for batched multi-slot decode
    pub batch_b: i32,       // 1 for single-slot, B for multi-slot
    pub n_k_heads: i32,
    pub n_v_heads: i32,
    pub d_state: i32,
    pub state_is_bf16: i32,
    pub update_state: i32,
    pub sigmoid_gate: i32,
    pub eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Q4GdnDeltaArgs>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4GdnCommitAllArgs {
    pub k_taps: DPtr,       // const f32* [n_gdn, max_w, n_k_heads * d_state]
    pub v_taps: DPtr,       // const f32* [n_gdn, max_w, n_v_heads * d_state]
    pub beta_taps: DPtr,    // const f32* [n_gdn, max_w, n_v_heads]
    pub decay_taps: DPtr,   // const f32* [n_gdn, max_w, n_v_heads]
    pub qkv_taps: DPtr,     // const bf16* [n_gdn, max_w, qkvz_stride]
    pub ssm_ptrs: DPtr,     // const u64* [n_gdn]
    pub conv_ptrs: DPtr,    // const u64* [n_gdn]
    pub d_accepted: DPtr,   // const i32* [1]
    pub max_w: i32,
    pub qkvz_stride: i32,
    pub n_k_heads: i32,
    pub n_v_heads: i32,
    pub d_state: i32,
    pub kern: i32,
    pub state_is_bf16: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Q4GdnCommitAllArgs>() == 96);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4QsaPrepArgs {
    pub qkv_idx: DPtr,      // const bf16* [M, qsa_pack_cols]
    pub q_norm: DPtr,       // const f32* [hd]
    pub k_norm: DPtr,       // const f32* [hd]
    pub idx_q_norm: DPtr,   // const f32* [idx_hd]
    pub idx_k_norm: DPtr,   // const f32* [idx_hd]
    pub k_cache: DPtr,      // u8* (FP8) or bf16* [ctx, nkv * hd]
    pub v_cache: DPtr,      // u8* (FP8) or bf16* [ctx, nkv * hd]
    pub kv_scales: DPtr,    // half* [ctx, 2 * nkv] (K scales then V scales; 0 if BF16 KV)
    pub idx_k_tail: DPtr,   // f32* [tail_cap, idx_hd]
    pub idx_k_pool: DPtr,   // u8* [max_pools, idx_hd] (FP8 E4M3)
    pub idx_k_pscale: DPtr, // half* [max_pools]
    pub q_out: DPtr,        // bf16* [M, nh * hd]
    pub gate_out: DPtr,     // bf16* [M, nh * hd]
    pub idx_q_out: DPtr,    // bf16* [M, idx_nh * idx_hd]
    pub d_pos: DPtr,        // const i32* (0 = use start_pos; or slot_pos [M] when batched!=0)
    pub slot_kv_base: DPtr, // const u64* [M * 5] (k_ptr, v_ptr, sc_ptr, tail_ptr, pool_ptr_and_sc) when batched!=0
    pub m: i32,
    pub start_pos: i32,
    pub nh: i32,
    pub nkv: i32,
    pub hd: i32,
    pub idx_nh: i32,
    pub idx_hd: i32,
    pub rotary_dim: i32,
    pub kpool: i32,
    pub tail_cap: i32,
    pub kv_fp8: i32,
    pub batched: i32,
    pub rope_theta: f32,
    pub eps: f32,
    pub hot_k: DPtr,
    pub hot_v: DPtr,
    pub hot_scales: DPtr,
    pub hot_cap: i32,
    pub _hot_pad: i32,
}
const _: () = assert!(std::mem::size_of::<Q4QsaPrepArgs>() == 216);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4QsaAttendArgs {
    pub q_in: DPtr,         // const bf16* [M, nh * hd]
    pub gate_in: DPtr,      // const bf16* [M, nh * hd]
    pub idx_q_in: DPtr,     // const bf16* [M, idx_nh * idx_hd]
    pub k_cache: DPtr,      // const u8* or bf16* [ctx, nkv * hd]
    pub v_cache: DPtr,      // const u8* or bf16* [ctx, nkv * hd]
    pub kv_scales: DPtr,    // const half* [ctx, 2 * nkv]
    pub idx_k_pool: DPtr,   // const u8* [max_pools, idx_hd]
    pub idx_k_pscale: DPtr, // const half* [max_pools]
    pub pool_scores: DPtr,  // f32* [M, scores_stride]
    pub sel_indices: DPtr,  // i32* [M, sel_stride]
    pub sel_counts: DPtr,   // i32* [M] (-1 = dense causal 0..=pos)
    pub split_lse: DPtr,    // f32* [M, nh, num_splits, 2] (max, sum)
    pub split_acc: DPtr,    // f32* [M, nh, num_splits, hd]
    pub d_pos: DPtr,        // const i32* (0 = use start_pos; or slot_pos [M] when batched!=0)
    pub slot_kv_base: DPtr, // const u64* [M * 8] when batched!=0
    pub out_bf16: DPtr,     // bf16* [M, nh * hd]
    pub m: i32,
    pub start_pos: i32,
    pub nh: i32,
    pub nkv: i32,
    pub hd: i32,
    pub idx_nh: i32,
    pub idx_hd: i32,
    pub kpool: i32,
    pub top_pools: i32,     // 512 (= 2048 / 4)
    pub scores_stride: i32,
    pub sel_stride: i32,
    pub num_splits: i32,
    pub kv_fp8: i32,
    pub batched: i32,
    pub hot_k: DPtr,
    pub hot_v: DPtr,
    pub hot_scales: DPtr,
    pub hot_cap: i32,
    pub _hot_pad: i32,
}
const _: () = assert!(std::mem::size_of::<Q4QsaAttendArgs>() == 216);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4ShexpArgs {
    pub w13_out: DPtr,      // const bf16* or f32* [M, 2 * inter] (interleaved gate, up or concat)
    pub gate_inp_w: DPtr,   // const bf16* [hidden]
    pub x_in: DPtr,         // const bf16* [M, hidden]
    pub mid_out: DPtr,      // bf16* [M, inter]
    pub moe_partials: DPtr, // const f32* [M * top_k, hidden]
    pub shexp_out: DPtr,    // const bf16* [M, hidden]
    pub ffn_out: DPtr,      // bf16* [M, hidden]
    pub m: i32,
    pub hidden: i32,
    pub inter: i32,
    pub top_k: i32,
}
const _: () = assert!(std::mem::size_of::<Q4ShexpArgs>() == 72);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4Df2ConvArgs {
    pub x_in: DPtr,         // const bf16* [M, hidden]
    pub residual: DPtr,     // const bf16* [M, hidden] (for finish_add_norm)
    pub norm_w: DPtr,       // const bf16* [hidden] (optional post_norm)
    pub base_k: DPtr,       // const bf16* [2, kern, hidden]
    pub dyn_k: DPtr,        // const bf16* [M, 2 * kern * groups]
    pub out_conv: DPtr,     // bf16* [M, hidden]
    pub out_res: DPtr,      // bf16* [M, hidden] (updated residual)
    pub m: i32,
    pub hidden: i32,
    pub kern: i32,          // 2
    pub group_size: i32,    // 16
    pub side: i32,          // 0 = prepare, 1 = finish + residual (+ optional norm)
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<Q4Df2ConvArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4Df2AttnArgs {
    pub q_raw: DPtr,        // const bf16* [8, nh * hd]
    pub kv_raw: DPtr,       // const bf16* [M_kv, 2 * nkv * hd] ([k | v])
    pub q_norm: DPtr,       // const bf16* [hd]
    pub k_norm: DPtr,       // const bf16* [hd]
    pub k_ring: DPtr,       // bf16* [win, nkv * hd]
    pub v_ring: DPtr,       // bf16* [win, nkv * hd]
    pub k_noise: DPtr,      // bf16* [8, nkv * hd]
    pub v_noise: DPtr,      // bf16* [8, nkv * hd]
    pub d_pos: DPtr,        // const i32* [B]
    pub d_count: DPtr,      // const i32* [B] (for commit: d_accepted[b]; 0 = use `count`)
    pub d_slot_ids: DPtr,   // const i32* [B] (slot index into per-slot k_ring/v_ring; 0 = slot 0)
    pub out_bf16: DPtr,     // bf16* [B * 8, nh * hd]
    pub pos_offset: i32,    // -count or explicit start_pos when d_pos == 0
    pub count: i32,
    pub nh: i32,
    pub nkv: i32,
    pub hd: i32,
    pub win: i32,           // 2048
    pub rope_theta: f32,
    pub eps: f32,
    pub causal: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Q4Df2AttnArgs>() == 136);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4Df2SelectArgs {
    pub logits_f32: DPtr,   // const f32* [steps, sl_len] (7 x 49152 or vocab)
    pub sl_ids: DPtr,       // const i32* [sl_len] (0 = identity 0..sl_len)
    pub h_proj: DPtr,       // const bf16* [steps, rank]
    pub pred_book: DPtr,    // const bf16* [vocab, rank]
    pub succ_book: DPtr,    // const bf16* [vocab, rank]
    pub top_vals: DPtr,     // f32* [steps, top_k]
    pub top_ids: DPtr,      // i32* [steps, top_k]
    pub d_anchor: DPtr,     // const i32* [1] (bonus token from target verify)
    pub d_accepted: DPtr,   // const i32* [1]
    pub d_pos: DPtr,        // i32* [1]
    pub d_verify_toks: DPtr,// i32* [max_w] (writes [anchor, draft_1..draft_7])
    pub round_out_host: DPtr,// i32* [16] pinned host summary [accepted, bonus, draft_1..7, new_pos]
    pub embed_w: DPtr,      // const bf16* [vocab, hidden] (for init_block8)
    pub mask_embed: DPtr,   // const bf16* [hidden]
    pub block_out: DPtr,    // bf16* [8, hidden]
    pub steps: i32,         // 7
    pub sl_len: i32,        // 49152 or 248320
    pub rank: i32,          // 256
    pub top_k: i32,         // 16
    pub hidden: i32,        // 2048
    pub out_mult: f32,      // 1.0
    pub valid_vocab: i32,   // valid token count when scoring a padded head
    pub post_softcap: f32,  // 0 disables post-correction softcap
    pub confidences: DPtr,  // optional f32 [B, steps]
}
const _: () = assert!(std::mem::size_of::<Q4Df2SelectArgs>() == 160);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4QuantNvfp4Args {
    pub src: DPtr,          // const bf16* [rows, cols] or const u8* (FP8 E4M3)
    pub src_scale: DPtr,    // const f32* [scale_rows, scale_cols] (0 if BF16)
    pub dst_codes: DPtr,    // u8* [rows, cols / 2]
    pub dst_scales: DPtr,   // u8* [rows, cols / 16] (F8_E4M3)
    pub dst_amax: DPtr,     // f32* [1] (writes weight_scale_2 = max_abs / 1536.0)
    pub scratch_max: DPtr,  // u32* [1] (atomicMax float bits)
    pub rows: i32,
    pub cols: i32,
    pub scale_cols: i32,
    pub blk_size: i32,      // 128 for 128x128 FP8 block scale, 0 for scalar scale / BF16
}
const _: () = assert!(std::mem::size_of::<Q4QuantNvfp4Args>() == 64);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4PackMxfp8Args {
    pub src: DPtr,
    pub scales: DPtr,
    pub codes: DPtr,
    pub dst_scales: DPtr,
    pub rows: i32,
    pub cols: i32,
    pub scale_rows: i32,
    pub scale_cols: i32,
    pub row_offset: i32,
    pub col_offset: i32,
    pub projection: i32,
    pub repack: i32,
}
const _: () = assert!(std::mem::size_of::<Q4PackMxfp8Args>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4MtpPrepArgs {
    pub tok_ids: DPtr,      // const i32* [M]
    pub embed_w: DPtr,      // const bf16* [vocab, hidden]
    pub h_in: DPtr,         // const bf16* [M, hc * hidden]
    pub enorm_w: DPtr,      // const f32* [hidden] (pre-folded 1 + w)
    pub hnorm_w: DPtr,      // const f32* [hc * hidden] (pre-folded 1 + w)
    pub eh_cat_out: DPtr,   // bf16* [M * hc, 2 * hidden]
    pub m: i32,
    pub hidden: i32,
    pub hc: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<Q4MtpPrepArgs>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4MslotBindArgs {
    pub slot_ids: DPtr,     // const i32* [B]
    pub table_ple: DPtr,    // const u64* [max_slots]
    pub table_gdn_s: DPtr,  // const u64* [n_gdn * max_slots]
    pub table_gdn_c: DPtr,  // const u64* [n_gdn * max_slots]
    pub table_qsa: DPtr,    // const u64* [n_qsa * max_slots * 5]
    pub out_ple: DPtr,      // u64* [B]
    pub out_gdn_s: DPtr,    // u64* [n_gdn * B]
    pub out_gdn_c: DPtr,    // u64* [n_gdn * B]
    pub out_qsa: DPtr,      // u64* [n_qsa * B * 5]
    pub batch_b: i32,
    pub max_slots: i32,
    pub n_gdn: i32,
    pub n_qsa: i32,
}
const _: () = assert!(std::mem::size_of::<Q4MslotBindArgs>() == 88);

// ===================== Native Audio / ASR (`asr_*`) Kernel Argument Structs =====================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AsrGemmArgs {
    pub w_codes: DPtr,   // weight codes (F16 / BF16 / Q8_0 / Q5_0 / Q4_1 / Q4_0)
    pub w_params: DPtr,  // weight params (F16 scales / half2(d,m) / 6B [d,qh] / 0)
    pub x_f16: DPtr,     // const __half* [n_tok, k] row-major
    pub out_f16: DPtr,   // __half* [n_tok, m_rows] row-major
    pub m_rows: i32,     // output feature dim (rows of W)
    pub n_tok: i32,      // sequence length / pixel count (rows of X)
    pub k: i32,          // inner dim (multiple of 32)
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<AsrGemmArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AsrOpArgs {
    pub b0: DPtr,
    pub b1: DPtr,
    pub b2: DPtr,
    pub b3: DPtr,
    pub b4: DPtr,
    pub b5: DPtr,
    pub b6: DPtr,
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub a5: u32,
    pub f0: f32,
    pub f1: f32,
}
const _: () = assert!(std::mem::size_of::<AsrOpArgs>() == 88);

impl_kargs!(AsrGemmArgs, AsrOpArgs);

/// `diar_mel_f16` (GPU log-mel rFFT frontend for Nemotron-3-Diarization) kernel arguments.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DiarMelArgs {
    pub pcm: DPtr,       // const float* (uploaded pcm slice starting at `pcm_lo`)
    pub out: DPtr,       // uint16_t* f16 log-mel [rows, 128]
    pub window: DPtr,    // const float* [512]
    pub tw_re: DPtr,     // const float* [255]  (256-pt complex FFT twiddles)
    pub tw_im: DPtr,     // const float* [255]
    pub bit_rev: DPtr,   // const uint16_t* [256]
    pub unpack_re: DPtr, // const float* [257]  (W_512^k)
    pub unpack_im: DPtr, // const float* [257]
    pub fb: DPtr,        // const float* [128, 257]
    pub ranges: DPtr,    // const uint16_t* [128, 2]
    pub pcm_lo: i64,     // global sample index of pcm[0]
    pub pcm_len: i32,    // full recording sample count
    pub f0: i32,         // first mel frame index (global)
    pub rows: i32,       // mel frames in this chunk
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<DiarMelArgs>() == 104);

/// Generic Qwen3-TTS CUDA kernel argument struct (`tts_ops.cu`): 8 pointers, 8 u32, 4 f32.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TtsOpArgs {
    pub b0: DPtr,
    pub b1: DPtr,
    pub b2: DPtr,
    pub b3: DPtr,
    pub b4: DPtr,
    pub b5: DPtr,
    pub b6: DPtr,
    pub b7: DPtr,
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub a3: u32,
    pub a4: u32,
    pub a5: u32,
    pub a6: u32,
    pub a7: u32,
    pub f0: f32,
    pub f1: f32,
    pub f2: f32,
    pub f3: f32,
}
const _: () = assert!(std::mem::size_of::<TtsOpArgs>() == 112);

impl_kargs!(TtsOpArgs);
impl_kargs!(DiarMelArgs);

// ===================== NemoChonk (`Mistral 5` / `nc_*`) Kernel Argument Structs =====================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcEmbedWideArgs {
    pub tokens: DPtr,      // const i32* [num_tokens]
    pub embed_w: DPtr,     // const bf16* [vocab_size, dim]
    pub streams_out: DPtr, // bf16* [num_tokens, num_residuals, dim]
    pub num_tokens: i32,
    pub dim: i32,
    pub num_residuals: i32,
    pub vocab_size: i32,
}
const _: () = assert!(std::mem::size_of::<NcEmbedWideArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcWideResArgs {
    pub streams: DPtr,         // bf16* [num_tokens, num_residuals, dim] (in-place updated if update != 0)
    pub update: DPtr,          // const bf16* [num_tokens, dim] (0 to skip write)
    pub extra_update: DPtr,    // const bf16* [num_tokens, dim] (optional second branch addend, e.g. shared_out)
    pub write_logit: DPtr,     // const bf16* [num_residuals]
    pub retention_logit: DPtr, // const bf16* [num_residuals] (0 => retention = 1.0)
    pub read_logit1: DPtr,     // const bf16* [num_residuals] (0 to skip read 1)
    pub norm_w1: DPtr,         // const bf16* [dim]
    pub out1: DPtr,            // bf16* [num_tokens, dim]
    pub read_logit2: DPtr,     // const bf16* [num_residuals] (0 to skip read 2)
    pub norm_w2: DPtr,         // const bf16* [dim]
    pub out2: DPtr,            // bf16* [num_tokens, dim]
    pub num_tokens: i32,
    pub dim: i32,
    pub num_residuals: i32,
    pub max_forget: f32,
    pub eps: f32,
    /// Bit 0: GGUF pre-activated hyper-connection coefficients (`sigmoid(read)`,
    /// `2*sigmoid(write)`, `diag(1 - max_forget*sigmoid(-ret))`). Bit 1: F32 coefficient buffers.
    /// Bit 2: full `num_residuals x num_residuals` `mix3` matrix (GGUF) instead of diagonal retention.
    pub flags: i32,
    /// const f32* [num_residuals * num_residuals] full mix matrix (GGUF, `flags & 4`).
    pub mix3: DPtr,
}
const _: () = assert!(std::mem::size_of::<NcWideResArgs>() == 120);

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct NcPackRowsArgs {
    pub src: DPtr,
    pub dst: DPtr,
    pub m: i32,
    pub cols: i32,
    pub dst_stride: i32,
    pub dst_off: i32,
}
const _: () = assert!(std::mem::size_of::<NcPackRowsArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcClampRelu2Args {
    pub inp: DPtr, // const bf16* [n_elems]
    pub out: DPtr, // bf16* [n_elems]
    pub n_elems: i32,
    pub clamp_scale: f32,
}
const _: () = assert!(std::mem::size_of::<NcClampRelu2Args>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcLayerNormArgs {
    pub inp: DPtr,    // const bf16* [rows, dim]
    pub weight: DPtr, // const bf16* [dim]
    pub bias: DPtr,   // const bf16* [dim]
    pub out: DPtr,    // bf16* [rows, dim]
    pub rows: i32,
    pub dim: i32,
    pub eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcLayerNormArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcGdpConvArgs {
    pub proj_all: DPtr,   // const bf16* [num_tokens, proj_stride] (first conv_dim cols are Q|K|V)
    pub conv_w: DPtr,     // const bf16* [conv_dim, 4]
    pub conv_state: DPtr, // bf16* [conv_dim, 3] (rolling causal history)
    pub qkv_out: DPtr,    // bf16* [num_tokens, conv_dim]
    pub conv_ckpts: DPtr, // optional bf16* [num_tokens - 1, conv_dim, 3] (0 to skip)
    pub num_tokens: i32,
    pub conv_dim: i32,
    pub proj_stride: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcGdpConvArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcGdpPrepArgs {
    pub qkv_conv: DPtr,    // const bf16* [num_tokens, conv_dim]
    pub proj_all: DPtr,    // const bf16* [num_tokens, proj_stride]
    pub a_log: DPtr,       // const bf16* [n_heads] (HF) or pre-negated f32 [n_heads] (GGUF)
    pub dt_bias: DPtr,     // const bf16* [n_heads] (HF) or f32 [n_heads] (GGUF)
    pub prep_qk_out: DPtr, // f32* [num_tokens, n_heads, 4, 128] ([k0, k1, k2, q_scaled])
    pub prep_gb_out: DPtr, // f32* [num_tokens, n_heads, 4] ([g, beta0, beta1, beta2])
    pub num_tokens: i32,
    pub n_heads: i32,
    pub proj_stride: i32,
    /// Bit 0: GGUF update-major (`u * H + h`) K/V/beta layout. Bit 1: f32 `a_log`/`dt_bias`.
    pub flags: i32,
    /// GGUF `ssm.decay_min` lower bound (`< 0` enables the clamp).
    pub decay_min: f32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NcGdpPrepArgs>() == 72);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcGdpRecurArgs {
    pub qkv_conv: DPtr,    // const bf16* [num_tokens, conv_dim]
    pub proj_all: DPtr,    // const bf16* [num_tokens, proj_stride] (cols conv_dim.. hold gate|decay|beta)
    pub a_log: DPtr,       // const bf16* [n_heads]
    pub dt_bias: DPtr,     // const bf16* [n_heads]
    pub o_norm_w: DPtr,    // const bf16* [n_heads * 64]
    pub gdp_state: DPtr,   // f32* [n_heads * 8, 32, 32] (or [n_heads * 4, 64, 32])
    pub o_raw_f32: DPtr,   // f32* [num_tokens, n_heads * 64] (pre-RMSNorm gated readout)
    pub out: DPtr,         // bf16* [num_tokens, n_heads * 64]
    pub state_ckpts: DPtr, // optional f32* [num_tokens - 1, n_heads * 8, 32, 32] (0 to skip)
    pub prep_qk: DPtr,     // optional const f32* [num_tokens, n_heads, 4, 128] (0 => inline norm)
    pub prep_gb: DPtr,     // optional const f32* [num_tokens, n_heads, 4] (0 => inline norm)
    pub num_tokens: i32,
    pub n_heads: i32,
    pub proj_stride: i32,
    pub eps: f32,
    /// Bit 0: GGUF update-major (`u * H + h`) V layout. Bit 1: f32 `a_log`/`dt_bias`.
    pub flags: i32,
    pub decay_min: f32,
}
const _: () = assert!(std::mem::size_of::<NcGdpRecurArgs>() == 112);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcDsaKvWriteArgs {
    pub qkv: DPtr,             // const bf16* [num_tokens, (n_heads + 2) * head_dim]
    pub iq_bf16: DPtr,         // const bf16* [num_tokens, dsa_n_heads * dsa_head_dim]
    pub ik_weights_bf16: DPtr, // const bf16* [num_tokens, dsa_head_dim + dsa_n_heads]
    pub k_norm_w: DPtr,        // const bf16* [dsa_head_dim]
    pub k_norm_b: DPtr,        // const bf16* [dsa_head_dim]
    pub kv_cache: DPtr,        // u8* [max_ctx, 528] (fp8_ds_mla) or bf16* [max_ctx, 512]
    pub idx_cache: DPtr,       // u8* [max_ctx, 132]
    pub iq_fp8_out: DPtr,      // u8* [num_tokens, dsa_n_heads * dsa_head_dim]
    pub iw_scaled_out: DPtr,   // f32* [num_tokens, dsa_n_heads]
    pub pos_ptr: DPtr,         // const i32* [1] (optional CUDA-Graph device pos; if 0 uses base_pos)
    pub base_pos: i32,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub dsa_n_heads: i32,
    pub dsa_head_dim: i32,
    pub fp8_kv_cache: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<NcDsaKvWriteArgs>() == 112);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcDsaIndexerScoreArgs {
    pub iq_fp8: DPtr,     // const u8* [num_tokens, 4 * 128]
    pub iw_scaled: DPtr,  // const f32* [num_tokens, 4]
    pub idx_cache: DPtr,  // const u8* [max_ctx, 132]
    pub scores_out: DPtr, // f32* [num_tokens, max_seq_kv]
    pub pos_ptr: DPtr,    // const i32* [1] (0 => base_pos)
    pub base_pos: i32,
    pub num_tokens: i32,
    pub max_seq_kv: i32,
    pub dsa_n_heads: i32,
    pub dsa_head_dim: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcDsaIndexerScoreArgs>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcDsaTopkArgs {
    pub scores: DPtr,   // const f32* [num_tokens, score_stride]
    pub topk_out: DPtr, // i32* [num_tokens, topk] (-1 padded)
    pub pos_ptr: DPtr,  // const i32* [1] (0 => base_pos)
    pub base_pos: i32,
    pub num_tokens: i32,
    pub score_stride: i32,
    pub topk: i32,
}
const _: () = assert!(std::mem::size_of::<NcDsaTopkArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcDsaTopkParArgs {
    pub scores: DPtr,    // const f32* [num_tokens, score_stride]
    pub hist16: DPtr,    // u32* [num_tokens, 65536]
    pub b16_state: DPtr, // i32* [num_tokens, 4] ([chosen_b16, write_cnt, tie_cnt, _])
    pub tie_ords: DPtr,  // u32* [num_tokens, max_ties]
    pub tie_idxs: DPtr,  // i32* [num_tokens, max_ties]
    pub topk_out: DPtr,  // i32* [num_tokens, topk]
    pub pos_ptr: DPtr,   // const i32* [1] (0 => base_pos)
    pub base_pos: i32,
    pub num_tokens: i32,
    pub score_stride: i32,
    pub topk: i32,
    pub max_ties: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcDsaTopkParArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcDsaMqaArgs {
    pub qkv: DPtr,          // const bf16* [num_tokens, qkv_stride]
    pub kv_cache: DPtr,     // const u8* [max_ctx, 528] or const bf16* [max_ctx, 512]
    pub topk_indices: DPtr, // const i32* [num_tokens, topk]
    pub attn_out: DPtr,     // bf16* [num_tokens, n_heads * head_dim]
    pub split_acc: DPtr,    // f32* [num_tokens, n_heads, num_splits, head_dim]
    pub split_lse: DPtr,    // f32* [num_tokens, n_heads, num_splits, 2] ([m_max, l_sum])
    pub pos_ptr: DPtr,      // const i32* [1]
    pub base_pos: i32,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub qkv_stride: i32,
    pub topk: i32,
    pub fp8_kv_cache: i32,
    pub num_splits: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcDsaMqaArgs>() == 96);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeRouterArgs {
    pub gate_and_down: DPtr, // const bf16* [num_tokens, num_experts + latent_dim]
    pub router_biases: DPtr, // const f32* [num_experts]
    pub z_out: DPtr,         // f32* [num_tokens, latent_dim]
    pub top_ids: DPtr,       // i32* [num_tokens, top_k]
    pub top_weights: DPtr,   // f32* [num_tokens, top_k]
    pub num_tokens: i32,
    pub num_experts: i32,
    pub latent_dim: i32,
    pub top_k: i32,
    pub routed_scale: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcMoeRouterArgs>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeGroupBuildArgs {
    pub top_ids: DPtr,        // const i32* [total_pairs]
    pub expert_offsets: DPtr, // i32* [num_experts + 1]
    pub sorted_pairs: DPtr,   // i32* [total_pairs] (pair = t * top_k + slot)
    pub tile_map: DPtr,       // int2* [max_tiles] ({eid, start_offset_in_sorted})
    pub num_tiles_out: DPtr,  // i32* [1]
    pub total_pairs: i32,
    pub num_experts: i32,
}
const _: () = assert!(std::mem::size_of::<NcMoeGroupBuildArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeActQuantArgs {
    pub inp_f32: DPtr,   // const f32* [rows, cols]
    pub out_e4m3: DPtr,  // u8* [rows, cols]
    pub out_ue8m0: DPtr, // u8* [rows, cols / 32]
    pub rows: i32,
    pub cols: i32,
}
const _: () = assert!(std::mem::size_of::<NcMoeActQuantArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeMxfp4Args {
    pub inp_f32: DPtr,        // const f32* ([M, in_dim] if is_w1==1 else [M * top_k, in_dim])
    pub weights_u8: DPtr,     // const u8* [E, out_dim, in_dim / 2]
    pub scales_u8: DPtr,      // const u8* [E, out_dim, in_dim / 32]
    pub top_ids: DPtr,        // const i32* [M * top_k]
    pub sorted_pairs: DPtr,   // const i32* [M * top_k] (grouped TC path)
    pub expert_offsets: DPtr, // const i32* [E + 1] (grouped TC path)
    pub tile_map: DPtr,       // const int2* [max_tiles] (grouped TC path)
    pub num_tiles_ptr: DPtr,  // const i32* [1] (grouped TC path)
    pub out_f32: DPtr,        // f32* [M * top_k, out_dim]
    pub act_e4m3: DPtr,       // optional const u8* ([M, in_dim] or [M * top_k, in_dim]) (pre-quantized)
    pub act_ue8m0: DPtr,      // optional const u8* ([M, in_dim/32] or [M * top_k, in_dim/32])
    pub num_tokens: i32,
    pub top_k: i32,
    pub out_dim: i32,
    pub in_dim: i32,
    pub is_w1: i32,
    pub clamp_scale: f32,
}
const _: () = assert!(std::mem::size_of::<NcMoeMxfp4Args>() == 112);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcBf16QscaleMxfp8Args {
    pub bf16_in: DPtr,   // const bf16* [rows, cols]
    pub qscale_in: DPtr, // const f32* [rows, cols / 32]
    pub e4m3_out: DPtr,  // u8* [rows, cols]
    pub ue8m0_out: DPtr, // u8* [rows, cols / 32]
    pub rows: i32,
    pub cols: i32,
}
const _: () = assert!(std::mem::size_of::<NcBf16QscaleMxfp8Args>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeReduceNormArgs {
    pub partials_f32: DPtr, // const f32* [num_tokens, top_k, latent_dim]
    pub top_weights: DPtr,  // const f32* [num_tokens, top_k]
    pub norm_w: DPtr,       // const bf16* [latent_dim]
    pub out_bf16: DPtr,     // bf16* [num_tokens, latent_dim]
    pub num_tokens: i32,
    pub top_k: i32,
    pub latent_dim: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<NcMoeReduceNormArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcDsaTopkGatherArgs {
    pub state: DPtr,
    pub local_topk: DPtr,    // const i32* [rows, k_local]
    pub local_scores: DPtr,  // const u16* [rows, score_stride]
    pub remote_inbox_base: DPtr, // uint2* (TP4 shared inbox / TP2 peer inbox)
    pub local_inbox_base: DPtr,  // uint2* (TP2 own inbox)
    pub remote_flags: DPtr,
    pub local_flags: DPtr,
    pub rank: i32,
    pub n_ranks: i32,
    pub rows: i32,
    pub k_local: i32,
    pub score_stride: i32,
    pub key_offset: i32,
    pub valid_len: i32,
    pub slot_stride_elems: i32,
    pub sync_idx: i32,
    pub syncs_per_step: i32,
    /// Local shard key count (`[key_offset, key_offset + shard_len)`); clamps `valid_len + row`.
    pub shard_len: i32,
    /// Device position (`const i32* [1]`, 0 => use `base_pos`) so graph-captured decode steps
    /// recompute the causal `valid_len` per replay instead of reusing the capture-time value.
    pub pos_ptr: DPtr,
    pub base_pos: i32,
    pub _pad_vl: i32,
}
const _: () = assert!(std::mem::size_of::<NcDsaTopkGatherArgs>() == 120);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcDsaTopkMergeArgs {
    pub state: DPtr,
    pub remote_inbox_base: DPtr,
    pub local_inbox_base: DPtr,
    pub remote_flags: DPtr,
    pub local_flags: DPtr,
    pub topk_out: DPtr, // i32* [rows, topk]
    pub rank: i32,
    pub n_ranks: i32,
    pub rows: i32,
    pub k_local: i32,
    pub topk: i32,
    pub slot_stride_elems: i32,
    pub sync_idx: i32,
    pub syncs_per_step: i32,
}
const _: () = assert!(std::mem::size_of::<NcDsaTopkMergeArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeFusedArgs {
    pub shared: DPtr,  // const bf16* [m, dim] (dst when unpacking)
    pub latent: DPtr,  // const bf16* [m, latent_dim] (dst when unpacking)
    pub fused: DPtr,   // bf16* [m, dim + latent]
    pub m: i32,
    pub dim: i32,
    pub latent_dim: i32,
    pub pack: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcMoeFusedArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMtpFuseNormCatArgs {
    pub tok_ids: DPtr,   // const i32* [num_tokens] (if 0, uses tok_slot)
    pub embed_w: DPtr,   // const bf16* [vocab_size, dim]
    pub hidden_in: DPtr, // const bf16* [num_tokens, dim]
    pub norm_e_w: DPtr,  // const bf16* [dim]
    pub norm_h_w: DPtr,  // const bf16* [dim]
    pub cat_out: DPtr,   // bf16* [num_tokens, 2 * dim]
    pub num_tokens: i32,
    pub dim: i32,
    pub tok_slot: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<NcMtpFuseNormCatArgs>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcPlainAddRmsNormArgs {
    pub residual: DPtr,     // bf16* [num_tokens, dim] (in-place updated: residual += add1 + add2)
    pub add1: DPtr,         // const bf16* [num_tokens, dim]
    pub add2: DPtr,         // const bf16* [num_tokens, dim] (optional 0)
    pub norm_w: DPtr,       // const bf16* [dim]
    pub normed_out: DPtr,   // bf16* [num_tokens, dim]
    pub num_tokens: i32,
    pub dim: i32,
    pub eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcPlainAddRmsNormArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeDedupBuildArgs {
    pub top_ids: DPtr,      // const i32* [total_pairs]
    pub unique_eids: DPtr,  // i32* [total_pairs]
    pub unique_cnts: DPtr,  // i32* [total_pairs]
    pub unique_pairs: DPtr, // i32* [total_pairs * 4]
    pub num_unique: DPtr,   // i32* [1]
    pub total_pairs: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcMoeDedupBuildArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeMxfp4DedupArgs {
    pub inp_f32: DPtr,       // const f32* ([M, in_dim] if is_w1==1 else [M * top_k, in_dim])
    pub weights_u8: DPtr,    // const u8* [E, out_dim, in_dim / 2]
    pub scales_u8: DPtr,     // const u8* [E, out_dim, in_dim / 32]
    pub unique_eids: DPtr,   // const i32* [M * top_k]
    pub unique_cnts: DPtr,   // const i32* [M * top_k]
    pub unique_pairs: DPtr,  // const i32* [M * top_k * 4]
    pub num_unique_ptr: DPtr,// const i32* [1]
    pub out_f32: DPtr,       // f32* [M * top_k, out_dim]
    pub top_k: i32,
    pub out_dim: i32,
    pub in_dim: i32,
    pub is_w1: i32,
    pub clamp_scale: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NcMoeMxfp4DedupArgs>() == 88);

impl_kargs!(
    NcEmbedWideArgs,
    NcWideResArgs,
    NcPackRowsArgs,
    NcClampRelu2Args,
    NcLayerNormArgs,
    NcGdpConvArgs,
    NcGdpPrepArgs,
    NcGdpRecurArgs,
    NcDsaKvWriteArgs,
    NcDsaIndexerScoreArgs,
    NcDsaTopkArgs,
    NcDsaTopkParArgs,
    NcDsaMqaArgs,
    NcMoeRouterArgs,
    NcMoeGroupBuildArgs,
    NcMoeActQuantArgs,
    NcMoeMxfp4Args,
    NcBf16QscaleMxfp8Args,
    NcMoeReduceNormArgs,
    NcMoeFusedArgs,
    NcDsaTopkGatherArgs,
    NcDsaTopkMergeArgs,
    NcMtpFuseNormCatArgs,
    NcPlainAddRmsNormArgs,
    NcMoeDedupBuildArgs,
    NcMoeMxfp4DedupArgs,
    GlimmerElemArgs,
    GlimmerAttnArgs,
    GlimmerPagedAttnArgs,
    GlimmerHeadArgs,
    GlimmerDf2Args
);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerElemArgs {
    pub tokens: DPtr,       // const i32* [M]
    pub embed_w: DPtr,      // const bf16_t* [vocab, dim]
    pub h: DPtr,            // f32* [M, dim]
    pub sub_in: DPtr,       // const f32* ([M, dim] or gate_in [M, 2*dim]/[M, dim] for swiglu)
    pub post_norm_w: DPtr,  // const f32* ([dim] or up_in for split swiglu)
    pub pre_norm_w: DPtr,   // const f32* [dim]
    pub taps_bf16: DPtr,    // bf16_t* [M, n_taps, dim]
    pub out_bf16: DPtr,     // bf16_t* [M, dim]
    pub out_q8: DPtr,       // i8* [M, dim]
    pub out_ds: DPtr,       // float2* [M, dim / 16]
    pub m: i32,
    pub dim: i32,
    pub tap_or_flags: i32,  // tap_slot (-1 = none, 0..n_taps-1) or bit0 = fused_gu for swiglu
    pub n_taps: i32,
    pub post_eps: f32,
    pub pre_eps: f32,
}
const _: () = assert!(std::mem::size_of::<GlimmerElemArgs>() == 104);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerAttnArgs {
    pub q_out: DPtr,           // f32* [M, n_head * 128]
    pub qkvg_or_q: DPtr,       // const f32* (fused [M, qkvg_dim] or split q [M, n_head * 128])
    pub k_in: DPtr,            // const f32* [M, n_kv * 128] (split only)
    pub v_in: DPtr,            // const f32* [M, n_kv * 128] (split only)
    pub gate_in: DPtr,         // const f32* (gate base ptr; stride = gate_row_stride)
    pub qk_norms: DPtr,        // const f32* [256] ([q_norm[128], k_norm[128]])
    pub kv_cache: DPtr,        // u32*
    pub part_o: DPtr,          // f32* [M * split_k * n_head * 128]
    pub part_ml: DPtr,         // float2* [M * split_k * n_head]
    pub out_bf16: DPtr,        // bf16_t* [M, n_head * 128]
    pub out_q8: DPtr,          // i8* [M, n_head * 128]
    pub out_ds: DPtr,          // float2* [M, n_head * 8]
    pub frame: DPtr,           // const u32* (frame[0] = pos0)
    pub m: i32,
    pub layer_slot: i32,
    pub kv_len: i32,
    pub n_head: i32,
    pub n_kv: i32,
    pub n_swa: i32,            // 0 = global NoPE, >0 = sliding window (2048)
    pub split_k_and_flags: i32,// [15:0]=split_k, bit 16=kv_q8, bit 17=use_rope, bit 18=fused_qkvg, bit 19=wide_q256, bit 20=bf16_io, bit 21=paged_batched
    pub gate_row_stride: i32,  // elements between token rows in gate_in (f32, or bf16 when bit 20 is set)
    pub eps: f32,
    pub rope_base: f32,
    pub kq_scale: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<GlimmerAttnArgs>() == 152);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerPagedAttnArgs {
    pub q_out: DPtr,             // f32* or bf16_t* [M, n_head * 128]
    pub qkvg_or_q: DPtr,         // const f32* or bf16_t* (fused [M, qkvg_dim] or split q [M, n_head * 128])
    pub k_in: DPtr,              // const f32* or bf16_t* [M, n_kv * 128] (split only)
    pub v_in: DPtr,              // const f32* or bf16_t* [M, n_kv * 128] (split only)
    pub qk_norms: DPtr,          // const f32* [256] ([q_norm[128], k_norm[128]])
    pub kv_pool: DPtr,           // u32* (`d_swa_slots` when n_swa > 0, `d_glob_pages` when n_swa == 0)
    pub row_slots: DPtr,         // const i32* [M]
    pub row_positions: DPtr,     // const i32* [M]
    pub page_table: DPtr,        // const i32* [n_slots * max_pages_per_slot]
    pub part_o: DPtr,            // f32* [M * split_k * n_head * 128]
    pub part_ml: DPtr,           // float2* [M * split_k * n_head]
    pub row_tree_masks: DPtr,    // const u32* [M] (0 = linear/prefill; else bitmask of tree ancestors in 0..W)
    pub m: i32,
    pub layer_slot: i32,
    pub n_pool_layers: i32,
    pub kv_len: i32,             // swa_ring_len when n_swa > 0, 256 when n_swa == 0
    pub max_pages_per_slot: i32,
    pub n_head: i32,
    pub n_kv: i32,
    pub n_swa: i32,              // 0 = paged global NoPE, >0 = per-slot sliding window ring
    pub split_k_and_flags: i32,
    pub eps: f32,
    pub rope_base: f32,
    pub kq_scale: f32,
}
const _: () = assert!(std::mem::size_of::<GlimmerPagedAttnArgs>() == 144);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GlimmerPagedTreeCompactRec {
    pub slot_id: i32,
    pub p0: i32,
    pub count: i32,
    pub _pad: i32,
    pub packed_lo: u64,
    pub packed_hi: u64,
}
const _: () = assert!(std::mem::size_of::<GlimmerPagedTreeCompactRec>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerHeadArgs {
    pub logits: DPtr,       // f32* [M, vocab]
    pub part_vals: DPtr,    // f32* [M, num_parts]
    pub part_idxs: DPtr,    // u32* [M, num_parts]
    pub out_ids: DPtr,      // u32* [M]
    pub m: i32,
    pub vocab: i32,
    pub num_parts: i32,
    pub apply_in_place: i32,
    pub logit_scale: f32,
    pub softcap: f32,
}
const _: () = assert!(std::mem::size_of::<GlimmerHeadArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlimmerDf2Args {
    pub p0: DPtr,
    pub p1: DPtr,
    pub p2: DPtr,
    pub p3: DPtr,
    pub p4: DPtr,
    pub p5: DPtr,
    pub p6: DPtr,
    pub p7: DPtr,
    pub p8: DPtr,
    pub p9: DPtr,
    pub i0: i32,
    pub i1: i32,
    pub i2: i32,
    pub i3: i32,
    pub i4: i32,
    pub i5: i32,
    pub f0: f32,
    pub f1: f32,
}
const _: () = assert!(std::mem::size_of::<GlimmerDf2Args>() == 112);

// ---------------------------------------------------------------------------
// Dory 2 CUDA engine (`dory2_ops.cu`): kernel argument structs.
// ---------------------------------------------------------------------------

/// `d2_embed` and the `d2_elem` operation switch. Pointers are f32 rows
/// `[rows, dim]` unless the operation says otherwise; `out_bf16`, `out_q8` and
/// `out_ds` carry the `QscLinear` activation copies (0 = not written).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dory2ElemArgs {
    pub x: DPtr,        // primary input (f32 rows, or token ids for `d2_embed`)
    pub y: DPtr,        // second input: h_in (NORM mixing), s (RESID/SEAM), z (GATE_NORM), bf16 table (embed)
    pub z: DPtr,        // third input: cur (SEAM_UPDATE)
    pub w: DPtr,        // f32 vector [dim]: norm weight / state_update bias / exit gate / gate / ssm_norm
    pub w2: DPtr,       // f32 vector [dim]: gamma (NORM cond) / softplus(state_alpha) / gate
    pub w3: DPtr,       // f32 vector [dim]: beta (NORM cond)
    pub w4: DPtr,       // f32 vector [dim]: input_mix (NORM mixing)
    pub out: DPtr,      // f32 output [rows, dim] (0 = none)
    pub out_bf16: DPtr, // bf16 output [rows, dim] (0 = none)
    pub out_q8: DPtr,   // int8 output [rows, dim] (0 = none)
    pub out_ds: DPtr,   // float2 output [rows, dim/16] (0 = none)
    pub rows: i32,
    pub dim: i32,
    pub op: i32,        // `DORY2_OP_*`
    pub flags: i32,     // NORM: bit 0 = cond (`y`/`w2`/`w3`), bit 1 = mixing (`y`/`w4`); RESID: bit 0 = gate `y` by `1 + w`
    pub group: i32,     // GATE_NORM: group width (`vd / key_heads`)
    pub eps: f32,
    pub prior: f32,     // SEAM_EXIT: 1 at loop 0, else 0
    pub y_stride: i32,  // GATE_NORM: row stride of `y` in f32 elements (0 = `dim`)
}
const _: () = assert!(std::mem::size_of::<Dory2ElemArgs>() == 120);

/// DeltaProduct ops (`d2_gdp_conv`, `d2_gdp_prep`, `d2_gdp_recur`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dory2GdpArgs {
    /// `[v | k | q | z | a | b]` row-0 pointers of the fused DeltaProduct
    /// projection (each part's column offset folded in).
    pub proj: [DPtr; 6],
    pub conv_w: DPtr,   // f32 [conv_dim, conv_kernel]
    pub tail: DPtr,     // f32 [(conv_kernel - 1) * conv_dim], oldest first, updated in place
    pub conv: DPtr,     // f32 [rows, conv_dim]
    pub ssm_a: DPtr,
    pub dt_bias: DPtr,
    pub decay: DPtr,    // f32 [rows, val_heads]
    pub beta: DPtr,     // f32 [rows, householder * val_heads]
    pub state: DPtr,    // f32 [val_heads * val_dim * key_dim], value-major
    pub o: DPtr,        // f32 [rows, val_heads * val_dim]
    pub pstride: [i32; 6], // f32 row strides of the six projection parts
    pub rows: i32,
    pub conv_dim: i32,
    pub conv_kernel: i32,
    pub householder: i32,
    pub key_heads: i32,
    pub key_dim: i32,
    pub val_heads: i32,
    pub val_dim: i32,
    /// Per-part output scales (`1.0` unless the part was merged into a shared
    /// unscaled NVFP4 matrix so its `weight_scale_2` is deferred to the consumer).
    pub pscale: [f32; 6],
}
const _: () = assert!(std::mem::size_of::<Dory2GdpArgs>() == 200);

/// Attention ops (`d2_kv_write`, `d2_attn_decode`, `d2_attn_reduce`, `d2_attn_prefill`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dory2AttnArgs {
    pub q: DPtr,        // f32 [rows, ...], row stride `q_stride`
    pub k: DPtr,        // f32, row stride `k_stride` (part offset folded in)
    pub v: DPtr,        // f32, row stride `v_stride` (part offset folded in)
    pub kv_cache: DPtr, // f16 pool `[slot][pos][2][n_kv][head_dim]`
    pub out: DPtr,      // f32 output [rows, n_head * head_dim]
    pub part_o: DPtr,   // decode partial outputs [split_k * n_head, head_dim]
    pub part_ml: DPtr,  // decode partial (max, sum) [split_k * n_head, 2]
    pub pos: DPtr,      // `const int32_t*`: absolute position of row 0, read on the device so the captured M=1 graph replays at any position
    pub rows: i32,
    pub q_stride: i32,
    pub k_stride: i32,
    pub v_stride: i32,
    pub slot: i32,
    pub kv_len: i32,    // ctx: tokens per KV cache
    pub n_head: i32,
    pub n_kv: i32,
    pub head_dim: i32,
    pub split_k: i32,
    pub scale: f32,
    pub k_scale: f32,
    pub v_scale: f32,
}
const _: () = assert!(std::mem::size_of::<Dory2AttnArgs>() == 120);

impl_kargs!(Dory2ElemArgs, Dory2GdpArgs, Dory2AttnArgs, Dory2SparseArgs, Dory2GemvArgs);

/// `ReLU²`-sparse `ffn_down` for `M = 1` decode (`d2_sparse_compact` / `d2_ffn_down_sparse`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dory2SparseArgs {
    pub x: DPtr,       // f32 [n_ff] (compact input)
    pub out: DPtr,     // f32 [dim] (gemv output)
    pub out_idx: DPtr, // u32 [n_ff] active input indices
    pub out_val: DPtr, // f32 [n_ff] active values
    pub cnt: DPtr,     // u32 [1] active count
    pub w: DPtr,       // bf16 or i8 [n_ff, dim] transposed `ffn_down`
    pub w_scales: DPtr,// f16 [n_ff, dim/32] block scales (Q8_0 sparse path; 0 for BF16)
    pub part: DPtr,    // f32 [sk, dim] split-K partials (when `sk > 1`)
    pub dim: i32,      // output width `d`
    pub n_ff: i32,     // compact input length / transposed row count
    pub sk: i32,       // split-K over the active list (1 = direct write)
    pub pad: i32,
}
const _: () = assert!(std::mem::size_of::<Dory2SparseArgs>() == 80);

/// `y = W x` with `W` a raw BF16 matrix (`[n, k]`) and an F32 activation row
/// (`d2_bf16_gemv_f32x`, the `M = 1` exact-precision path for BF16 weights).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dory2GemvArgs {
    pub w: DPtr,   // bf16 [n, k], row-major
    pub x: DPtr,   // f32 [k]
    pub out: DPtr, // f32 [n]
    pub n: i32,
    pub k: i32,
}
const _: () = assert!(std::mem::size_of::<Dory2GemvArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Dory2AdapterArgs {
    pub ad_raw: u64,       // f32 [rank]
    pub gate: u64,         // f32 [rank]
    pub y_in: u64,         // f32 [dim]
    pub codes: u64,        // i8 [dim, rank] (Q8_0)
    pub params: u64,       // f16 [dim, rank/32]
    pub tensor_sc: u64,    // optional f32 [1]
    pub out_f32: u64,      // optional f32 [dim]
    pub out_bf16: u64,     // optional bf16 [dim]
    pub out_q8: u64,       // optional i8 [dim]
    pub out_ds: u64,       // optional float2 [dim/16]
    pub dim: i32,
    pub rank: i32,
}
const _: () = assert!(std::mem::size_of::<Dory2AdapterArgs>() == 88);
unsafe impl KernelArgs for Dory2AdapterArgs {}


// ─────────────────────────────── Neutrino-2 (`neu_*`, crates/cuda/cu/neutrino_ops.cu) ────────────────
// Every pointer is 64-bit first, then 32-bit scalars, so `static_assert`s mirror Rust exactly.

/// `neu_expand`: packed cyclic bitstream → u16 LUT codes (test reference).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuExpandArgs {
    pub src: DPtr,  // const u8*  packed payload
    pub meta: DPtr, // const u32* meta rows (4 u32 per expert)
    pub dst: DPtr,  // u16*       expanded codes
    pub tiles: i32,
    pub kind: i32,
    pub head: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuExpandArgs>() == 40);

/// `neu_depth`: Depth block mixer (one or more queries per row).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDepthArgs {
    pub cur: DPtr,    // const f32* stride STRIDE
    pub blocks: DPtr, // const f32* stride STRIDE (5 blocks max)
    pub q: DPtr,      // const f32* query table (groups * D per `q_group`)
    pub out: DPtr,    // f32* stride STRIDE
    pub n_blocks: i32, // p.x: blocks mixed besides cur (0..=4)
    pub q_group: i32,  // p.y: query row offset (in D vectors)
    pub store: i32,    // p.z: 0 = mix, k>0 = write normalized cur to out[k-1 .. k-1+D]
    pub rows: i32,
    pub groups: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDepthArgs>() == 56);

/// `neu_rotate`: 9×9 / 3×3 rotation + Hadamard (up: normalized residual; down: gated expert).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuRotateArgs {
    pub x: DPtr,      // const f32* (up: stride STRIDE, down: stride 8*D)
    pub norm: DPtr,   // const f32* (up: D or 3*D when `multi`)
    pub signs: DPtr,  // const f32* (up: D; down: 1152)
    pub q: DPtr,      // const f32* 81 (Q[k*9+h])
    pub rot: DPtr,    // half* (up: token stride 9216 halfs; down: [8 routes][1152])
    pub normed: DPtr, // f32* (up: token stride STRIDE)
    pub rw: DPtr,     // down only (optional, 0 = none): const f32* router weights; skip slots with rw == 0
    pub size: i32,      // 256 (up) / 128 (down)
    pub multi: i32,     // up only: 0 = 1 row, 1 = 3 rows (q/k/v)
    pub down: i32,      // 1 = gated down rotation over 8 routes
    pub rows: i32,
    pub norm_rows: i32, // up only: 1 = per-row norm offset (3-row `nw`)
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuRotateArgs>() == 80);

/// `neu_rotate_out`: att (3×1024) → 3×1024 half rotation mix.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuRotOutArgs {
    pub x: DPtr,   // const f32* att (stride STRIDE, 3072 valid)
    pub sg: DPtr,  // const f32* 3072
    pub q: DPtr,   // const f32* 9
    pub y: DPtr,   // half* rot (stride 9216 halfs) or f32* when `out_f32`
    pub rows: i32,
    pub out_f32: i32, // 1 = write f32 partial (TP=2), 0 = write half
}
const _: () = assert!(std::mem::size_of::<NeuRotOutArgs>() == 40);

/// `neu_nf4`: NF4 linear (`n` rows × `k` cols, packed uint4 layout) over `rows` half inputs.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuNf4Args {
    pub pay: DPtr, // const uint4* payload
    pub sc: DPtr,  // const half*  scales [row_group][col_group][32]
    pub x: DPtr,   // const half*  inputs (half4 stride x_row_stride_h4)
    pub y: DPtr,   // f32*         outputs
    pub k_groups: i32,        // k / 128
    pub x_off_h4: i32,        // input offset in half4
    pub x_row_stride_h4: i32, // half4 per token row
    pub out_row_stride: i32,  // f32 elements per token row
    pub out_off: i32,         // f32 offset of this output inside its row
    pub n_rows: i32,          // output features (multiple of 32)
    pub rows: i32,            // token rows
}
const _: () = assert!(std::mem::size_of::<NeuNf4Args>() == 64);

/// `neu_nf3`: NF3 linear (head tier 2).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuNf3Args {
    pub pay: DPtr,
    pub sc: DPtr,
    pub x: DPtr,
    pub y: DPtr,
    pub k_groups: i32,
    pub x_off_h4: i32,
    pub x_row_stride_h4: i32,
    pub out_row_stride: i32,
    pub out_off: i32,
    pub n_rows: i32,
    pub rows: i32,
}
const _: () = assert!(std::mem::size_of::<NeuNf3Args>() == 64);

/// `neu_nf5`: NF5 (5-bit) linear for `k`/`v` of looping layers 6..17 (kept packed).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuNf5Args {
    pub pay: DPtr, // const uint4* payload (80 uint4 per (row_group, col_block64))
    pub sc: DPtr,  // const half*  scales [(rg * col_blocks64 + cg) * 32 + lane]
    pub x: DPtr,   // const half*  rot input
    pub y: DPtr,   // f32*         output (stride STRIDE)
    pub x_off_h4: i32,
    pub x_row_stride_h4: i32,
    pub out_row_stride: i32,
    pub out_off: i32,
    pub n_rows: i32,
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuNf5Args>() == 64);

/// `neu_dense_h`: half weight matrix × f32 input rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDenseArgs {
    pub w: DPtr, // const half* [n_rows, k]
    pub x: DPtr, // const f32*
    pub y: DPtr, // f32*
    pub k: i32,
    pub x_off: i32,
    pub x_row_stride: i32,
    pub y_row_stride: i32,
    pub y_off: i32,
    pub n_rows: i32,
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDenseArgs>() == 64);

/// `neu_correction`: low-rank row correction `y[row, i] += dot(w[i, 0..r], x[row, 0..r])`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuCorrectionArgs {
    pub w: DPtr, // const half* [n_rows, rank]
    pub x: DPtr, // const f32* low (stride x_row_stride)
    pub y: DPtr, // f32*
    pub rank: i32,
    pub x_row_stride: i32,
    pub y_row_stride: i32,
    pub y_off: i32,
    pub n_rows: i32,
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
    pub _pad3: i32,
}
const _: () = assert!(std::mem::size_of::<NeuCorrectionArgs>() == 64);

/// `neu_normalize_pair`: RMS-normalize two D-vectors into `pair` channels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuNormPairArgs {
    pub a: DPtr, // const f32* (stride STRIDE)
    pub b: DPtr, // const f32* (stride STRIDE)
    pub z: DPtr, // f32* pair (stride STRIDE: channel 0/1 × D)
    pub a_off: i32,
    pub b_off: i32,
    pub reuse: i32,
    pub rows: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuNormPairArgs>() == 48);

/// `neu_message_gate`: low-rank message gating into one output channel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuMsgGateArgs {
    pub gain: DPtr,   // const half* [D, 64]
    pub forget: DPtr, // const half* [D, 64]
    pub low: DPtr,    // const f32*  (stride STRIDE, 64 valid)
    pub mixed: DPtr,  // const f32*  (stride STRIDE)
    pub msg: DPtr,    // const f32*  (stride STRIDE)
    pub out: DPtr,    // f32*        (stride STRIDE)
    pub x_ch: i32,
    pub y_ch: i32,
    pub z_ch: i32,
    pub rows: i32,
}
const _: () = assert!(std::mem::size_of::<NeuMsgGateArgs>() == 64);

/// `neu_residual`: 3-tap causal conv + snapshot + residual add (channels parallel).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuResidualArgs {
    pub x: DPtr,       // const f32* input (post / dn routes)
    pub rw: DPtr,      // const f32* router weights (stride 8)
    pub w: DPtr,       // const f32* [D, 4] float4 per channel
    pub history: DPtr, // f32* history
    pub res: DPtr,     // const f32* residual add (optional)
    pub out: DPtr,     // f32* output
    pub hist_off: i32, // element offset into history for this visit
    pub mixed: i32,    // 1 = weighted sum of 8 routes, 0 = plain row
    pub has_res: i32,  // 1 = add `res`
    pub rows: i32,
    pub interval: i32, // snapshot interval (0 = none)
}
const _: () = assert!(std::mem::size_of::<NeuResidualArgs>() == 72);

/// `neu_update_kv`: K/V short convolution + norm + FP16 KV write (2048 channels).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuUpdateKvArgs {
    pub k: DPtr,       // const f32* (stride STRIDE)
    pub v: DPtr,       // const f32* (stride STRIDE)
    pub kw: DPtr,      // const f32* K conv weights
    pub vw: DPtr,      // const f32* V conv weights
    pub dynp: DPtr,    // const f32* extra (dyn conv params, global layers)
    pub history: DPtr, // f32*
    pub kv: DPtr,      // half* cache
    pub pos: DPtr,     // const u32*
    pub hist_off: i32,
    pub global: i32,
    pub ring: i32,
    pub rows: i32,
    pub interval: i32,
    pub head_base: i32, // TP=2: rank's channel base in k/v (`rank * 512`); 0 for TP=1
    pub shard: i32,     // 1 = compact 4-KV-head layout (1024 channels, 1024 halfs/token)
}
const _: () = assert!(std::mem::size_of::<NeuUpdateKvArgs>() == 96);

/// `neu_attn_dec_part` / `neu_attn_dec_sum`: GQA decode attention (3 q heads per kv head).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuAttnDecArgs {
    pub q: DPtr,      // const f32* (stride STRIDE)
    pub rel: DPtr,    // const f32* (stride STRIDE)
    pub gate: DPtr,   // const f32* og (stride STRIDE)
    pub extra: DPtr,  // const f32* sink bias (24)
    pub qscale: DPtr, // const f32* 3072
    pub rscale: DPtr, // const f32* 384
    pub rproj: DPtr,  // const f32* 16*1024
    pub cache: DPtr,  // const half* [ring][2048]
    pub pos: DPtr,    // const u32*
    pub y: DPtr,      // f32* att output (stride STRIDE)
    pub part: DPtr,   // f32* split partials
    pub ring: i32,
    pub global: i32,
    pub n_splits: i32,
    pub row: i32,    // query row index (for decode M=1 → 0; general → row)
    pub q_pos: i32,  // query position
    pub single: i32, // 1 = write `y` directly (no reduce kernel)
    pub head_base: i32, // TP=2: rank's first global q head (`rank * 12`)
    pub kv_heads: i32,  // 8 (TP=1) or 4 (TP=2 local KV heads)
}
const _: () = assert!(std::mem::size_of::<NeuAttnDecArgs>() == 120);

/// `neu_attn_prefill`: tiled causal attention for a prefill chunk.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuAttnPreArgs {
    pub q: DPtr,
    pub rel: DPtr,
    pub gate: DPtr,
    pub extra: DPtr,
    pub qscale: DPtr,
    pub rscale: DPtr,
    pub rproj: DPtr,
    pub cache: DPtr,
    pub pos: DPtr,
    pub y: DPtr,
    pub ring: i32,
    pub global: i32,
    pub rows: i32,
    pub head_base: i32, // TP=2: rank's first global q head (`rank * 12`)
    pub kv_heads: i32,  // 8 (TP=1) or 4 (TP=2 local KV heads)
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuAttnPreArgs>() == 104);

/// `neu_expert_gemv`: fused packed expert decode (one CTA per (row_group=32, slot)).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuExpertGemvArgs {
    pub pay: DPtr,  // const u8* payload base (whole kind)
    pub meta: DPtr, // const u32* [128*4]
    pub al: DPtr,   // const half* [128*D]
    pub ids: DPtr,  // const u32* [n_slots]
    pub x: DPtr,    // const half* input base
    pub out: DPtr,  // f32* [n_slots * D]
    pub book: DPtr, // const half* LUT (4096 × 4 halfs)
    pub n_slots: i32,
    pub x_token_stride: i32, // halfs per token
    pub x_route_stride: i32, // halfs per route
    pub x_off: i32,          // halfs
    pub kind: i32,           // 0 = gu (2304 halfs in), 1 = dn (1152 halfs in)
    pub n_experts: i32,      // 128 (TP=1) or 64 (TP=2 local experts); ids >= n_experts write zeros
}
const _: () = assert!(std::mem::size_of::<NeuExpertGemvArgs>() == 80);

/// `neu_expert_dn_combine`: router-weighted sum of `dn` routes + optional residual conv.
/// (For decode, fused `dn` output writes `dn[slot*D]`; the residual is a separate kernel.)
/// `neu_expert_gemm`: grouped prefill expert projection.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuExpertGemmArgs {
    pub pay: DPtr,
    pub meta: DPtr,
    pub al: DPtr,
    pub slots: DPtr,      // const u16* [n_groups * 32]
    pub group_expert: DPtr, // const u32* [n_groups]
    pub group_len: DPtr,  // const u32* [n_groups]
    pub x: DPtr,
    pub out: DPtr,
    pub book: DPtr,
    pub n_groups: i32,
    pub x_token_stride: i32,
    pub x_route_stride: i32,
    pub x_off: i32,
    pub kind: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuExpertGemmArgs>() == 104);

/// `neu_route`: sigmoid + bias + top-8 + normalized weights.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuRouteArgs {
    pub scores: DPtr, // const f32* (stride STRIDE, 128 valid)
    pub bias: DPtr,   // const f32* [24*128]
    pub ids: DPtr,    // u32* [rows*8]
    pub rw: DPtr,     // f32* [rows*8]
    pub layer: i32,
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuRouteArgs>() == 48);

/// `neu_link_routes`: deterministic per-expert route grouping (single CTA).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuLinkArgs {
    pub ids: DPtr,          // const u32* [rows*8]
    pub slots: DPtr,        // u16* [max_groups * 32]
    pub group_expert: DPtr, // u32* [max_groups]
    pub group_len: DPtr,    // u32* [max_groups]
    pub n_groups_out: DPtr, // u32* [1]
    pub rows: i32,
    pub max_groups: i32,
}
const _: () = assert!(std::mem::size_of::<NeuLinkArgs>() == 48);

/// `neu_tail`: fused tier-3 head rows (rate 8 packed payload).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuTailArgs {
    pub pay: DPtr,  // const u8* payload (rate 8)
    pub al: DPtr,   // const half* [101696]
    pub x: DPtr,    // const half* rot input
    pub book: DPtr, // const half* LUT
    pub y: DPtr,    // f32* logits
    pub x_off_h4: i32,
    pub x_row_stride_h4: i32,
    pub out_row_stride: i32,
    pub out_off: i32,
    pub n_rows: i32,
    pub rows: i32,
}
const _: () = assert!(std::mem::size_of::<NeuTailArgs>() == 64);

/// `neu_unpermute`: softcap + per-warp winners + optional full scores.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuUnpermuteArgs {
    pub logits: DPtr,     // const f32* [rows * logits_stride]
    pub perm: DPtr,       // const u32* [VOCAB]
    pub result: DPtr,     // f32* [VOCAB] (row 0 only)
    pub candidates: DPtr, // u32* [rows * WINNERS * 2] (bits, id)
    pub logits_stride: i32,
    pub rows: i32,
    pub write_scores: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuUnpermuteArgs>() == 48);

/// `neu_copy`: row copy (copy `n` floats per row, `src_off`→dst).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuCopyArgs {
    pub src: DPtr,
    pub dst: DPtr,
    pub n: i32,
    pub src_off: i32,
    pub dst_off: i32,
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuCopyArgs>() == 40);

// ── Draft (EAGLE3) ──
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuTapArgs {
    pub x: DPtr,  // const f32* (stride STRIDE)
    pub taps: DPtr, // f32* [rows * STRIDE] 4 taps of D
    pub tap: i32,
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuTapArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuFuseArgs {
    pub taps: DPtr,        // const f32* [rows * STRIDE]
    pub tap_norms: DPtr,   // const f32* [4 * D]
    pub mix: DPtr,         // const f32* [4 * D] (fuse_ch_weight)
    pub y: DPtr,           // f32* fused (stride STRIDE)
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
    pub _pad3: i32,
}
const _: () = assert!(std::mem::size_of::<NeuFuseArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDraftNormArgs {
    pub x: DPtr,   // const f32* (stride STRIDE)
    pub w: DPtr,   // const f32* [D]
    pub y: DPtr,   // half* (stride STRIDE halfs) when ch != 3?
    pub base: DPtr, // f32* [(1024+BATCH) * D] when ch == 3
    pub pos: DPtr, // const u32*
    pub ch: i32,
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDraftNormArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDraftInputArgs {
    pub emb: DPtr,  // const f32* [D]
    pub base: DPtr, // const f32*
    pub bias: DPtr, // const f32* [D] (step_bias)
    pub gt: DPtr,   // const f32* gate_tgt
    pub gr: DPtr,   // const f32* gate_rec
    pub rn: DPtr,   // const f32* rec_norm
    pub h: DPtr,    // f32* hidden (stride STRIDE)
    pub step: DPtr, // const u32* [2] (pos, step)
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
    pub _pad3: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDraftInputArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDraftKvArgs {
    pub k: DPtr,     // const f32* [rows * STRIDE]
    pub v: DPtr,     // const f32* [rows * STRIDE]
    pub nw: DPtr,    // const f32* [128] norm weight
    pub kv: DPtr,    // half* cache
    pub step: DPtr,  // const u32* [2]
    pub q: DPtr,     // const f32* query (stride?)
    pub qw: DPtr,    // const f32* [128]
    pub query: DPtr, // f32* [8 heads * 128]
    pub ctx_win: i32, // p.x: context window (or chain width for chain mode)
    pub chain: i32,   // p.y: 0 = context network, 1 = chain (step) network
    pub rows: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDraftKvArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDraftAttnArgs {
    pub q: DPtr,     // const f32* [24*128] query
    pub ctx: DPtr,   // const half* context kv
    pub chain: DPtr, // const half* chain kv
    pub step: DPtr,  // const u32* [2]
    pub y: DPtr,     // f32* (stride STRIDE) 24 heads ×128
    pub win: i32,    // p.x: context ring window
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDraftAttnArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDraftAddArgs {
    pub v: DPtr,
    pub h: DPtr,
    pub n: i32,
    pub rows: i32,
    pub v_row_stride: i32,
    pub h_row_stride: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDraftAddArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDraftSiluArgs {
    pub x: DPtr, // const f32*
    pub u: DPtr, // const f32*
    pub y: DPtr, // half*
    pub n: i32,
    pub rows: i32,
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDraftSiluArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuDraftPickArgs {
    pub x: DPtr,   // const f32* draft_out (32826)
    pub ids: DPtr, // const u32* sub vocab ids (32826)
    pub y: DPtr,   // u32* picks [129 * 8] pairs (bits, tok)
    pub n: i32,
    pub _pad: i32,
    pub _pad2: i32,
    pub _pad3: i32,
}
const _: () = assert!(std::mem::size_of::<NeuDraftPickArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuRestoreArgs {
    pub h: DPtr,    // f32* history
    pub step: DPtr, // const u32* [2] (used rows)
    pub snapshot_stride: i32, // floats per snapshot (HIST)
    pub rows: i32,  // float4 rows to copy
    pub _pad: i32,
    pub _pad2: i32,
}
const _: () = assert!(std::mem::size_of::<NeuRestoreArgs>() == 32);


/// `neu_attn_proj`: all five attention projections (`q`,`og`,`rel`,`k`,`v`) in one launch.
/// Grid (max_row_groups, 5), block 512. `kind`: 0 = NF4, 1 = NF5.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuAttnProjArgs {
    pub x: DPtr,
    pub pay: [DPtr; 5],
    pub sc: [DPtr; 5],
    pub out: [DPtr; 5],
    pub x_row_stride_h4: i32,
    pub out_row_stride: i32,
    pub rows: i32,
    pub k_groups: i32,
    pub x_off: [i32; 5],
    pub out_off: [i32; 5],
    pub n_rows: [i32; 5],
    pub kind: [i32; 5],
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuAttnProjArgs>() == 232);

/// `neu_gate_route`: `mlp.gate` 128x2304 logits + top-8 router in one launch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuGateRouteArgs {
    pub w: DPtr,
    pub x: DPtr,
    pub bias: DPtr,
    pub ids: DPtr,
    pub rw: DPtr,
    pub scores: DPtr,
    pub counters: DPtr,
    pub layer: i32,
    pub rows: i32,
    pub tp_rank: i32, // TP=2: >=0 filters the router output to this rank's 64 experts (in place)
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuGateRouteArgs>() == 72);

/// `neu_xchg_*`: TP=2 host-mapped vector exchange (push + flag + spin + sum), f32 exact.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuXchgArgs {
    pub state: DPtr,      // per-rank `NeuXchgState` (step_gen + cta_done_seq)
    pub src: DPtr,        // local partial (strided rows of `row_stride` floats)
    pub dst: DPtr,        // sum output (may equal `src`)
    pub peer_inbox: DPtr, // peer's inbox mapped in my context (fast kernel push target)
    pub local_inbox: DPtr,// my inbox mapped in my context (fast/sum read source)
    pub remote_flag: DPtr,// peer's flag array mapped in my context (release store)
    pub local_flag: DPtr, // my flag array mapped in my context (acquire spin)
    pub pack: DPtr,       // contiguous pack scratch (DMA path, rows > 1)
    pub peer_inbox_host: DPtr, // host pointer of peer's inbox (DMA DtoH destination)
    pub elems: i32,       // floats per exchange (rows * d; set at launch)
    pub d: i32,           // floats per row (2304 or 1536)
    pub src_off: i32,     // float offset inside each row of `src`
    pub dst_off: i32,     // float offset inside each row of `dst`
    pub add_local: i32,   // 1 = dst = local + peer; 0 = dst = peer only (asymmetric half exchange)
    pub row_stride: i32,  // floats per row in `src`/`dst`
    pub slot_stride: i32, // floats per ring slot in inboxes
    pub sync_idx: i32,    // fixed exchange index within one pass (0..syncs_per_step-1)
    pub syncs_per_step: i32,
    pub rows: i32,
}
const _: () = assert!(std::mem::size_of::<NeuXchgArgs>() == 112);

/// `neu_add_rows`: strided row-wise `dst = a + b`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NeuAddRowsArgs {
    pub a: DPtr,
    pub b: DPtr,
    pub dst: DPtr,
    pub n: i32,
    pub stride: i32,
    pub rows: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<NeuAddRowsArgs>() == 40);

/// `qsc_gather_slots`: batched VRAM-to-VRAM expert slot gather across up to 6 streams.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscGatherSlotsArgs {
    pub src: [DPtr; 6],
    pub dst: [DPtr; 6],
    pub bytes: [i64; 6],
    pub pairs: DPtr,
    pub n_items: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<QscGatherSlotsArgs>() == 160);

/// Per-projection descriptor for `qsc_split_raw_slots`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscSplitDesc {
    pub src_off: u64,
    pub dst_c_ptr: DPtr,
    pub dst_p_ptr: DPtr,
    pub n_blocks: i32,
    pub c_len: i32,
    pub p_len: i32,
    pub params_first: i32,
}
const _: () = assert!(std::mem::size_of::<QscSplitDesc>() == 40);

/// `qsc_split_raw_slots`: GPU-side raw GGUF block deinterleaver into separate VRAM code/param pools.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscSplitRawArgs {
    pub raw_base: DPtr,
    pub descs: DPtr,
    pub n_descs: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<QscSplitRawArgs>() == 24);

/// `qsc_apply_presence_penalty_f32`: in-place OpenAI presence penalty on a local vocab shard.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QscPresencePenaltyArgs {
    pub logits: DPtr,
    pub seen_ids: DPtr,
    pub n_seen: i32,
    pub vocab_offset: i32,
    pub local_vocab: i32,
    pub penalty: f32,
}
const _: () = assert!(std::mem::size_of::<QscPresencePenaltyArgs>() == 32);

/// `glm5_mhc_prep_f32`: 4-stream mHC unweighted RMSNorm + fn dot + Sinkhorn-20 + collapse + RMSNorm.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MhcPrepArgs {
    pub streams: DPtr,
    pub fn_w: DPtr,
    pub base: DPtr,
    pub scale: DPtr,
    pub ln_w: DPtr,
    pub post_out: DPtr,
    pub comb_out: DPtr,
    pub normed_out: DPtr,
    pub num_tokens: i32,
    pub dim: i32,
    pub sinkhorn_iters: i32,
    pub _pad: i32,
    pub hc_eps: f32,
    pub rms_eps: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5MhcPrepArgs>() == 88);

/// `glm5_mhc_combine_bf16`: `streams'[s] = post[s] * sub_out + sum_r comb[r, s] * streams[r]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MhcCombineArgs {
    pub streams: DPtr,
    pub sub_out: DPtr,
    pub post: DPtr,
    pub comb: DPtr,
    pub num_tokens: i32,
    pub dim: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MhcCombineArgs>() == 40);

/// `glm5_mhc_head_mean_rmsnorm`: unweighted mean of 4 streams + final RMSNorm.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MhcHeadArgs {
    pub streams: DPtr,
    pub norm_w: DPtr,
    pub out: DPtr,
    pub num_tokens: i32,
    pub dim: i32,
    pub eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MhcHeadArgs>() == 40);

/// `glm5_kda_conv_silu`: causal depthwise conv1d (k=4) + SiLU for Q, K, V.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KdaConvArgs {
    pub q_in: DPtr,
    pub k_in: DPtr,
    pub v_in: DPtr,
    pub conv_w: DPtr,
    pub conv_state: DPtr,
    pub q_out: DPtr,
    pub k_out: DPtr,
    pub v_out: DPtr,
    pub num_tokens: i32,
    pub qkv_local: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5KdaConvArgs>() == 72);

/// `glm5_kda_forget_gate`: `g = lower_bound * sigmoid(exp(A_log) * (f_b + dt_bias))` & `beta = sigmoid(b)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KdaForgetArgs {
    pub fb_in: DPtr,
    pub dt_bias: DPtr,
    pub a_log: DPtr,
    pub b_in: DPtr,
    pub g_out: DPtr,
    pub beta_out: DPtr,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub lower_bound: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5KdaForgetArgs>() == 64);

/// `glm5_kda_step_m1` / `glm5_kda_prefill`: FP32 KDA recurrence with per-k_dim exponential decay.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KdaRecurArgs {
    pub q: DPtr,
    pub k: DPtr,
    pub v: DPtr,
    pub g: DPtr,
    pub beta: DPtr,
    pub state: DPtr,
    pub out: DPtr,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5KdaRecurArgs>() == 72);

/// `glm5_kda_out_norm_gate`: per-head FP32 RMSNorm * sigmoid(gate).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KdaOutNormArgs {
    pub x: DPtr,
    pub gate: DPtr,
    pub norm_w: DPtr,
    pub out: DPtr,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5KdaOutNormArgs>() == 48);

/// `glm5_dsa_kpool_compress`: 4-token learned key-pool compression with persistent tail.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KpoolCompressArgs {
    pub k_in: DPtr,
    pub gate_in: DPtr,
    pub ape: DPtr,
    pub tail_k: DPtr,
    pub tail_g: DPtr,
    pub k_pool: DPtr,
    pub pos_ptr: DPtr,
    pub start_pos: i32,
    pub num_tokens: i32,
    pub head_dim: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5KpoolCompressArgs>() == 72);

/// `glm5_dsa_score_topk`: compressed-group lightning indexer scoring + top-k group expansion + tail.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5DsaScoreTopkArgs {
    pub q_idx: DPtr,
    pub weights_in: DPtr,
    pub k_pool: DPtr,
    pub scores_scratch: DPtr,
    pub topk_out: DPtr,
    pub sel_counts: DPtr,
    pub pos_ptr: DPtr,
    pub start_pos: i32,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub topk_tokens: i32,
    pub max_groups: i32,
    pub always_select_tail: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5DsaScoreTopkArgs>() == 88);

/// `glm5_mla_absorb_q` / `glm5_mla_project_v`: per-head batched GEMV/GEMM.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MlaAbsorbArgs {
    pub inp: DPtr,
    pub w: DPtr,
    pub out: DPtr,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub in_dim: i32,
    pub out_dim: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MlaAbsorbArgs>() == 40);

/// `glm5_mla_decode_mqa`: NoPE sparse/dense MQA over compressed `c_kv [ctx, kv_rank]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MlaAttnArgs {
    pub q_abs: DPtr,
    pub c_kv: DPtr,
    pub topk_idx: DPtr,
    pub sel_counts: DPtr,
    pub out_lat: DPtr,
    pub pos_ptr: DPtr,
    pub start_pos: i32,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub kv_rank: i32,
    pub max_sel: i32,
    pub scale: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5MlaAttnArgs>() == 72);

/// `glm5_clamped_swiglu`: `silu(min(gate, limit)) * clamp(up, -limit, limit)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5ClampedSwigluArgs {
    pub gate: DPtr,
    pub up: DPtr,
    pub out: DPtr,
    pub n_elems: i32,
    pub limit: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5ClampedSwigluArgs>() == 32);

/// `glm5_moe_router_topk`: FP32 sigmoid + `e_score_correction_bias`, top-k, normalize, scale.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MoeRouterArgs {
    pub logits: DPtr,
    pub bias: DPtr,
    pub topk_idx: DPtr,
    pub topk_w: DPtr,
    pub num_tokens: i32,
    pub n_experts: i32,
    pub top_k: i32,
    pub norm_topk_prob: i32,
    pub scaling_factor: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MoeRouterArgs>() == 56);

/// `glm5_embed_broadcast`: embed `tokens [T]` and broadcast to 4 mHC streams `[T, 4, D]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5EmbedArgs {
    pub tokens: DPtr,
    pub embed_w: DPtr,
    pub streams_out: DPtr,
    pub num_tokens: i32,
    pub dim: i32,
    pub vocab_size: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5EmbedArgs>() == 40);

/// `glm5_rmsnorm_bf16` / `glm5_layernorm_bf16`: per-row norm on `[rows, dim]` bf16.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5NormArgs {
    pub inp: DPtr,
    pub weight: DPtr,
    pub bias: DPtr, // null for RMSNorm
    pub out: DPtr,
    pub rows: i32,
    pub dim: i32,
    pub eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5NormArgs>() == 48);

/// `glm5_kv_write_bf16`: write `[num_tokens, kv_rank]` bf16 into `c_kv_cache[pos0..]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KvWriteArgs {
    pub src: DPtr,
    pub cache: DPtr,
    pub pos_ptr: DPtr,
    pub start_pos: i32,
    pub num_tokens: i32,
    pub kv_rank: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5KvWriteArgs>() == 40);

/// `glm5_router_logits_f32`: `logits[t, e] = dot(x[t], router_w[e])` in FP32.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5RouterLogitsArgs {
    pub x: DPtr,
    pub router_w: DPtr,
    pub logits_out: DPtr,
    pub num_tokens: i32,
    pub n_experts: i32,
    pub dim: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5RouterLogitsArgs>() == 40);

/// `glm5_moe_gate_up_swiglu`: routed expert gate+up projection + clamped SwiGLU (NVFP4 or BF16).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MoeGateUpArgs {
    pub x: DPtr,
    pub topk_idx: DPtr,
    pub gate_codes: DPtr,
    pub gate_params: DPtr,
    pub gate_scales: DPtr,
    pub up_codes: DPtr,
    pub up_params: DPtr,
    pub up_scales: DPtr,
    pub mid_out: DPtr,
    pub num_tokens: i32,
    pub top_k: i32,
    pub dim: i32,
    pub inter_local: i32,
    pub is_nvfp4: i32,
    pub limit: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5MoeGateUpArgs>() == 96);

/// `glm5_moe_down_add`: routed expert down projection weighted sum + shared expert add.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MoeDownArgs {
    pub mid: DPtr,
    pub topk_idx: DPtr,
    pub topk_w: DPtr,
    pub down_codes: DPtr,
    pub down_params: DPtr,
    pub down_scales: DPtr,
    pub shared_out: DPtr,
    pub out: DPtr,
    pub num_tokens: i32,
    pub top_k: i32,
    pub dim: i32,
    pub inter_local: i32,
    pub is_nvfp4: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MoeDownArgs>() == 88);

/// `glm5_argmax_f32`: local vocab argmax returning `(max_val, global_tok_id)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5ArgmaxArgs {
    pub logits: DPtr,
    pub out_val: DPtr,
    pub out_idx: DPtr,
    pub vocab_local: i32,
    pub vocab_start: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5ArgmaxArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MhcNormArgs {
    pub streams: DPtr,
    pub flat_out: DPtr,
    pub num_tokens: i32,
    pub flat_dim: i32,
    pub rms_eps: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MhcNormArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MhcFinishArgs {
    pub streams: DPtr,
    pub proj_in: DPtr,
    pub base: DPtr,
    pub scale: DPtr,
    pub ln_w: DPtr,
    pub post_out: DPtr,
    pub comb_out: DPtr,
    pub normed_out: DPtr,
    pub num_tokens: i32,
    pub dim: i32,
    pub sinkhorn_iters: i32,
    pub _pad: i32,
    pub hc_eps: f32,
    pub rms_eps: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5MhcFinishArgs>() == 88);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MoeTileArgs {
    pub topk_idx: DPtr,
    pub sorted_pairs: DPtr,
    pub tile_exp: DPtr,
    pub tile_start: DPtr,
    pub tile_cnt: DPtr,
    pub num_tiles_out: DPtr,
    pub total_pairs: i32,
    pub n_experts: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MoeTileArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MoeGroupedGuArgs {
    pub x: DPtr,
    pub sorted_pairs: DPtr,
    pub tile_exp: DPtr,
    pub tile_start: DPtr,
    pub tile_cnt: DPtr,
    pub num_tiles: DPtr,
    pub gate_codes: DPtr,
    pub gate_params: DPtr,
    pub gate_scales: DPtr,
    pub up_codes: DPtr,
    pub up_params: DPtr,
    pub up_scales: DPtr,
    pub mid_out: DPtr,
    pub top_k: i32,
    pub dim: i32,
    pub inter_local: i32,
    pub limit: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5MoeGroupedGuArgs>() == 120);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MoeGroupedDnArgs {
    pub mid: DPtr,
    pub topk_w: DPtr,
    pub sorted_pairs: DPtr,
    pub tile_exp: DPtr,
    pub tile_start: DPtr,
    pub tile_cnt: DPtr,
    pub num_tiles: DPtr,
    pub down_codes: DPtr,
    pub down_params: DPtr,
    pub down_scales: DPtr,
    pub acc_f32: DPtr,
    pub top_k: i32,
    pub dim: i32,
    pub inter_local: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MoeGroupedDnArgs>() == 104);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5CastArgs {
    pub src: DPtr,
    pub dst: DPtr,
    pub n_elems: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5CastArgs>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MlaSplitkArgs {
    pub q_abs: DPtr,
    pub c_kv: DPtr,
    pub topk_idx: DPtr,
    pub sel_counts: DPtr,
    pub part_out: DPtr,
    pub part_ml: DPtr,
    pub out_lat: DPtr,
    pub pos_ptr: DPtr,
    pub start_pos: i32,
    pub n_heads: i32,
    pub kv_rank: i32,
    pub max_sel: i32,
    pub n_splits: i32,
    pub scale: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5MlaSplitkArgs>() == 88);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MhcTapArgs {
    pub streams: DPtr,
    pub taps_out: DPtr,
    pub num_tokens: i32,
    pub dim: i32,
    pub n_taps: i32,
    pub tap_idx: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MhcTapArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KdaConvSnapArgs {
    pub q_in: DPtr,
    pub k_in: DPtr,
    pub v_in: DPtr,
    pub conv_w: DPtr,
    pub conv_state: DPtr,
    pub snap_conv_out: DPtr,
    pub q_out: DPtr,
    pub k_out: DPtr,
    pub v_out: DPtr,
    pub num_tokens: i32,
    pub qkv_local: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5KdaConvSnapArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KdaRecurSnapArgs {
    pub q: DPtr,
    pub k: DPtr,
    pub v: DPtr,
    pub g: DPtr,
    pub beta: DPtr,
    pub state: DPtr,
    pub snap_state_out: DPtr,
    pub out: DPtr,
    pub num_tokens: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5KdaRecurSnapArgs>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5KpoolSnapArgs {
    pub k_in: DPtr,
    pub gate_in: DPtr,
    pub ape: DPtr,
    pub tail_k: DPtr,
    pub tail_g: DPtr,
    pub snap_tail_k_out: DPtr,
    pub snap_tail_g_out: DPtr,
    pub k_pool: DPtr,
    pub pos_ptr: DPtr,
    pub start_pos: i32,
    pub num_tokens: i32,
    pub head_dim: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5KpoolSnapArgs>() == 88);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5ArgmaxBatchArgs {
    pub logits: DPtr,
    pub out_vals: DPtr,
    pub out_idxs: DPtr,
    pub num_rows: i32,
    pub vocab_local: i32,
    pub vocab_start: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5ArgmaxBatchArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MoeSortArgs {
    pub topk_idx: DPtr,
    pub dst2src: DPtr,
    pub expert_offsets: DPtr,
    pub num_tokens: i32,
    pub top_k: i32,
    pub n_experts: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MoeSortArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5MoeReduceArgs {
    pub partials: DPtr,
    pub shared: DPtr,
    pub out: DPtr,
    pub num_tokens: i32,
    pub top_k: i32,
    pub dim: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5MoeReduceArgs>() == 40);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5EmbedMmArgs {
    pub tokens: DPtr,
    pub embed_w: DPtr,
    pub mm_embeds: DPtr,
    pub streams_out: DPtr,
    pub num_tokens: i32,
    pub dim: i32,
    pub vocab_size: i32,
    pub n_mm: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5EmbedMmArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5VitBiasResArgs {
    pub bias: DPtr,
    pub res: DPtr,
    pub x: DPtr,
    pub rows: i32,
    pub dim: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5VitBiasResArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5VitQkRopeArgs {
    pub qkv: DPtr,
    pub qkv_bias: DPtr,
    pub q_norm_w: DPtr,
    pub k_norm_w: DPtr,
    pub cos_tbl: DPtr,
    pub sin_tbl: DPtr,
    pub q_out: DPtr,
    pub k_out: DPtr,
    pub v_out: DPtr,
    pub n_patches: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub eps: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5VitQkRopeArgs>() == 88);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5VitAttnArgs {
    pub q: DPtr,
    pub k: DPtr,
    pub v: DPtr,
    pub out: DPtr,
    pub n_patches: i32,
    pub n_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
}
const _: () = assert!(std::mem::size_of::<Glm5VitAttnArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5ClampedSwigluFusedArgs {
    pub gu: DPtr,
    pub out: DPtr,
    pub num_tokens: i32,
    pub inter: i32,
    pub limit: f32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5ClampedSwigluFusedArgs>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Glm5VitGeluArgs {
    pub x: DPtr,
    pub n_elems: i32,
    pub _pad: i32,
}
const _: () = assert!(std::mem::size_of::<Glm5VitGeluArgs>() == 16);

impl_kargs!(
    Glm5EmbedArgs,
    Glm5NormArgs,
    Glm5KvWriteArgs,
    Glm5RouterLogitsArgs,
    Glm5MoeGateUpArgs,
    Glm5MoeDownArgs,
    Glm5ArgmaxArgs,
    Glm5MhcNormArgs,
    Glm5MhcFinishArgs,
    Glm5MoeTileArgs,
    Glm5MoeGroupedGuArgs,
    Glm5MoeGroupedDnArgs,
    Glm5CastArgs,
    Glm5MlaSplitkArgs,
    Glm5MhcTapArgs,
    Glm5KdaConvSnapArgs,
    Glm5KdaRecurSnapArgs,
    Glm5KpoolSnapArgs,
    Glm5ArgmaxBatchArgs,
    Glm5MoeSortArgs,
    Glm5MoeReduceArgs,
    Glm5EmbedMmArgs,
    Glm5VitBiasResArgs,
    Glm5VitQkRopeArgs,
    Glm5VitAttnArgs,
    Glm5ClampedSwigluFusedArgs,
    Glm5VitGeluArgs,
    Glm5MhcPrepArgs,
    Glm5MhcCombineArgs,
    Glm5MhcHeadArgs,
    Glm5KdaConvArgs,
    Glm5KdaForgetArgs,
    Glm5KdaRecurArgs,
    Glm5KdaOutNormArgs,
    Glm5KpoolCompressArgs,
    Glm5DsaScoreTopkArgs,
    Glm5MlaAbsorbArgs,
    Glm5MlaAttnArgs,
    Glm5ClampedSwigluArgs,
    Glm5MoeRouterArgs,
    QscGatherSlotsArgs,
    QscSplitRawArgs,
    QscPresencePenaltyArgs,
    NeuAttnProjArgs, NeuGateRouteArgs, NeuExpandArgs, NeuDepthArgs, NeuRotateArgs, NeuRotOutArgs, NeuNf4Args, NeuNf3Args, NeuNf5Args,
    NeuDenseArgs, NeuCorrectionArgs, NeuNormPairArgs, NeuMsgGateArgs, NeuResidualArgs,
    NeuUpdateKvArgs, NeuAttnDecArgs, NeuAttnPreArgs, NeuExpertGemvArgs, NeuExpertGemmArgs,
    NeuRouteArgs, NeuLinkArgs, NeuTailArgs, NeuUnpermuteArgs, NeuCopyArgs, NeuTapArgs,
    NeuFuseArgs, NeuDraftNormArgs, NeuDraftInputArgs, NeuDraftKvArgs, NeuDraftAttnArgs,
    NeuDraftAddArgs, NeuDraftSiluArgs, NeuDraftPickArgs, NeuRestoreArgs,
    NeuXchgArgs, NeuAddRowsArgs,
);
