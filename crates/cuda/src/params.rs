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
    pub _pad: i32,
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
    Tp2StepArgs,
    Tp2AllReduceArgs,
    Tp2VocabRedArgs,
    Q4HcArgs,
    Q4PleArgs,
    Q4GdnArgs,
    Q4QsaArgs,
    Q4MoeArgs,
    Q4ArgmaxArgs,
    FlintElemArgs,
    FlintAttnArgs,
    FlintMoeArgs,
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
    pub ptrs: [DPtr; 4],
    pub sizes: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<Ink2PrefetchL2Args>() == 48);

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
}
const _: () = assert!(std::mem::size_of::<QscMoeArgs>() == 160);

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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q4PleArgs {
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
const _: () = assert!(std::mem::size_of::<Q4PleArgs>() == 160);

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
}
const _: () = assert!(std::mem::size_of::<Q4GdnArgs>() == 152);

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
}
const _: () = assert!(std::mem::size_of::<Q4QsaArgs>() == 216);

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
const _: () = assert!(std::mem::size_of::<FlintMoeArgs>() == 168);


