//! Native `sm_120a` Blackwell CUDA DFlash 2 block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`).
//!
//! Zero-VRAM host-mapped codebooks (`242 MiB` saved), FP8/MXFP8 draft projections,
//! Qwen4 shortlist LM head (40,960 or 61,440 rows including 4,096 rolling IDs),
//! and 100% CUDA-Graph-capturable `commit_ctx` + `propose_block8`!

use crate::params::{
    Ink2RmsNormArgs, Ink2ShortlistGatherArgs, Ink2VisElemArgs, Q4Df2AttnArgs, Q4Df2ConvArgs,
    Q4Df2SelectArgs,
};
use crate::qwen4_config::DFlash2Config;
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, MemBuffer, Sm, Stream};
use crate::safetensors::{Dtype, Safetensors};
use crate::weights::{upload_bytes, LinearWeight};
use anyhow::{ensure, Result};
use std::collections::{HashMap, HashSet};
use std::path::Path;

const SL_STATIC: usize = 36_864;
const SL_STATIC_GB10: usize = 57_344;
const SL_DYNAMIC: usize = 4_096;
const TOPK_CHUNKS: usize = 32;

pub struct Df2LayerWeights {
    pub input_norm: DeviceBuffer,      // bf16 [H]
    pub post_norm: DeviceBuffer,       // bf16 [H]
    pub attn_conv_base: DeviceBuffer,  // bf16 [2, 2, H]
    pub attn_conv_proj: LinearWeight,  // [512, H]
    pub q_proj: LinearWeight,          // [nh*hd, H]
    pub kv_proj: LinearWeight,         // [2*nkv*hd, H] ([k_proj; v_proj])
    pub q_norm: DeviceBuffer,          // bf16 [hd]
    pub k_norm: DeviceBuffer,          // bf16 [hd]
    pub o_proj: LinearWeight,          // [H, nh*hd]
    pub mlp_conv_base: DeviceBuffer,   // bf16 [2, 2, H]
    pub mlp_conv_proj: LinearWeight,   // [512, H]
    pub mlp_w13: LinearWeight,         // [2*inter, H] ([gate; up])
    pub mlp_down: LinearWeight,        // [H, inter]
}

pub struct Df2Shortlist {
    pub lm_codes: DeviceBuffer,        // u8 [total_len, H] (FP8 E4M3)
    pub lm_scales: DeviceBuffer,       // f32 [total_len]
    pub sl_ids: DeviceBuffer,          // i32 [total_len]
    pub gather_pairs: DeviceBuffer,    // i32 [2 * 4096] staging for dynamic updates
    pub static_set: HashSet<u32>,
    pub dyn_map: HashMap<u32, usize>,
    pub dyn_ring: Vec<u32>,
    pub dyn_cursor: usize,
    pub total_len: usize,
    pub lm_head_st: Option<(Safetensors, String)>, // mmap'd full BF16 lm_head when target lm_head is TP-sharded!
}

pub struct Qwen4DFlash2 {
    // Set before capture by the native Qwen4 and Inkling runners.
    pub(crate) rtx_single: bool,
    pub cfg: DFlash2Config,
    valid_vocab: usize,
    pub fc: LinearWeight,              // [H, num_taps * H]
    pub hidden_norm: DeviceBuffer,     // bf16 [H]
    pub norm: DeviceBuffer,            // bf16 [H]
    pub mask_embed: DeviceBuffer,      // bf16 [H]
    pub layers: Vec<Df2LayerWeights>,
    pub sel_h_proj: LinearWeight,      // bf16 [rank, H]
    pub pred_book: MemBuffer,          // bf16 [vocab, rank] (pinned host-mapped!)
    pub succ_book: MemBuffer,          // bf16 [vocab, rank] (pinned host-mapped!)
    pub shortlist: Option<Df2Shortlist>,
    // Per-layer KV rings (`[win, nkv * hd]` BF16)
    pub k_rings: Vec<DeviceBuffer>,
    pub v_rings: Vec<DeviceBuffer>,
    // Scratch buffers (sized for `max_ctx_commit` up to prefill chunk and `block_size = 8`)
    pub ctx_hidden: DeviceBuffer,      // bf16 [max_commit, H]
    pub ctx_kv_raw: DeviceBuffer,      // bf16 [max_commit, 2 * nkv * hd]
    pub block_res: DeviceBuffer,       // bf16 [8, H]
    pub block_norm: DeviceBuffer,      // bf16 [8, H]
    pub block_conv: DeviceBuffer,      // bf16 [8, H]
    pub block_dyn: DeviceBuffer,       // bf16 [8, 512]
    pub block_q: DeviceBuffer,         // bf16 [8, nh * hd]
    pub block_kv_raw: DeviceBuffer,    // bf16 [8, 2 * nkv * hd]
    pub block_k_noise: DeviceBuffer,   // bf16 [8, nkv * hd]
    pub block_v_noise: DeviceBuffer,   // bf16 [8, nkv * hd]
    pub block_attn_out: DeviceBuffer,  // bf16 [8, nh * hd]
    pub block_sub_out: DeviceBuffer,   // bf16 [8, H]
    pub block_mlp_w13: DeviceBuffer,   // bf16 [8, 2 * inter]
    pub block_mlp_mid: DeviceBuffer,   // bf16 [8, inter]
    pub sel_h_out: DeviceBuffer,       // bf16 [7, rank]
    pub logits_f32: DeviceBuffer,      // f32 [proposal rows, shortlist or vocab]
    pub top_vals: DeviceBuffer,        // f32 [max_b * 8, top_k * (1 + TOPK_CHUNKS)]
    pub top_ids: DeviceBuffer,         // i32 [max_b * 8, top_k * (1 + TOPK_CHUNKS)]
    pub max_commit: usize,
    pub max_slots: usize,
}

fn load_ascii_code_mask(model_dir: &Path, vocab_size: usize) -> Vec<bool> {
    let mut mask = vec![false; vocab_size];
    let tj = if model_dir.join("tokenizer.json").is_file() {
        model_dir.join("tokenizer.json")
    } else if model_dir.join("tokenizer-compat/tokenizer.json").is_file() {
        model_dir.join("tokenizer-compat/tokenizer.json")
    } else {
        return mask;
    };
    let Ok(raw) = std::fs::read_to_string(&tj) else {
        return mask;
    };
    let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return mask;
    };
    let Some(vocab) = root.get("model").and_then(|m| m.get("vocab")).and_then(|v| v.as_object()) else {
        return mask;
    };
    for (tok, id_v) in vocab {
        let Some(id) = id_v.as_u64().map(|n| n as usize) else { continue };
        if id >= vocab_size || tok.is_empty() {
            continue;
        }
        // GPT-2 byte-BPE printable ASCII + space ('Ġ' = U+0120) + newline ('Ċ' = U+010A) + tab ('ĉ' = U+0109)
        let is_ascii_code = tok.chars().all(|c| {
            let u = c as u32;
            (33..=126).contains(&u) || u == 0x0120 || u == 0x010A || u == 0x0109 || u == 0x010D
        });
        mask[id] = is_ascii_code;
    }
    mask
}

fn qwen_initial_ids(
    model_dir: &Path,
    vocab_size: usize,
    rank: usize,
    pred_bytes: &[u8],
    succ_bytes: &[u8],
    static_len: usize,
) -> Vec<u32> {
    let ascii_mask = load_ascii_code_mask(model_dir, vocab_size);
    let mut pinned: HashSet<u32> = HashSet::with_capacity(2048);
    let mut static_ids: Vec<u32> = Vec::with_capacity(static_len + SL_DYNAMIC);
    for id in 0..1024u32.min(vocab_size as u32) {
        pinned.insert(id);
        static_ids.push(id);
    }
    for sid in 248_044..248_078u32 {
        if (sid as usize) < vocab_size && pinned.insert(sid) {
            static_ids.push(sid);
        }
    }
    let mut scored: Vec<(f32, u32)> = Vec::with_capacity(vocab_size - static_ids.len());
    for v in 0..vocab_size {
        let vu = v as u32;
        if pinned.contains(&vu) {
            continue;
        }
        let p_row = &pred_bytes[v * rank * 2..(v + 1) * rank * 2];
        let s_row = &succ_bytes[v * rank * 2..(v + 1) * rank * 2];
        let mut ss = 0.0f32;
        for d in (0..rank).step_by(4) {
            let pv = half::bf16::from_le_bytes([p_row[d * 2], p_row[d * 2 + 1]]).to_f32();
            let sv = half::bf16::from_le_bytes([s_row[d * 2], s_row[d * 2 + 1]]).to_f32();
            ss += pv * pv + sv * sv;
        }
        let mut bonus = if v < 40_000 { 1.35f32 } else if v < 100_000 { 1.15f32 } else { 1.0f32 };
        if ascii_mask[v] {
            bonus *= 2.5;
        }
        scored.push((ss.sqrt() * bonus, vu));
    }
    finish_qwen_prior(static_ids, &mut scored, static_len)
}

// The projection and top-k scan the full buffer, even for an empty prompt.
// Start the ring with the next best rows, evicting the weakest first.
fn finish_qwen_prior(mut ids: Vec<u32>, scored: &mut [(f32, u32)], static_len: usize) -> Vec<u32> {
    let need = static_len - ids.len();
    // Leave at least one ID outside the projection for the second selection.
    let by_score = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0);
    scored.select_nth_unstable_by(need, by_score);
    ids.extend(scored[..need].iter().map(|&(_, id)| id));
    ids.sort_unstable();
    let tail = &mut scored[need..];
    tail.select_nth_unstable_by(SL_DYNAMIC, by_score);
    tail[..SL_DYNAMIC].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    ids.extend(tail[..SL_DYNAMIC].iter().map(|&(_, id)| id));
    ids
}

impl Qwen4DFlash2 {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        model_dir: &Path,
        draft_dir: &Path,
        cfg: DFlash2Config,
        embed_bytes: &[u8],
        lm_head: &LinearWeight,
        vocab_size: usize,
        max_commit: usize,
        max_slots: usize,
        use_fp8: bool,
        fixed_ids: Option<Vec<u32>>,
    ) -> Result<Self> {
        Self::load_ex(ctx, stream, kernels, model_dir, draft_dir, cfg, embed_bytes, lm_head, vocab_size, max_commit, max_slots, use_fp8, fixed_ids, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_ex(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        model_dir: &Path,
        draft_dir: &Path,
        cfg: DFlash2Config,
        embed_bytes: &[u8],
        lm_head: &LinearWeight,
        vocab_size: usize,
        max_commit: usize,
        max_slots: usize,
        use_fp8: bool,
        fixed_ids: Option<Vec<u32>>,
        lm_head_sharded: bool,
    ) -> Result<Self> {
        let max_slots = max_slots.clamp(1, 64);
        ensure!(
            cfg.vocab_size >= vocab_size && cfg.hidden_size > 0
                && embed_bytes.len() / 2 / cfg.hidden_size == cfg.vocab_size,
            "DFlash2 embedding shape does not match the target"
        );
        ensure!(
            cfg.num_attention_heads.is_multiple_of(cfg.num_key_value_heads)
                && matches!(cfg.num_attention_heads / cfg.num_key_value_heads, 4 | 8),
            "unsupported DFlash2 query to KV head ratio"
        );
        let st = Safetensors::open_dir(draft_dir)?;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let n_taps = cfg.target_layer_ids.len();
        let dyn_dim = 2 * cfg.conv_kernel_size * cfg.conv_groups();

        let fc_bf16 = upload_bytes(ctx, st.get("fc.weight", Dtype::Bf16, &[h, n_taps * h])?)?;
        let fc = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, fc_bf16, h, n_taps * h, use_fp8)?;
        let hidden_norm = upload_bytes(ctx, st.get("hidden_norm.weight", Dtype::Bf16, &[h])?)?;
        let norm = upload_bytes(ctx, st.get("norm.weight", Dtype::Bf16, &[h])?)?;

        let mask_id = cfg.mask_token_id as usize;
        ensure!(mask_id < vocab_size, "DFlash2 mask_token_id {mask_id} >= vocab_size {vocab_size}");
        let mask_embed = upload_bytes(ctx, &embed_bytes[mask_id * h * 2..(mask_id + 1) * h * 2])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut k_rings = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_rings = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let input_norm = upload_bytes(ctx, st.get(&format!("{p}.input_layernorm.weight"), Dtype::Bf16, &[h])?)?;
            let post_norm = upload_bytes(ctx, st.get(&format!("{p}.post_attention_layernorm.weight"), Dtype::Bf16, &[h])?)?;

            let attn_conv_base = upload_bytes(ctx, st.get(&format!("{p}.attention_conv.base_kernel"), Dtype::Bf16, &[2, cfg.conv_kernel_size, h])?)?;
            let acp_bf16 = upload_bytes(ctx, st.get(&format!("{p}.attention_conv.kernel_projection.weight"), Dtype::Bf16, &[dyn_dim, h])?)?;
            let attn_conv_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, acp_bf16, dyn_dim, h, use_fp8)?;

            let q_bf16 = upload_bytes(ctx, st.get(&format!("{p}.self_attn.q_proj.weight"), Dtype::Bf16, &[q_dim, h])?)?;
            let q_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, q_bf16, q_dim, h, use_fp8)?;
            let k_b = st.get(&format!("{p}.self_attn.k_proj.weight"), Dtype::Bf16, &[kv_dim, h])?;
            let v_b = st.get(&format!("{p}.self_attn.v_proj.weight"), Dtype::Bf16, &[kv_dim, h])?;
            let mut kv_cat = Vec::with_capacity(k_b.len() + v_b.len());
            kv_cat.extend_from_slice(k_b);
            kv_cat.extend_from_slice(v_b);
            let kv_bf16 = upload_bytes(ctx, &kv_cat)?;
            let kv_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, kv_bf16, 2 * kv_dim, h, use_fp8)?;

            let q_norm = upload_bytes(ctx, st.get(&format!("{p}.self_attn.q_norm.weight"), Dtype::Bf16, &[cfg.head_dim])?)?;
            let k_norm = upload_bytes(ctx, st.get(&format!("{p}.self_attn.k_norm.weight"), Dtype::Bf16, &[cfg.head_dim])?)?;
            let o_bf16 = upload_bytes(ctx, st.get(&format!("{p}.self_attn.o_proj.weight"), Dtype::Bf16, &[h, q_dim])?)?;
            let o_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, o_bf16, h, q_dim, use_fp8)?;

            let mlp_conv_base = upload_bytes(ctx, st.get(&format!("{p}.mlp_conv.base_kernel"), Dtype::Bf16, &[2, cfg.conv_kernel_size, h])?)?;
            let mcp_bf16 = upload_bytes(ctx, st.get(&format!("{p}.mlp_conv.kernel_projection.weight"), Dtype::Bf16, &[dyn_dim, h])?)?;
            let mlp_conv_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, mcp_bf16, dyn_dim, h, use_fp8)?;

            let g_b = st.get(&format!("{p}.mlp.gate_proj.weight"), Dtype::Bf16, &[inter, h])?;
            let u_b = st.get(&format!("{p}.mlp.up_proj.weight"), Dtype::Bf16, &[inter, h])?;
            let mut w13_cat = Vec::with_capacity(g_b.len() + u_b.len());
            w13_cat.extend_from_slice(g_b);
            w13_cat.extend_from_slice(u_b);
            let w13_bf16 = upload_bytes(ctx, &w13_cat)?;
            let mlp_w13 = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, w13_bf16, 2 * inter, h, use_fp8)?;
            let dn_bf16 = upload_bytes(ctx, st.get(&format!("{p}.mlp.down_proj.weight"), Dtype::Bf16, &[h, inter])?)?;
            let mlp_down = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, dn_bf16, h, inter, use_fp8)?;

            layers.push(Df2LayerWeights {
                input_norm,
                post_norm,
                attn_conv_base,
                attn_conv_proj,
                q_proj,
                kv_proj,
                q_norm,
                k_norm,
                o_proj,
                mlp_conv_base,
                mlp_conv_proj,
                mlp_w13,
                mlp_down,
            });
            k_rings.push(DeviceBuffer::alloc(ctx, max_slots * cfg.sliding_window * kv_dim * 2)?);
            v_rings.push(DeviceBuffer::alloc(ctx, max_slots * cfg.sliding_window * kv_dim * 2)?);
        }

        let sel_h_proj = LinearWeight::Bf16(upload_bytes(
            ctx,
            st.get("candidate_selector.hidden_projection.weight", Dtype::Bf16, &[cfg.selector_rank, h])?,
        )?);
        let pred_name = if st.has("candidate_selector.predecessor_codebook") {
            "candidate_selector.predecessor_codebook"
        } else {
            "candidate_selector.predecessor_codebook.weight"
        };
        let succ_name = if st.has("candidate_selector.successor_codebook") {
            "candidate_selector.successor_codebook"
        } else {
            "candidate_selector.successor_codebook.weight"
        };
        let pred_bytes = st.get(pred_name, Dtype::Bf16, &[cfg.vocab_size, cfg.selector_rank])?;
        let succ_bytes = st.get(succ_name, Dtype::Bf16, &[cfg.vocab_size, cfg.selector_rank])?;
        let (free_cb, _) = ctx.mem_info()?;
        let (pred_book, succ_book) = if free_cb > 1_200_000_000 && !crate::runner::env_flag("Q4_HOST_CODEBOOKS") {
            (
                MemBuffer::Device(upload_bytes(ctx, pred_bytes)?),
                MemBuffer::Device(upload_bytes(ctx, succ_bytes)?),
            )
        } else {
            (
                MemBuffer::upload_host_mapped_or_device(ctx, pred_bytes)?,
                MemBuffer::upload_host_mapped_or_device(ctx, succ_bytes)?,
            )
        };

        // Qwen4 extends a static prior with a rolling set. Inkling can supply a
        // fixed, fully populated prior over its unpadded vocabulary.
        let use_qwen_prior = vocab_size == cfg.vocab_size && vocab_size > SL_STATIC + SL_DYNAMIC
            && !crate::runner::env_flag("Q4_NO_SHORTLIST");
        let shortlist = if fixed_ids.is_some() || use_qwen_prior {
            if lm_head_sharded || lm_head.fp8_ptrs().is_some() {
                let (full_ids, dynamic_len) = if let Some(ids) = fixed_ids {
                    ensure!(!ids.is_empty() && ids.iter().all(|&id| (id as usize) < vocab_size),
                        "invalid DFlash2 draft vocabulary");
                    (ids, 0)
                } else {
                    // Single-stream GB10 can cover more of the target vocabulary
                    // without paying for a full projection on every proposal.
                    let static_len = if kernels.sm == Sm::Sm121a
                        && max_slots == 1
                        && vocab_size > SL_STATIC_GB10 + SL_DYNAMIC
                    {
                        SL_STATIC_GB10
                    } else {
                        SL_STATIC
                    };
                    (qwen_initial_ids(model_dir, vocab_size, cfg.selector_rank, pred_bytes, succ_bytes, static_len), SL_DYNAMIC)
                };
                let total_len = full_ids.len();
                let static_len = total_len - dynamic_len;
                let static_set = full_ids[..static_len].iter().copied().collect();
                let dyn_ring = full_ids[static_len..].to_vec();
                let dyn_map = dyn_ring.iter().enumerate().map(|(i, &id)| (id, static_len + i)).collect();
                let sl_ids = DeviceBuffer::alloc(ctx, total_len * 4)?;
                let sl_codes = DeviceBuffer::alloc(ctx, total_len * h)?;
                let sl_scales = DeviceBuffer::alloc(ctx, total_len * 4)?;
                let gather_pairs = DeviceBuffer::alloc(ctx, 4096 * 8)?;

                let lm_head_st = if lm_head_sharded {
                    // The sharded path copies rows directly, bypassing the gather that writes IDs.
                    sl_ids.write_async(0, bytemuck::cast_slice(&full_ids), stream)?;
                    let st_m = Safetensors::open_dir(model_dir)?;
                    let lm_name = if st_m.has("lm_head.weight") {
                        "lm_head.weight".to_string()
                    } else if st_m.has("model.language_model.embed_tokens.weight") {
                        "model.language_model.embed_tokens.weight".to_string()
                    } else {
                        "model.embed_tokens.weight".to_string()
                    };
                    let raw_lm = st_m.get(&lm_name, Dtype::Bf16, &[vocab_size, h])?;
                    let row_b = h * 2;
                    for chunk_start in (0..total_len).step_by(4096) {
                        let cnt = (total_len - chunk_start).min(4096);
                        let mut bf_rows = Vec::with_capacity(cnt * row_b);
                        for j in 0..cnt {
                            let tok = full_ids[chunk_start + j] as usize;
                            bf_rows.extend_from_slice(&raw_lm[tok * row_b..(tok + 1) * row_b]);
                        }
                        let tmp_bf = upload_bytes(ctx, &bf_rows)?;
                        let tmp_fp8 = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, tmp_bf, cnt, h, true)?;
                        let (src_c, src_s) = tmp_fp8.fp8_ptrs().expect("FP8 shortlist chunk");
                        crate::runtime::copy_dtod_async(
                            sl_codes.ptr() + (chunk_start * h) as u64,
                            src_c,
                            cnt * h,
                            stream,
                        )?;
                        crate::runtime::copy_dtod_async(
                            sl_scales.ptr() + (chunk_start * 4) as u64,
                            src_s,
                            cnt * 4,
                            stream,
                        )?;
                        stream.synchronize()?;
                    }
                    Some((st_m, lm_name))
                } else {
                    let (lm_codes_ptr, lm_scales_ptr) = lm_head.fp8_ptrs().unwrap();
                    for chunk_start in (0..total_len).step_by(4096) {
                        let cnt = (total_len - chunk_start).min(4096);
                        let mut pairs = Vec::with_capacity(cnt * 2);
                        for j in 0..cnt {
                            let slot = (chunk_start + j) as i32;
                            pairs.push(slot);
                            pairs.push(full_ids[chunk_start + j] as i32);
                        }
                        gather_pairs.write_async(0, bytemuck::cast_slice(&pairs), stream)?;
                        let mut ga = Ink2ShortlistGatherArgs {
                            pairs: gather_pairs.ptr(),
                            sl_ids: sl_ids.ptr(),
                            src_u_codes: lm_codes_ptr,
                            src_u_scales: lm_scales_ptr,
                            dst_u_codes: sl_codes.ptr(),
                            dst_u_scales: sl_scales.ptr(),
                            src_f_codes: 0,
                            src_f_scales: 0,
                            src_f_bias: 0,
                            dst_f_codes: 0,
                            dst_f_scales: 0,
                            dst_f_bias: 0,
                            count: cnt as i32,
                            hidden: h as i32,
                            rank: 0,
                            vocab_size: vocab_size as i32,
                        };
                        unsafe {
                            kernels.launch("ink2_mtp_shortlist_gather", &LaunchConfig::new([cnt as u32, 1, 1], [256, 1, 1], stream), &mut ga)?;
                        }
                    }
                    stream.synchronize()?;
                    None
                };
                Some(Df2Shortlist {
                    lm_codes: sl_codes,
                    lm_scales: sl_scales,
                    sl_ids,
                    gather_pairs,
                    static_set,
                    dyn_map,
                    dyn_ring,
                    dyn_cursor: 0,
                    total_len,
                    lm_head_st,
                })
            } else {
                None
            }
        } else {
            None
        };

        let sl_len = shortlist.as_ref().map_or(cfg.vocab_size, |s| s.total_len);
        let max_rows = if max_slots > 1 { max_slots * cfg.block_size } else { cfg.block_size - 1 };
        let logits_f32 = DeviceBuffer::alloc(ctx, max_rows * sl_len * 4)?;
        // Layout: `[rows * top_k]` final output followed by `[rows * TOPK_CHUNKS * top_k]` stage-1 partials!
        let top_elems = max_rows * cfg.selector_top_k * (1 + TOPK_CHUNKS);
        let top_vals = DeviceBuffer::alloc(ctx, top_elems * 4)?;
        let top_ids = DeviceBuffer::alloc(ctx, top_elems * 4)?;

        let mc = max_commit.max(max_slots * cfg.block_size);
        let mb_bs = max_slots * cfg.block_size;
        Ok(Self {
            cfg,
            rtx_single: false,
            valid_vocab: vocab_size,
            fc,
            hidden_norm,
            norm,
            mask_embed,
            layers,
            sel_h_proj,
            pred_book,
            succ_book,
            shortlist,
            k_rings,
            v_rings,
            ctx_hidden: DeviceBuffer::alloc(ctx, mc * h * 2)?,
            ctx_kv_raw: DeviceBuffer::alloc(ctx, mc * 2 * kv_dim * 2)?,
            block_res: DeviceBuffer::alloc(ctx, mb_bs * h * 2)?,
            block_norm: DeviceBuffer::alloc(ctx, mb_bs * h * 2)?,
            block_conv: DeviceBuffer::alloc(ctx, mb_bs * h * 2)?,
            block_dyn: DeviceBuffer::alloc(ctx, mb_bs * dyn_dim * 2)?,
            block_q: DeviceBuffer::alloc(ctx, mb_bs * q_dim * 2)?,
            block_kv_raw: DeviceBuffer::alloc(ctx, mb_bs * 2 * kv_dim * 2)?,
            block_k_noise: DeviceBuffer::alloc(ctx, mb_bs * kv_dim * 2)?,
            block_v_noise: DeviceBuffer::alloc(ctx, mb_bs * kv_dim * 2)?,
            block_attn_out: DeviceBuffer::alloc(ctx, mb_bs * q_dim * 2)?,
            block_sub_out: DeviceBuffer::alloc(ctx, mb_bs * h * 2)?,
            block_mlp_w13: DeviceBuffer::alloc(ctx, mb_bs * 2 * inter * 2)?,
            block_mlp_mid: DeviceBuffer::alloc(ctx, mb_bs * inter * 2)?,
            sel_h_out: DeviceBuffer::alloc(ctx, max_rows * 256 * 2)?,
            logits_f32,
            top_vals,
            top_ids,
            max_commit: mc,
            max_slots,
        })
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<()> {
        for b in &self.k_rings {
            b.zero_async(stream)?;
        }
        for b in &self.v_rings {
            b.zero_async(stream)?;
        }
        Ok(())
    }

    /// Add unseen prompt/output tokens to the dynamic ring when present.
    pub fn note_tokens_async(
        &mut self,
        stream: &Stream,
        kernels: &Kernels,
        lm_head: &LinearWeight,
        tokens: &[u32],
    ) -> Result<()> {
        let Some(sl) = self.shortlist.as_mut() else {
            return Ok(());
        };
        if sl.dyn_ring.is_empty() {
            return Ok(());
        }
        let mut pairs: Vec<i32> = Vec::new();
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size || sl.static_set.contains(&tok) || sl.dyn_map.contains_key(&tok) {
                continue;
            }
            let ring_idx = sl.dyn_cursor;
            sl.dyn_cursor = (sl.dyn_cursor + 1) % SL_DYNAMIC;
            let old = sl.dyn_ring[ring_idx];
            sl.dyn_map.remove(&old);
            sl.dyn_ring[ring_idx] = tok;
            let slot = sl.total_len - sl.dyn_ring.len() + ring_idx;
            sl.dyn_map.insert(tok, slot);
            pairs.push(slot as i32);
            pairs.push(tok as i32);
            if pairs.len() >= 4096 * 2 {
                break;
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }
        let cnt = pairs.len() / 2;
        if let Some((ref st_m, ref lm_name)) = sl.lm_head_st {
            let h = self.cfg.hidden_size;
            let row_b = h * 2;
            let raw_lm = st_m.get(lm_name, Dtype::Bf16, &[self.cfg.vocab_size, h])?;
            let mut bf_rows = Vec::with_capacity(cnt * row_b);
            for i in 0..cnt {
                let tok = pairs[2 * i + 1] as usize;
                bf_rows.extend_from_slice(&raw_lm[tok * row_b..(tok + 1) * row_b]);
            }
            let ctx = stream.context();
            let tmp_bf = upload_bytes(ctx, &bf_rows)?;
            let tmp_fp8 = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, tmp_bf, cnt, h, true)?;
            let (src_c, src_s) = tmp_fp8.fp8_ptrs().expect("FP8 dynamic shortlist");
            for i in 0..cnt {
                let slot = pairs[2 * i] as usize;
                let tok = pairs[2 * i + 1];
                sl.sl_ids.write_async(slot * 4, bytemuck::bytes_of(&tok), stream)?;
                crate::runtime::copy_dtod_async(sl.lm_codes.ptr() + (slot * h) as u64, src_c + (i * h) as u64, h, stream)?;
                crate::runtime::copy_dtod_async(sl.lm_scales.ptr() + (slot * 4) as u64, src_s + (i * 4) as u64, 4, stream)?;
            }
            stream.synchronize()?;
            return Ok(());
        }
        let Some((lm_codes_ptr, lm_scales_ptr)) = lm_head.fp8_ptrs() else {
            return Ok(());
        };
        sl.gather_pairs.write_async(0, bytemuck::cast_slice(&pairs), stream)?;
        let mut ga = Ink2ShortlistGatherArgs {
            pairs: sl.gather_pairs.ptr(),
            sl_ids: sl.sl_ids.ptr(),
            src_u_codes: lm_codes_ptr,
            src_u_scales: lm_scales_ptr,
            dst_u_codes: sl.lm_codes.ptr(),
            dst_u_scales: sl.lm_scales.ptr(),
            src_f_codes: 0,
            src_f_scales: 0,
            src_f_bias: 0,
            dst_f_codes: 0,
            dst_f_scales: 0,
            dst_f_bias: 0,
            count: cnt as i32,
            hidden: self.cfg.hidden_size as i32,
            rank: 0,
            vocab_size: self.cfg.vocab_size as i32,
        };
        unsafe {
            kernels.launch("ink2_mtp_shortlist_gather", &LaunchConfig::new([cnt as u32, 1, 1], [256, 1, 1], stream), &mut ga)
        }
    }

    /// Commit `count` verified target hidden-tap rows (`[batch_b * count, 5 * H]`) into DFlash2 KV rings.
    /// Single-slot prefill/spec uses `batch_b = 1, slot_offset = slot, d_slot_ids = 0`.
    /// Batched spec uses `batch_b = B, count = W, d_slot_ids = &slot_ids[0..B]`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_context_batch(
        &self,
        stream: &Stream,
        kernels: &Kernels,
        taps_ptr: u64,
        count: usize,
        batch_b: usize,
        slot_offset: usize,
        start_pos: usize,
        d_pos: u64,
        d_count: u64,
        d_slot_ids: u64,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<()> {
        let total = count * batch_b;
        if total == 0 {
            return Ok(());
        }
        ensure!(total <= self.max_commit, "DFlash2 commit total {total} > max_commit {}", self.max_commit);
        let h = self.cfg.hidden_size;
        let in_dim = self.cfg.target_layer_ids.len() * h;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let ring_slot_bytes = (self.cfg.sliding_window * kv_dim * 2) as u64;
        let use_pdl = !crate::runner::env_flag("INK_NO_PDL");

        // 1. `ctx_hidden = hidden_norm(fc(taps))`
        self.fc.as_ref().gemm_bf16_ex(kernels, stream, taps_ptr, self.ctx_hidden.ptr(), total, h, in_dim, mxfp8_scratch)?;
        let mut rn = Ink2RmsNormArgs {
            x: self.ctx_hidden.ptr(),
            weight: self.hidden_norm.ptr(),
            out: self.ctx_hidden.ptr(),
            rows: total as i32,
            dim: h as i32,
            eps: self.cfg.rms_norm_eps,
            input_is_f32: 0,
        };
        let mut lcfg_rn = LaunchConfig::new([total as u32, 1, 1], [256, 1, 1], stream);
        lcfg_rn.pdl = use_pdl;
        unsafe { kernels.launch("ink2_rms_norm_bf16", &lcfg_rn, &mut rn)? };

        // 2. For each draft layer, project `[K | V]` and write to ring
        for (l, lw) in self.layers.iter().enumerate() {
            lw.kv_proj.as_ref().gemm_bf16_ex(
                kernels,
                stream,
                self.ctx_hidden.ptr(),
                self.ctx_kv_raw.ptr(),
                total,
                2 * kv_dim,
                h,
                mxfp8_scratch,
            )?;
            let mut ka = Q4Df2AttnArgs {
                q_raw: 0,
                kv_raw: self.ctx_kv_raw.ptr(),
                q_norm: 0,
                k_norm: lw.k_norm.ptr(),
                k_ring: self.k_rings[l].ptr() + (slot_offset as u64) * ring_slot_bytes,
                v_ring: self.v_rings[l].ptr() + (slot_offset as u64) * ring_slot_bytes,
                k_noise: 0,
                v_noise: 0,
                d_pos,
                d_count,
                d_slot_ids,
                out_bf16: 0,
                pos_offset: start_pos as i32,
                count: count as i32,
                nh: self.cfg.num_attention_heads as i32,
                nkv: self.cfg.num_key_value_heads as i32,
                hd: self.cfg.head_dim as i32,
                win: self.cfg.sliding_window as i32,
                rope_theta: self.cfg.rope_theta,
                eps: self.cfg.rms_norm_eps,
                causal: self.cfg.is_causal as i32,
                _pad: 0,
            };
            let mut lcfg = LaunchConfig::new([self.cfg.num_key_value_heads as u32, count as u32, batch_b as u32], [128, 1, 1], stream);
            lcfg.pdl = use_pdl;
            unsafe { kernels.launch("q4_df2_kv_commit", &lcfg, &mut ka)? };
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_ctx_async(
        &self,
        stream: &Stream,
        kernels: &Kernels,
        taps_ptr: u64,
        count: usize,
        start_pos: usize,
        d_pos: u64,
        d_count: u64,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<()> {
        self.commit_context_batch(stream, kernels, taps_ptr, count, 1, 0, start_pos, d_pos, d_count, 0, mxfp8_scratch)
    }

    /// Run 1 parallel DFlash2 draft pass (`block_size = 8`, 1 anchor + 7 proposals) for `batch_b` slots!
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block8_batch_async(
        &self,
        stream: &Stream,
        kernels: &Kernels,
        target_embed_ptr: u64,
        lm_head: &LinearWeight,
        batch_b: usize,
        d_pos: u64,
        d_anchor: u64,
        d_slot_ids: u64,
        d_verify_toks: u64,
        confidences: u64,
        embed_norm: Option<(u64, f32)>,
        mxfp8_scratch: Option<(u64, u64)>,
    ) -> Result<()> {
        ensure!(batch_b >= 1 && batch_b <= self.max_slots, "DFlash2 batch_b {batch_b} > max_slots {}", self.max_slots);
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let inter = self.cfg.intermediate_size;
        let dyn_dim = 2 * self.cfg.conv_kernel_size * self.cfg.conv_groups();
        let bs = self.cfg.block_size; // 8
        let total_bs = batch_b * bs;
        let steps = bs - 1;           // 7
        let use_pdl = !crate::runner::env_flag("INK_NO_PDL");

        // 1. Init `[embed(anchor[b]), mask_embed x 7]` -> `block_res`
        let mut init_a = Q4Df2SelectArgs {
            d_anchor,
            embed_w: target_embed_ptr,
            mask_embed: self.mask_embed.ptr(),
            block_out: self.block_res.ptr(),
            hidden: h as i32,
            ..Default::default()
        };
        let mut lcfg_init = LaunchConfig::new([bs as u32, batch_b as u32, 1], [256, 1, 1], stream);
        lcfg_init.pdl = use_pdl;
        unsafe { kernels.launch("q4_df2_init_block8", &lcfg_init, &mut init_a)? };

        // Inkling uses the target's learned embedding normalization on both the
        // known anchor and every mask. This precedes the first residual branch.
        if let Some((weight, eps)) = embed_norm {
            let mut norm = Ink2RmsNormArgs {
                x: self.block_res.ptr(),
                weight,
                out: self.block_res.ptr(),
                rows: total_bs as i32,
                dim: h as i32,
                eps,
                input_is_f32: 0,
            };
            let mut launch = LaunchConfig::new([total_bs as u32, 1, 1], [256, 1, 1], stream);
            launch.pdl = use_pdl;
            unsafe { kernels.launch("ink2_rms_norm_bf16", &launch, &mut norm)? };
        }

        // 2. Sliding-window GQA and grouped dynamic convolution.
        for (l, lw) in self.layers.iter().enumerate() {
            if l == 0 {
                let mut rn = Ink2RmsNormArgs {
                    x: self.block_res.ptr(),
                    weight: lw.input_norm.ptr(),
                    out: self.block_norm.ptr(),
                    rows: total_bs as i32,
                    dim: h as i32,
                    eps: self.cfg.rms_norm_eps,
                    input_is_f32: 0,
                };
                let mut lcfg_rn = LaunchConfig::new([total_bs as u32, 1, 1], [256, 1, 1], stream);
                lcfg_rn.pdl = use_pdl;
                unsafe { kernels.launch("ink2_rms_norm_bf16", &lcfg_rn, &mut rn)? };
            }

            // Attention dynamic conv prepare
            lw.attn_conv_proj.as_ref().gemm_bf16_ex(kernels, stream, self.block_norm.ptr(), self.block_dyn.ptr(), total_bs, dyn_dim, h, mxfp8_scratch)?;
            let mut cp = Q4Df2ConvArgs {
                x_in: self.block_norm.ptr(),
                residual: 0,
                norm_w: 0,
                base_k: lw.attn_conv_base.ptr(),
                dyn_k: self.block_dyn.ptr(),
                out_conv: self.block_conv.ptr(),
                out_res: 0,
                m: bs as i32,
                hidden: h as i32,
                kern: self.cfg.conv_kernel_size as i32,
                group_size: self.cfg.conv_group_size as i32,
                side: 0,
                eps: self.cfg.rms_norm_eps,
            };
            let mut lcfg_c = LaunchConfig::new([bs as u32, batch_b as u32, 1], [256, 1, 1], stream);
            lcfg_c.pdl = use_pdl;
            unsafe { kernels.launch("q4_df2_conv_op", &lcfg_c, &mut cp)? };

            // Q + KV projections
            if total_bs <= 16 {
                let seg_q = lw.q_proj.as_ref().rows_gemm_seg(self.block_conv.ptr(), self.block_q.ptr(), q_dim, 0, false);
                let seg_kv = lw.kv_proj.as_ref().rows_gemm_seg(self.block_conv.ptr(), self.block_kv_raw.ptr(), 2 * kv_dim, seg_q.tile_end, false);
                crate::weights::LinearWeightRef::launch_rows_gemm_segments(
                    &[seg_q, seg_kv],
                    kernels,
                    stream,
                    total_bs,
                    h,
                    0,
                    0.0,
                    0,
                    0,
                )?;
            } else {
                lw.q_proj.as_ref().gemm_bf16_ex(kernels, stream, self.block_conv.ptr(), self.block_q.ptr(), total_bs, q_dim, h, mxfp8_scratch)?;
                lw.kv_proj.as_ref().gemm_bf16_ex(kernels, stream, self.block_conv.ptr(), self.block_kv_raw.ptr(), total_bs, 2 * kv_dim, h, mxfp8_scratch)?;
            }

            // Q/K norm + RoPE + ring attention with model-specific noise visibility.
            let mut aa = Q4Df2AttnArgs {
                q_raw: self.block_q.ptr(),
                kv_raw: self.block_kv_raw.ptr(),
                q_norm: lw.q_norm.ptr(),
                k_norm: lw.k_norm.ptr(),
                k_ring: self.k_rings[l].ptr(),
                v_ring: self.v_rings[l].ptr(),
                k_noise: self.block_k_noise.ptr(),
                v_noise: self.block_v_noise.ptr(),
                d_pos,
                d_count: 0,
                d_slot_ids,
                out_bf16: self.block_attn_out.ptr(),
                pos_offset: 0,
                count: bs as i32,
                nh: self.cfg.num_attention_heads as i32,
                nkv: self.cfg.num_key_value_heads as i32,
                hd: self.cfg.head_dim as i32,
                win: self.cfg.sliding_window as i32,
                rope_theta: self.cfg.rope_theta,
                eps: self.cfg.rms_norm_eps,
                causal: self.cfg.is_causal as i32,
                _pad: 0,
            };
            let mut lcfg_ap = LaunchConfig::new([(self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32, bs as u32, batch_b as u32], [128, 1, 1], stream);
            lcfg_ap.pdl = use_pdl;
            unsafe { kernels.launch("q4_df2_attn_prep", &lcfg_ap, &mut aa)? };

            // One CTA per pair of queries sharing a KV head on the measured shapes.
            let (name, blocks, threads) = match (kernels.sm, aa.nh, aa.nkv, aa.hd, aa.win, aa.causal) {
                (sm, 16, 2, 128, 2048, 1) if sm == Sm::Sm121a || self.rtx_single => ("q4_df2_attn_ring_g8", aa.nh / 2, 256),
                (sm, 32, 8, 128, 2048, 0) if sm == Sm::Sm121a || self.rtx_single => ("q4_df2_attn_ring_g4", aa.nh / 2, 256),
                _ => ("q4_df2_attn_ring", aa.nkv, 32 * (aa.nh / aa.nkv)),
            };
            let mut lcfg_ar = LaunchConfig::new(
                [blocks as u32, bs as u32, batch_b as u32], [threads as u32, 1, 1], stream,
            );
            lcfg_ar.pdl = use_pdl;
            unsafe { kernels.launch(name, &lcfg_ar, &mut aa)? };

            // o_proj -> attention conv finish + residual add + fused post_attention_layernorm!
            lw.o_proj.as_ref().gemm_bf16_ex(kernels, stream, self.block_attn_out.ptr(), self.block_sub_out.ptr(), total_bs, h, q_dim, mxfp8_scratch)?;
            let mut cf = Q4Df2ConvArgs {
                x_in: self.block_sub_out.ptr(),
                residual: self.block_res.ptr(),
                norm_w: lw.post_norm.ptr(),
                base_k: lw.attn_conv_base.ptr(),
                dyn_k: self.block_dyn.ptr(),
                out_conv: self.block_norm.ptr(),
                out_res: self.block_res.ptr(),
                m: bs as i32,
                hidden: h as i32,
                kern: self.cfg.conv_kernel_size as i32,
                group_size: self.cfg.conv_group_size as i32,
                side: 1,
                eps: self.cfg.rms_norm_eps,
            };
            unsafe { kernels.launch("q4_df2_conv_op", &lcfg_c, &mut cf)? };

            // MLP dynamic conv prepare
            lw.mlp_conv_proj.as_ref().gemm_bf16_ex(kernels, stream, self.block_norm.ptr(), self.block_dyn.ptr(), total_bs, dyn_dim, h, mxfp8_scratch)?;
            cp.base_k = lw.mlp_conv_base.ptr();
            unsafe { kernels.launch("q4_df2_conv_op", &lcfg_c, &mut cp)? };

            // MLP gate_up -> SwiGLU -> down
            lw.mlp_w13.as_ref().gemm_bf16_ex(kernels, stream, self.block_conv.ptr(), self.block_mlp_w13.ptr(), total_bs, 2 * inter, h, mxfp8_scratch)?;
            let mut sw = Ink2VisElemArgs {
                x: self.block_mlp_w13.ptr(),
                y: 0,
                out: self.block_mlp_mid.ptr(),
                rows: total_bs as i32,
                width: inter as i32,
                ..Default::default()
            };
            let mut lcfg_sw = LaunchConfig::new([((total_bs * inter) as u32).div_ceil(256), 1, 1], [256, 1, 1], stream);
            lcfg_sw.pdl = use_pdl;
            unsafe { kernels.launch("ink2_mtp_swiglu", &lcfg_sw, &mut sw)? };

            lw.mlp_down.as_ref().gemm_bf16_ex(kernels, stream, self.block_mlp_mid.ptr(), self.block_sub_out.ptr(), total_bs, h, inter, mxfp8_scratch)?;

            // MLP conv finish + residual add + fused next layer's input_layernorm (or final `norm`)!
            let next_norm_ptr = if l + 1 < self.layers.len() {
                self.layers[l + 1].input_norm.ptr()
            } else {
                self.norm.ptr()
            };
            let mut mcf = Q4Df2ConvArgs {
                x_in: self.block_sub_out.ptr(),
                residual: self.block_res.ptr(),
                norm_w: next_norm_ptr,
                base_k: lw.mlp_conv_base.ptr(),
                dyn_k: self.block_dyn.ptr(),
                out_conv: self.block_norm.ptr(),
                out_res: self.block_res.ptr(),
                m: bs as i32,
                hidden: h as i32,
                kern: self.cfg.conv_kernel_size as i32,
                group_size: self.cfg.conv_group_size as i32,
                side: 1,
                eps: self.cfg.rms_norm_eps,
            };
            unsafe { kernels.launch("q4_df2_conv_op", &lcfg_c, &mut mcf)? };
        }

        // 3. For `batch_b == 1`, slice rows `1..8` (`7` rows); for `batch_b > 1`, run all `batch_b * 8` rows zero-copy!
        let (prop_h_ptr, lm_rows) = if batch_b == 1 {
            (self.block_norm.ptr() + (h * 2) as u64, steps)
        } else {
            (self.block_norm.ptr(), total_bs)
        };

        // 4. Draft LM head (compact or full vocabulary) + candidate selector hidden_projection
        let (sl_len, sl_ids_ptr) = if let Some(sl) = &self.shortlist {
            let sl_w = crate::weights::LinearWeightRef::Fp8 {
                codes_ptr: sl.lm_codes.ptr(),
                scales_ptr: sl.lm_scales.ptr(),
                _lt: std::marker::PhantomData,
            };
            sl_w.gemm_f32_ex(kernels, stream, prop_h_ptr, self.logits_f32.ptr(), lm_rows, sl.total_len, h, mxfp8_scratch)?;
            (sl.total_len, sl.sl_ids.ptr())
        } else {
            lm_head.as_ref().gemm_f32_ex(kernels, stream, prop_h_ptr, self.logits_f32.ptr(), lm_rows, self.cfg.vocab_size, h, mxfp8_scratch)?;
            (self.cfg.vocab_size, 0)
        };
        self.sel_h_proj.gemm_bf16(kernels, stream, prop_h_ptr, self.sel_h_out.ptr(), lm_rows, self.cfg.selector_rank, h)?;

        // 5. Fast 2-stage parallel Top-16 + bilinear path walk (`grid = [batch_b, 1, 1]`)!
        let part_off_bytes = (lm_rows * self.cfg.selector_top_k * 4) as u64;
        let mut sa1 = Q4Df2SelectArgs {
            logits_f32: self.logits_f32.ptr(),
            sl_ids: sl_ids_ptr,
            h_proj: self.sel_h_out.ptr(),
            pred_book: self.pred_book.ptr(),
            succ_book: self.succ_book.ptr(),
            top_vals: self.top_vals.ptr() + part_off_bytes,
            top_ids: self.top_ids.ptr() + part_off_bytes,
            d_anchor,
            d_accepted: 0,
            d_pos,
            d_verify_toks,
            round_out_host: 0,
            embed_w: 0,
            mask_embed: 0,
            block_out: 0,
            steps: lm_rows as i32,
            sl_len: sl_len as i32,
            rank: self.cfg.selector_rank as i32,
            top_k: self.cfg.selector_top_k as i32,
            hidden: h as i32,
            out_mult: self.cfg.output_multiplier,
            valid_vocab: self.valid_vocab as i32,
            post_softcap: if self.cfg.softcap_after_correction { self.cfg.final_logit_softcapping } else { 0.0 },
            confidences,
        };
        let mut lcfg_tk1 = LaunchConfig::new([TOPK_CHUNKS as u32, lm_rows as u32, 1], [256, 1, 1], stream);
        lcfg_tk1.pdl = use_pdl;
        unsafe { kernels.launch("q4_df2_topk16_stage1", &lcfg_tk1, &mut sa1)? };

        let mut sa2 = sa1;
        sa2.top_vals = self.top_vals.ptr();
        sa2.top_ids = self.top_ids.ptr();
        sa2.sl_len = (TOPK_CHUNKS * self.cfg.selector_top_k) as i32;
        let mut lcfg_tk2 = LaunchConfig::new([lm_rows as u32, 1, 1], [256, 1, 1], stream);
        lcfg_tk2.pdl = use_pdl;
        unsafe { kernels.launch("q4_df2_topk16_stage2", &lcfg_tk2, &mut sa2)? };

        let mut sa_w = sa2;
        sa_w.steps = steps as i32; // 7 walk steps per slot!
        let mut lcfg_w = LaunchConfig::new([batch_b as u32, 1, 1], [256, 1, 1], stream);
        lcfg_w.pdl = use_pdl;
        unsafe { kernels.launch("q4_df2_selector_walk", &lcfg_w, &mut sa_w)? };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_block8_async(
        &self,
        stream: &Stream,
        kernels: &Kernels,
        target_embed_ptr: u64,
        lm_head: &LinearWeight,
        d_pos: u64,
        d_anchor: u64,
        d_verify_toks: u64,
    ) -> Result<()> {
        self.propose_block8_batch_async(stream, kernels, target_embed_ptr, lm_head, 1, d_pos, d_anchor, 0, d_verify_toks, 0, None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_prior_populates_every_projection_row() {
        for static_len in [SL_STATIC, SL_STATIC_GB10] {
            let total_len = static_len + SL_DYNAMIC;
            // Smallest eligible vocabulary, with token zero pinned and one excluded row.
            let mut scored: Vec<_> = (1..=total_len as u32).map(|id| (id as f32, id)).collect();
            let ids = finish_qwen_prior(vec![0], &mut scored, static_len);
            assert_eq!(ids.len(), total_len);
            assert_eq!(ids[0], 0);
            assert!(ids[1..static_len].iter().copied().eq(SL_DYNAMIC as u32 + 2..=total_len as u32));
            assert!(ids[static_len..].iter().copied().eq(2..=SL_DYNAMIC as u32 + 1));

            // Score ties can change the cutoff token but must never duplicate an ID.
            for row in &mut scored {
                row.0 = 1.0;
            }
            let ids = finish_qwen_prior(vec![0], &mut scored, static_len);
            assert_eq!(ids.len(), total_len);
            assert_eq!(ids.iter().copied().collect::<HashSet<_>>().len(), total_len);
        }
    }
}
