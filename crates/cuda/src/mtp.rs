//! Single-slot 3-layer DSpark (`block_size = 8`, `gamma = 7`, `rnn_hidden`) CUDA speculative drafter.

use crate::config::{Inkling2Config, Inkling2MtpConfig};
use crate::params::*;
use crate::runner::SingleSlot;
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Stream};
use crate::safetensors::{Dtype, Safetensors};
use crate::weights::{launch_bf16_linear, InklingWeights, LinearWeight};
use anyhow::Result;
use half::bf16;
use std::path::Path;

fn e4m3_to_f32_host(c: u8) -> f32 {
    let e = ((c >> 3) & 15) as i32;
    let m = (c & 7) as u32;
    let sign = if (c & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    if e == 15 && m == 7 {
        return 0.0;
    }
    if e == 0 {
        return sign * (m as f32) * (1.0 / 512.0);
    }
    let val = f32::from_bits((((e - 7 + 127) as u32) << 23) | (m << 20));
    sign * val
}

fn alloc_buf(ctx: &Context, bytes: usize) -> Result<DeviceBuffer> {
    ctx.bind()?;
    DeviceBuffer::alloc(ctx, bytes.max(16))
}

fn upload_bf16(ctx: &Context, st: &Safetensors, name: &str, shape: &[usize]) -> Result<DeviceBuffer> {
    let bytes = st.get(name, Dtype::Bf16, shape)?;
    let b = alloc_buf(ctx, bytes.len())?;
    b.write(0, bytes)?;
    Ok(b)
}

fn upload_bf16_concat(ctx: &Context, st: &Safetensors, parts: &[(&str, &[usize])]) -> Result<DeviceBuffer> {
    let mut all = Vec::new();
    for &(name, shape) in parts {
        all.extend_from_slice(st.get(name, Dtype::Bf16, shape)?);
    }
    let b = alloc_buf(ctx, all.len())?;
    b.write(0, &all)?;
    Ok(b)
}

pub struct MtpDevLayer {
    pub dflare_norm: DeviceBuffer,
    pub in_norm: DeviceBuffer,
    pub post_norm: DeviceBuffer,
    pub qkv_proj: LinearWeight,
    pub kv_proj_ctx: LinearWeight,
    pub o_proj: LinearWeight,
    pub q_norm: DeviceBuffer,
    pub k_norm: DeviceBuffer,
    pub k_norm_ctx: DeviceBuffer,
    pub gate_up_proj: LinearWeight,
    pub down_proj: LinearWeight,
    pub is_local: bool,
}

pub struct MtpScratch {
    pub d_ctx_mix: DeviceBuffer,
    pub d_ctx_kv: DeviceBuffer,
    pub d_blk_hidden: DeviceBuffer,
    pub d_blk_norm: DeviceBuffer,
    pub d_blk_qkv: DeviceBuffer,
    pub d_blk_q: DeviceBuffer,
    pub d_blk_k: DeviceBuffer,
    pub d_blk_v: DeviceBuffer,
    pub d_blk_attn: DeviceBuffer,
    pub d_blk_proj: DeviceBuffer,
    pub d_blk_gate_up: DeviceBuffer,
    pub d_blk_act: DeviceBuffer,
    pub d_final_norm: DeviceBuffer,
    pub d_gqa_splitk: DeviceBuffer,
    pub d_rnn_state: DeviceBuffer,
    pub d_rnn_state_next: DeviceBuffer,
    pub d_rnn_in: DeviceBuffer,
    pub d_rnn_proj: DeviceBuffer,
    pub d_rnn_ctx: DeviceBuffer,
    pub d_latent: DeviceBuffer,
    pub d_base_logits: DeviceBuffer,
    pub d_base_max_idx: DeviceBuffer,
    pub d_fold_pvals: DeviceBuffer,
    pub d_fold_pidxs: DeviceBuffer,
    pub d_xq: DeviceBuffer,
    pub d_xs: DeviceBuffer,
    pub d_temp: DeviceBuffer,
    pub d_rng: DeviceBuffer,
}

pub const SHORTLIST_STATIC: usize = 28_672;
pub const SHORTLIST_DYN: usize = 4_096;
pub const SHORTLIST_CAP: usize = SHORTLIST_STATIC + SHORTLIST_DYN;

pub struct MtpShortlist {
    pub unembed: LinearWeight,
    pub fold_codes: DeviceBuffer,
    pub fold_scales: DeviceBuffer,
    pub fold_bias: DeviceBuffer,
    pub d_ids: DeviceBuffer,
    pub d_pairs_tmp: DeviceBuffer,
    pub static_seen: Vec<bool>,
    pub dyn_seen_gen: Vec<u32>,
    pub cur_gen: u32,
    pub dyn_cursor: usize,
    pub dyn_ring: Vec<i32>,
    pub hidden: usize,
    pub rank: usize,
    pub vocab_size: usize,
}

pub(crate) fn df2_static_ids(dir: &Path, cfg: &Inkling2Config) -> Result<Option<Vec<u32>>> {
    let path = dir.join("mtp.safetensors");
    let Some(m) = &cfg.mtp else { return Ok(None) };
    if !path.is_file() || crate::runner::env_flag("INK_FULL_MTP") {
        return Ok(None);
    }
    let st = Safetensors::open_file(&path)?;
    let key = "markov_head.markov_w1.weight";
    if !st.has(key) {
        return Ok(None);
    }
    let t = &cfg.text;
    let rows = st.get(key, Dtype::Bf16, &[t.vocab_size, m.markov_rank])?;
    const CAP: usize = 61_440;
    Ok(Some(crate::host::markov_top_ids(rows, m.markov_rank, t.unpadded_vocab_size, CAP)))
}

impl MtpShortlist {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ckpt_dir: Option<&Path>,
        gguf_tokens: Option<&[String]>,
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        mw1_bf16_bytes: &[u8],
        unembed_codes_ptr: u64,
        unembed_scales: &DeviceBuffer,
        fold_codes: &DeviceBuffer,
        fold_scales: &DeviceBuffer,
        fold_bias: &DeviceBuffer,
        vocab_size: usize,
        unpadded_vocab: usize,
        hidden: usize,
        rank: usize,
    ) -> Result<Self> {
        let n_valid = unpadded_vocab.min(vocab_size);
        let static_cnt = SHORTLIST_STATIC.min(n_valid);
        let ext_path = std::env::var_os("INK_SHORTLIST_FILE")
            .map(std::path::PathBuf::from)
            .or_else(|| ckpt_dir.map(|d| d.join("shortlist.bin")));
        let mut static_ids: Vec<u32> = if let Some(raw) = ext_path.as_ref().and_then(|p| std::fs::read(p).ok()) {
            let mut seen = vec![false; vocab_size];
            let mut ids = Vec::with_capacity(static_cnt);
            for ch in raw.chunks_exact(4) {
                if ids.len() >= static_cnt {
                    break;
                }
                let t = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as usize;
                if t < n_valid && !seen[t] {
                    seen[t] = true;
                    ids.push(t as u32);
                }
            }
            ids
        } else {
            let mut is_ascii_bpe = vec![false; n_valid];
            let mut pinned_tok = vec![false; n_valid];
            if !crate::runner::env_flag("INK_OLD_SHORTLIST") {
                if let Some(toks) = gguf_tokens {
                    for (id, tok) in toks.iter().enumerate().take(n_valid) {
                        if tok.chars().count() <= 1 {
                            pinned_tok[id] = true;
                        }
                        is_ascii_bpe[id] = tok.chars().all(|c| {
                            matches!(c as u32, 0x21..=0x7E | 0x0109 | 0x010A | 0x0120)
                        });
                    }
                } else if let Some(raw) = ckpt_dir.and_then(|d| std::fs::read_to_string(d.join("tokenizer.json")).ok()) {
                    if let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) {
                        if let Some(vocab) = root.get("model").and_then(|m| m.get("vocab")).and_then(|v| v.as_object()) {
                            for (tok, val) in vocab {
                                if let Some(id) = val.as_u64().map(|x| x as usize) {
                                    if id < n_valid {
                                        if tok.chars().count() <= 1 {
                                            pinned_tok[id] = true;
                                        }
                                        is_ascii_bpe[id] = tok.chars().all(|c| {
                                            matches!(c as u32, 0x21..=0x7E | 0x0109 | 0x010A | 0x0120)
                                        });
                                    }
                                }
                            }
                        }
                        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
                            for item in added {
                                if let Some(id) = item.get("id").and_then(|v| v.as_u64()).map(|x| x as usize) {
                                    if id < n_valid {
                                        pinned_tok[id] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let ascii_w = std::env::var("INK_ASCII_SL_BONUS")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(1.10_f32);
            let mut fb_host = vec![0u8; vocab_size * 2];
            let use_fb = crate::runner::env_flag("INK_FB_SHORTLIST") && fold_bias.read(0, &mut fb_host).is_ok();
            let row_bytes = rank * 2;
            let mut scored: Vec<(f32, usize)> = (0..n_valid)
                .map(|v| {
                    let norm = mw1_bf16_bytes
                        .get(v * row_bytes..(v + 1) * row_bytes)
                        .map_or(0.0, crate::host::markov_row_norm);
                    let fb = if use_fb {
                        bf16::from_bits(u16::from_le_bytes([fb_host[v * 2], fb_host[v * 2 + 1]])).to_f32().max(-4.0) * 0.35
                    } else {
                        0.0
                    };
                    let pin = if pinned_tok[v] || v < 512 || v >= n_valid.saturating_sub(256) {
                        1.0e6_f32
                    } else {
                        0.0_f32
                    };
                    let ascii_bonus = if is_ascii_bpe[v] { ascii_w } else { 0.0_f32 };
                    (pin + norm + ascii_bonus + fb, v)
                })
                .collect();
            scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored[..static_cnt].iter().map(|&(_, id)| id as u32).collect()
        };
        static_ids.sort_unstable();

        let mut static_seen = vec![false; vocab_size];
        let mut init_pairs = Vec::with_capacity(SHORTLIST_CAP * 2);
        for (slot_i, &tid) in static_ids.iter().enumerate() {
            static_seen[tid as usize] = true;
            init_pairs.push(slot_i as i32);
            init_pairs.push(tid as i32);
        }
        for slot_i in static_cnt..SHORTLIST_CAP {
            init_pairs.push(slot_i as i32);
            init_pairs.push(-1i32);
        }

        let u_codes = alloc_buf(ctx, SHORTLIST_CAP * hidden)?;
        let u_scales = alloc_buf(ctx, SHORTLIST_CAP * 4)?;
        let f_codes = alloc_buf(ctx, SHORTLIST_CAP * rank)?;
        let f_scales = alloc_buf(ctx, SHORTLIST_CAP * 4)?;
        let f_bias = alloc_buf(ctx, SHORTLIST_CAP * 2)?;
        let d_ids = alloc_buf(ctx, SHORTLIST_CAP * 4)?;
        let d_pairs_tmp = alloc_buf(ctx, SHORTLIST_CAP * 8)?;
        d_pairs_tmp.write(0, bytemuck::cast_slice(&init_pairs))?;

        let mut ga = Ink2ShortlistGatherArgs {
            pairs: d_pairs_tmp.ptr(),
            sl_ids: d_ids.ptr(),
            src_u_codes: unembed_codes_ptr,
            src_u_scales: unembed_scales.ptr(),
            dst_u_codes: u_codes.ptr(),
            dst_u_scales: u_scales.ptr(),
            src_f_codes: fold_codes.ptr(),
            src_f_scales: fold_scales.ptr(),
            src_f_bias: fold_bias.ptr(),
            dst_f_codes: f_codes.ptr(),
            dst_f_scales: f_scales.ptr(),
            dst_f_bias: f_bias.ptr(),
            count: SHORTLIST_CAP as i32,
            hidden: hidden as i32,
            rank: rank as i32,
            vocab_size: vocab_size as i32,
        };
        unsafe {
            kernels.launch(
                "ink2_mtp_shortlist_gather",
                &LaunchConfig::new([SHORTLIST_CAP as u32, 1, 1], [256, 1, 1], stream),
                &mut ga,
            )?;
        }
        stream.synchronize()?;

        Ok(Self {
            unembed: LinearWeight::Fp8 { codes: u_codes, scales: u_scales },
            fold_codes: f_codes,
            fold_scales: f_scales,
            fold_bias: f_bias,
            d_ids,
            d_pairs_tmp,
            static_seen,
            dyn_seen_gen: vec![0; vocab_size],
            cur_gen: 1,
            dyn_cursor: 0,
            dyn_ring: vec![-1; SHORTLIST_DYN],
            hidden,
            rank,
            vocab_size,
        })
    }

    pub fn reset_async(&mut self, stream: &Stream) -> Result<()> {
        self.cur_gen = self.cur_gen.wrapping_add(1).max(1);
        if self.cur_gen == 1 {
            self.dyn_seen_gen.fill(0);
        }
        self.dyn_cursor = 0;
        self.dyn_ring.fill(-1);
        crate::runtime::check(
            unsafe {
                cudarc::driver::sys::cuMemsetD32Async(
                    self.d_ids.ptr() + (SHORTLIST_STATIC * 4) as u64,
                    0xFFFF_FFFF,
                    SHORTLIST_DYN,
                    stream.raw(),
                )
            },
            "cuMemsetD32Async(shortlist_reset)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn note_tokens_async(
        &mut self,
        toks: &[u32],
        unembed_codes_ptr: u64,
        unembed_scales_ptr: u64,
        fold_codes_ptr: u64,
        fold_scales_ptr: u64,
        fold_bias_ptr: u64,
        stream: &Stream,
        kernels: &Kernels,
    ) -> Result<()> {
        let mut pairs: Vec<i32> = Vec::new();
        for &t in toks {
            let ti = t as usize;
            if ti >= self.vocab_size || self.static_seen[ti] || self.dyn_seen_gen[ti] == self.cur_gen {
                continue;
            }
            let old = self.dyn_ring[self.dyn_cursor];
            if old >= 0 && (old as usize) < self.vocab_size {
                self.dyn_seen_gen[old as usize] = 0;
            }
            let dst_slot = SHORTLIST_STATIC + self.dyn_cursor;
            self.dyn_ring[self.dyn_cursor] = t as i32;
            self.dyn_seen_gen[ti] = self.cur_gen;
            self.dyn_cursor = (self.dyn_cursor + 1) % SHORTLIST_DYN;
            pairs.push(dst_slot as i32);
            pairs.push(t as i32);
            if pairs.len() >= SHORTLIST_DYN * 2 {
                break;
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }
        let cnt = pairs.len() / 2;
        self.d_pairs_tmp.write_async(0, bytemuck::cast_slice(&pairs), stream)?;
        let (u_codes_dst, u_scales_dst) = self.unembed.fp8_ptrs().unwrap();
        let mut ga = Ink2ShortlistGatherArgs {
            pairs: self.d_pairs_tmp.ptr(),
            sl_ids: self.d_ids.ptr(),
            src_u_codes: unembed_codes_ptr,
            src_u_scales: unembed_scales_ptr,
            dst_u_codes: u_codes_dst,
            dst_u_scales: u_scales_dst,
            src_f_codes: fold_codes_ptr,
            src_f_scales: fold_scales_ptr,
            src_f_bias: fold_bias_ptr,
            dst_f_codes: self.fold_codes.ptr(),
            dst_f_scales: self.fold_scales.ptr(),
            dst_f_bias: self.fold_bias.ptr(),
            count: cnt as i32,
            hidden: self.hidden as i32,
            rank: self.rank as i32,
            vocab_size: self.vocab_size as i32,
        };
        let mut lcfg = LaunchConfig::new([cnt as u32, 1, 1], [256, 1, 1], stream);
        lcfg.pdl = !crate::runner::env_flag("INK_NO_PDL");
        unsafe { kernels.launch("ink2_mtp_shortlist_gather", &lcfg, &mut ga) }
    }
}

pub struct MtpCuda {
    pub cfg: Inkling2MtpConfig,
    pub vocab_size: usize,
    pub unpadded_vocab: usize,
    pub softcap: f32,
    pub fuse_alpha: DeviceBuffer,
    pub mask_embed: DeviceBuffer,
    pub norm: DeviceBuffer,
    pub layers: Vec<MtpDevLayer>,
    pub head_dflare_norm: DeviceBuffer,
    pub markov_w1: DeviceBuffer,
    pub rnn_proj_w: DeviceBuffer,
    pub rnn_rec_w: Option<DeviceBuffer>,
    pub rnn_h_proj: Option<LinearWeight>,
    pub rnn_f_proj: Option<LinearWeight>,
    pub rnn_proj_b: DeviceBuffer,
    pub fold_weight: LinearWeight,
    pub fold_row_l2: Option<DeviceBuffer>,
    pub fold_bias: DeviceBuffer,
    pub shortlist: Option<MtpShortlist>,
    pub scratch: MtpScratch,
    pub fused_markov_rnn: bool,
    pub cs_prune: bool,
}

impl MtpCuda {
    #[allow(clippy::too_many_arguments)]
    pub fn load_optional(
        ckpt_dir: &Path,
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        full_cfg: &Inkling2Config,
        unembed_w_bf16: &DeviceBuffer,
        unembed_w_quant: &LinearWeight,
        max_rows: usize,
        fp8_mtp: bool,
    ) -> Result<Option<Self>> {
        let Some(m) = &full_cfg.mtp else {
            return Ok(None);
        };
        let mtp_path = ckpt_dir.join("mtp.safetensors");
        if !mtp_path.is_file() {
            return Ok(None);
        }
        let st = Safetensors::open_file(&mtp_path)?;
        if !st.has("fuse_weight") {
            return Ok(None);
        }

        let h = m.hidden_size;
        let qd = m.num_attention_heads * m.head_dim;
        let kvd = m.num_key_value_heads * m.head_dim;
        let n_taps = m.target_layer_ids.len();
        let vocab_size = full_cfg.text.vocab_size;
        let r = m.markov_rank;

        let fuse_bytes = st.get("fuse_weight", Dtype::Bf16, &[m.num_hidden_layers + 1, n_taps])?;
        let fuse_f32: Vec<f32> = fuse_bytes
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let mut fuse_alpha_bytes = Vec::with_capacity(fuse_bytes.len());
        for row_i in 0..(m.num_hidden_layers + 1) {
            let row = &fuse_f32[row_i * n_taps..(row_i + 1) * n_taps];
            let mx = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
            let exps: Vec<f64> = row.iter().map(|&v| ((v as f64) - mx).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for e in exps {
                fuse_alpha_bytes.extend_from_slice(&bf16::from_f32((e / sum) as f32).to_bits().to_le_bytes());
            }
        }
        let fuse_alpha = alloc_buf(ctx, fuse_alpha_bytes.len())?;
        fuse_alpha.write(0, &fuse_alpha_bytes)?;

        let mask_embed = upload_bf16(ctx, &st, "mask_embed", &[h])?;
        let norm = upload_bf16(ctx, &st, "norm.weight", &[h])?;

        let mut layers = Vec::with_capacity(m.num_hidden_layers);
        for l in 0..m.num_hidden_layers {
            let lp = format!("layers.{l}");
            let qn = format!("{lp}.self_attn.q_proj.weight");
            let kn = format!("{lp}.self_attn.k_proj.weight");
            let vn = format!("{lp}.self_attn.v_proj.weight");
            let kcn = format!("{lp}.self_attn.k_proj_ctx.weight");
            let vcn = format!("{lp}.self_attn.v_proj_ctx.weight");
            let gn = format!("{lp}.mlp.gate_proj.weight");
            let un = format!("{lp}.mlp.up_proj.weight");
            let qkv_bf16 = upload_bf16_concat(ctx, &st, &[(&qn, &[qd, h]), (&kn, &[kvd, h]), (&vn, &[kvd, h])])?;
            let kv_ctx_bf16 = upload_bf16_concat(ctx, &st, &[(&kcn, &[kvd, h]), (&vcn, &[kvd, h])])?;
            let o_bf16 = upload_bf16(ctx, &st, &format!("{lp}.self_attn.o_proj.weight"), &[h, qd])?;
            let gu_bf16 = upload_bf16_concat(ctx, &st, &[(&gn, &[m.intermediate_size, h]), (&un, &[m.intermediate_size, h])])?;
            let down_bf16 = upload_bf16(ctx, &st, &format!("{lp}.mlp.down_proj.weight"), &[h, m.intermediate_size])?;
            layers.push(MtpDevLayer {
                dflare_norm: upload_bf16(ctx, &st, &format!("{lp}.dflare_norm.weight"), &[h])?,
                in_norm: upload_bf16(ctx, &st, &format!("{lp}.input_layernorm.weight"), &[h])?,
                post_norm: upload_bf16(ctx, &st, &format!("{lp}.post_attention_layernorm.weight"), &[h])?,
                qkv_proj: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, qkv_bf16, qd + 2 * kvd, h, fp8_mtp)?,
                kv_proj_ctx: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, kv_ctx_bf16, 2 * kvd, h, fp8_mtp)?,
                o_proj: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, o_bf16, h, qd, fp8_mtp)?,
                q_norm: upload_bf16(ctx, &st, &format!("{lp}.self_attn.q_norm.weight"), &[m.head_dim])?,
                k_norm: upload_bf16(ctx, &st, &format!("{lp}.self_attn.k_norm.weight"), &[m.head_dim])?,
                k_norm_ctx: upload_bf16(ctx, &st, &format!("{lp}.self_attn.k_norm_ctx.weight"), &[m.head_dim])?,
                gate_up_proj: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, gu_bf16, 2 * m.intermediate_size, h, fp8_mtp)?,
                down_proj: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, down_bf16, h, m.intermediate_size, fp8_mtp)?,
                is_local: m.local_layer_ids.contains(&l),
            });
        }

        let head_dflare_norm = upload_bf16(ctx, &st, "markov_head.dflare_norm.weight", &[h])?;
        let mw1_bytes = st.get("markov_head.markov_w1.weight", Dtype::Bf16, &[vocab_size, r])?;
        let markov_w1 = upload_bf16(ctx, &st, "markov_head.markov_w1.weight", &[vocab_size, r])?;
        let rnn_full_bytes = st.get("markov_head.rnn_proj.weight", Dtype::Bf16, &[3 * r, 2 * r + 2 * h])?;
        let use_factored_rnn = fp8_mtp
            && r == 256
            && (h & 127) == 0
            && !crate::runner::env_flag("INK_UNFUSED_RNN")
            && !crate::runner::env_flag("INK_NO_FACTORED_RNN");
        let (rnn_proj_w, rnn_rec_w, rnn_h_proj, rnn_f_proj) = if use_factored_rnn {
            let full_cols = 2 * r + 2 * h;
            let rec_cols = 2 * r;
            let mut rec_bytes = Vec::with_capacity(3 * r * rec_cols * 2);
            let mut h_bytes = Vec::with_capacity(3 * r * h * 2);
            let mut f_bytes = Vec::with_capacity(3 * r * h * 2);
            for row in 0..(3 * r) {
                let r_off = row * full_cols * 2;
                let h_off = r_off + rec_cols * 2;
                let f_off = h_off + h * 2;
                rec_bytes.extend_from_slice(&rnn_full_bytes[r_off..h_off]);
                h_bytes.extend_from_slice(&rnn_full_bytes[h_off..f_off]);
                f_bytes.extend_from_slice(&rnn_full_bytes[f_off..f_off + h * 2]);
            }
            let d_rec = alloc_buf(ctx, rec_bytes.len())?;
            d_rec.write(0, &rec_bytes)?;
            let d_h_bf16 = alloc_buf(ctx, h_bytes.len())?;
            d_h_bf16.write(0, &h_bytes)?;
            let d_f_bf16 = alloc_buf(ctx, f_bytes.len())?;
            d_f_bf16.write(0, &f_bytes)?;
            let h_fp8 = LinearWeight::quantize_from_bf16(ctx, stream, kernels, d_h_bf16, 3 * r, h)?;
            let f_fp8 = LinearWeight::quantize_from_bf16(ctx, stream, kernels, d_f_bf16, 3 * r, h)?;
            (alloc_buf(ctx, 16)?, Some(d_rec), Some(h_fp8), Some(f_fp8))
        } else {
            let d_full = upload_bf16(ctx, &st, "markov_head.rnn_proj.weight", &[3 * r, 2 * r + 2 * h])?;
            (d_full, None, None, None)
        };
        let rnn_proj_b = upload_bf16(ctx, &st, "markov_head.rnn_proj.bias", &[3 * r])?;

        let hw_bytes = st.get("markov_head.hidden_out.weight", Dtype::Bf16, &[h, r])?;
        let mut hw_t_bytes = vec![0u8; h * r * 2];
        for row_h in 0..h {
            for col_r in 0..r {
                let src_off = (row_h * r + col_r) * 2;
                let dst_off = (col_r * h + row_h) * 2;
                hw_t_bytes[dst_off] = hw_bytes[src_off];
                hw_t_bytes[dst_off + 1] = hw_bytes[src_off + 1];
            }
        }
        let d_hw_t = alloc_buf(ctx, hw_t_bytes.len())?;
        d_hw_t.write(0, &hw_t_bytes)?;
        let d_hb = upload_bf16(ctx, &st, "markov_head.hidden_out.bias", &[h])?;

        let fold_weight_bf16 = alloc_buf(ctx, vocab_size * r * 2)?;
        let fold_bias = alloc_buf(ctx, vocab_size * 2)?;
        launch_bf16_linear(kernels, stream, unembed_w_bf16.ptr(), d_hw_t.ptr(), fold_weight_bf16.ptr(), vocab_size, r, h)?;
        launch_bf16_linear(kernels, stream, unembed_w_bf16.ptr(), d_hb.ptr(), fold_bias.ptr(), vocab_size, 1, h)?;
        stream.synchronize()?;

        let use_shortlist = fp8_mtp
            && vocab_size > 65_536
            && r == 256
            && unembed_w_quant.fp8_ptrs().is_some()
            && !crate::runner::env_flag("INK_FULL_MTP");
        let fold_weight = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, fold_weight_bf16, vocab_size, r, fp8_mtp)?;
        let fold_row_l2 = if !use_shortlist {
            if let LinearWeight::Fp8 { ref codes, ref scales } = fold_weight {
                if r == 256 {
                    let mut lut = [0.0f64; 256];
                    for c in 0..256usize {
                        let v = e4m3_to_f32_host(c as u8) as f64;
                        lut[c] = v * v;
                    }
                    let mut raw_codes = vec![0u8; vocab_size * r];
                    let mut raw_sc_bytes = vec![0u8; vocab_size * 4];
                    codes.read(0, &mut raw_codes)?;
                    scales.read(0, &mut raw_sc_bytes)?;
                    let mut l2_host = Vec::with_capacity(vocab_size);
                    for v in 0..vocab_size {
                        let sc = f32::from_le_bytes([
                            raw_sc_bytes[v * 4],
                            raw_sc_bytes[v * 4 + 1],
                            raw_sc_bytes[v * 4 + 2],
                            raw_sc_bytes[v * 4 + 3],
                        ]) as f64;
                        let crow = &raw_codes[v * r..(v + 1) * r];
                        let mut ssq = 0.0f64;
                        for &b in crow {
                            ssq += lut[b as usize];
                        }
                        l2_host.push((ssq.sqrt() * sc.abs() * 1.002) as f32);
                    }
                    let buf = alloc_buf(ctx, vocab_size * 4)?;
                    buf.write(0, bytemuck::cast_slice(&l2_host))?;
                    Some(buf)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let shortlist = if use_shortlist {
            if let (LinearWeight::Fp8 { codes: fc, scales: fs }, LinearWeight::Fp8 { codes: uc, scales: us }) =
                (&fold_weight, unembed_w_quant)
            {
                Some(MtpShortlist::build(
                    Some(ckpt_dir),
                    None,
                    ctx,
                    stream,
                    kernels,
                    mw1_bytes,
                    uc.ptr(),
                    us,
                    fc,
                    fs,
                    &fold_bias,
                    vocab_size,
                    full_cfg.text.unpadded_vocab_size,
                    h,
                    r,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let bs = m.block_size;
        let gamma = bs - 1;
        let active_vocab = if shortlist.is_some() { SHORTLIST_CAP } else { vocab_size };
        let fold_parts = active_vocab.div_ceil(128).max(1);
        let ctx_rows_cap = max_rows.max(bs).max(crate::runner::MAX_SPEC_WIDTH);
        let max_mtp_k = h.max(qd).max(m.intermediate_size);
        let d_temp = alloc_buf(ctx, 16)?;
        d_temp.zero()?;
        let d_rng = alloc_buf(ctx, 16)?;
        d_rng.zero()?;
        let d_base_max_idx = alloc_buf(ctx, bs.max(16) * 4)?;
        d_base_max_idx.zero()?;

        let d_xq = alloc_buf(ctx, (ctx_rows_cap * max_mtp_k).max(4 * 16 * 4608 * 4 + 4096))?;
        d_xq.zero()?;
        let scratch = MtpScratch {
            d_ctx_mix: alloc_buf(ctx, ctx_rows_cap * h * 2)?,
            d_ctx_kv: alloc_buf(ctx, ctx_rows_cap * (2 * kvd) * 2)?,
            d_blk_hidden: alloc_buf(ctx, bs * h * 2)?,
            d_blk_norm: alloc_buf(ctx, bs * h * 2)?,
            d_blk_qkv: alloc_buf(ctx, bs * (qd + 2 * kvd) * 2)?,
            d_blk_q: alloc_buf(ctx, bs * qd * 2)?,
            d_blk_k: alloc_buf(ctx, bs * kvd * 2)?,
            d_blk_v: alloc_buf(ctx, bs * kvd * 2)?,
            d_blk_attn: alloc_buf(ctx, bs * qd * 2)?,
            d_blk_proj: alloc_buf(ctx, bs * h * 2)?,
            d_blk_gate_up: alloc_buf(ctx, bs * (2 * m.intermediate_size) * 2)?,
            d_blk_act: alloc_buf(ctx, bs * m.intermediate_size * 2)?,
            d_final_norm: alloc_buf(ctx, bs * h * 2)?,
            d_gqa_splitk: alloc_buf(ctx, bs * m.num_attention_heads * 32 * 130 * 4)?,
            d_rnn_state: alloc_buf(ctx, r * 2)?,
            d_rnn_state_next: alloc_buf(ctx, r * 2)?,
            d_rnn_in: alloc_buf(ctx, (2 * r + 2 * h) * 2)?,
            d_rnn_proj: alloc_buf(ctx, 3 * r * 2)?,
            d_rnn_ctx: alloc_buf(ctx, bs * 3 * r * 4)?,
            d_latent: alloc_buf(ctx, r * 2)?,
            d_base_logits: alloc_buf(ctx, gamma * active_vocab * 4)?,
            d_base_max_idx,
            d_fold_pvals: alloc_buf(ctx, 2 * fold_parts.max(64) * 4)?,
            d_fold_pidxs: alloc_buf(ctx, fold_parts.max(64) * 4)?,
            d_xq,
            d_xs: alloc_buf(ctx, ctx_rows_cap * (max_mtp_k / 16).max(4))?,
            d_temp,
            d_rng,
        };

        let fused_markov_rnn = !crate::runner::env_flag("INK_UNFUSED_RNN");
        let cs_prune = crate::runner::env_flag("INK_CS_PRUNE");
        Ok(Some(Self {
            cfg: m.clone(),
            vocab_size,
            unpadded_vocab: full_cfg.text.unpadded_vocab_size,
            softcap: full_cfg.text.final_logit_softcapping,
            fuse_alpha,
            mask_embed,
            norm,
            layers,
            head_dflare_norm,
            markov_w1,
            rnn_proj_w,
            rnn_rec_w,
            rnn_h_proj,
            rnn_f_proj,
            rnn_proj_b,
            fold_weight,
            fold_row_l2,
            fold_bias,
            shortlist,
            scratch,
            fused_markov_rnn,
            cs_prune,
        }))
    }

    /// Load a `dflash` (`dspark-*.gguf`) speculative drafter directly into `MtpCuda`!
    #[allow(clippy::too_many_arguments)]
    pub fn load_dspark_gguf(
        g_target: &gguf::Gguf,
        g_dspark: &gguf::Gguf,
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        full_cfg: &Inkling2Config,
        unembed_w_quant: &LinearWeight,
        max_rows: usize,
        fp8_mtp: bool,
    ) -> Result<Option<Self>> {
        use anyhow::Context as _;
        use quant::{dequant_row, Canonical};

        let Some(m) = &full_cfg.mtp else {
            return Ok(None);
        };
        let h = m.hidden_size;
        let qd = m.num_attention_heads * m.head_dim;
        let kvd = m.num_key_value_heads * m.head_dim;
        let n_taps = m.target_layer_ids.len();
        let vocab_size = full_cfg.text.vocab_size;
        let r = m.markov_rank;

        fn dft_f32(g: &gguf::Gguf, name: &str) -> Result<Vec<f32>> {
            let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing DSpark tensor {name}"))?;
            let ne: usize = t.dims.iter().product::<u64>() as usize;
            let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
            let mut out = vec![0.0f32; ne];
            dequant_row(canon, g.tensor_bytes(name)?, &mut out);
            Ok(out)
        }

        fn f32_to_bf16(vals: &[f32]) -> Vec<u8> {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                b.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            b
        }

        fn upload_dft_bf16_1d(ctx: &Context, g: &gguf::Gguf, name: &str, len: usize) -> Result<DeviceBuffer> {
            let v = dft_f32(g, name)?;
            let slice = &v[..len.min(v.len())];
            let b = alloc_buf(ctx, slice.len() * 2)?;
            b.write(0, &f32_to_bf16(slice))?;
            Ok(b)
        }

        fn dft_2d_bf16_padded(g: &gguf::Gguf, name: &str, pad_rows: usize, cols: usize) -> Result<Vec<u8>> {
            let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing DSpark tensor {name}"))?;
            let src_cols = t.dims[0] as usize;
            let src_rows = t.dims.get(1).copied().unwrap_or(1) as usize;
            if src_cols != cols || src_rows > pad_rows {
                anyhow::bail!("DSpark {name}: dims [{src_cols}, {src_rows}] != [{cols}, <={pad_rows}]");
            }
            let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let row_bytes = (cols / be) * bb;
            let raw = g.tensor_bytes(name)?;
            let mut out = vec![0u8; pad_rows * cols * 2];
            let mut frow = vec![0.0f32; cols];
            for r_i in 0..src_rows {
                dequant_row(canon, &raw[r_i * row_bytes..(r_i + 1) * row_bytes], &mut frow);
                let dst = &mut out[r_i * cols * 2..(r_i + 1) * cols * 2];
                for (c, &v) in frow.iter().enumerate() {
                    let b = bf16::from_f32(v).to_bits().to_le_bytes();
                    dst[c * 2] = b[0];
                    dst[c * 2 + 1] = b[1];
                }
            }
            Ok(out)
        }

        // `blk.{0..n_layer}.ctx_mix.weight` + `markov_ctx_mix.weight` are already post-softmax in GGUF!
        let mut fuse_f32 = Vec::with_capacity((m.num_hidden_layers + 1) * n_taps);
        for l in 0..m.num_hidden_layers {
            fuse_f32.extend_from_slice(&dft_f32(g_dspark, &format!("blk.{l}.ctx_mix.weight"))?[..n_taps]);
        }
        if g_dspark.tensors.iter().any(|t| t.name == "markov_ctx_mix.weight") {
            fuse_f32.extend_from_slice(&dft_f32(g_dspark, "markov_ctx_mix.weight")?[..n_taps]);
        } else {
            fuse_f32.extend(std::iter::repeat_n(0.0f32, n_taps));
        }
        let fuse_alpha_bytes = f32_to_bf16(&fuse_f32);
        let fuse_alpha = alloc_buf(ctx, fuse_alpha_bytes.len())?;
        fuse_alpha.write(0, &fuse_alpha_bytes)?;

        let mask_embed = upload_dft_bf16_1d(ctx, g_dspark, "mask_embd.weight", h)?;
        let norm = upload_dft_bf16_1d(ctx, g_dspark, "output_norm.weight", h)?;

        let mut layers = Vec::with_capacity(m.num_hidden_layers);
        for l in 0..m.num_hidden_layers {
            let mut qkv = dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.attn_q.weight"), qd, h)?;
            qkv.extend_from_slice(&dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.attn_k.weight"), kvd, h)?);
            qkv.extend_from_slice(&dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.attn_v.weight"), kvd, h)?);
            let qkv_bf16 = alloc_buf(ctx, qkv.len())?;
            qkv_bf16.write(0, &qkv)?;

            let mut kv_ctx = dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.attn_k_ctx.weight"), kvd, h)?;
            kv_ctx.extend_from_slice(&dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.attn_v_ctx.weight"), kvd, h)?);
            let kv_ctx_bf16 = alloc_buf(ctx, kv_ctx.len())?;
            kv_ctx_bf16.write(0, &kv_ctx)?;

            let o_bytes = dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.attn_output.weight"), h, qd)?;
            let o_bf16 = alloc_buf(ctx, o_bytes.len())?;
            o_bf16.write(0, &o_bytes)?;

            let mut gu = dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.ffn_gate.weight"), m.intermediate_size, h)?;
            gu.extend_from_slice(&dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.ffn_up.weight"), m.intermediate_size, h)?);
            let gu_bf16 = alloc_buf(ctx, gu.len())?;
            gu_bf16.write(0, &gu)?;

            let dn_bytes = dft_2d_bf16_padded(g_dspark, &format!("blk.{l}.ffn_down.weight"), h, m.intermediate_size)?;
            let down_bf16 = alloc_buf(ctx, dn_bytes.len())?;
            down_bf16.write(0, &dn_bytes)?;

            layers.push(MtpDevLayer {
                dflare_norm: upload_dft_bf16_1d(ctx, g_dspark, &format!("blk.{l}.ctx_norm.weight"), h)?,
                in_norm: upload_dft_bf16_1d(ctx, g_dspark, &format!("blk.{l}.attn_norm.weight"), h)?,
                post_norm: upload_dft_bf16_1d(ctx, g_dspark, &format!("blk.{l}.ffn_norm.weight"), h)?,
                qkv_proj: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, qkv_bf16, qd + 2 * kvd, h, fp8_mtp)?,
                kv_proj_ctx: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, kv_ctx_bf16, 2 * kvd, h, fp8_mtp)?,
                o_proj: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, o_bf16, h, qd, fp8_mtp)?,
                q_norm: upload_dft_bf16_1d(ctx, g_dspark, &format!("blk.{l}.attn_q_norm.weight"), m.head_dim)?,
                k_norm: upload_dft_bf16_1d(ctx, g_dspark, &format!("blk.{l}.attn_k_norm.weight"), m.head_dim)?,
                k_norm_ctx: upload_dft_bf16_1d(ctx, g_dspark, &format!("blk.{l}.attn_k_ctx_norm.weight"), m.head_dim)?,
                gate_up_proj: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, gu_bf16, 2 * m.intermediate_size, h, fp8_mtp)?,
                down_proj: LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, down_bf16, h, m.intermediate_size, fp8_mtp)?,
                is_local: m.local_layer_ids.contains(&l),
            });
        }

        let head_dflare_norm = if g_dspark.tensors.iter().any(|t| t.name == "markov_ctx_norm.weight") {
            upload_dft_bf16_1d(ctx, g_dspark, "markov_ctx_norm.weight", h)?
        } else {
            let ones = vec![1.0f32; h];
            let b = alloc_buf(ctx, h * 2)?;
            b.write(0, &f32_to_bf16(&ones))?;
            b
        };
        let mw1_bytes = dft_2d_bf16_padded(g_dspark, "markov_w1.weight", vocab_size, r)?;
        let markov_w1 = alloc_buf(ctx, mw1_bytes.len())?;
        markov_w1.write(0, &mw1_bytes)?;

        let rnn_full_bytes = dft_2d_bf16_padded(g_dspark, "joint_proj.weight", 3 * r, 2 * r + 2 * h)?;
        let use_factored_rnn = fp8_mtp
            && r == 256
            && (h & 127) == 0
            && !crate::runner::env_flag("INK_UNFUSED_RNN")
            && !crate::runner::env_flag("INK_NO_FACTORED_RNN");
        let (rnn_proj_w, rnn_rec_w, rnn_h_proj, rnn_f_proj) = if use_factored_rnn {
            let full_cols = 2 * r + 2 * h;
            let rec_cols = 2 * r;
            let mut rec_bytes = Vec::with_capacity(3 * r * rec_cols * 2);
            let mut h_bytes = Vec::with_capacity(3 * r * h * 2);
            let mut f_bytes = Vec::with_capacity(3 * r * h * 2);
            for row in 0..(3 * r) {
                let r_off = row * full_cols * 2;
                let h_off = r_off + rec_cols * 2;
                let f_off = h_off + h * 2;
                rec_bytes.extend_from_slice(&rnn_full_bytes[r_off..h_off]);
                h_bytes.extend_from_slice(&rnn_full_bytes[h_off..f_off]);
                f_bytes.extend_from_slice(&rnn_full_bytes[f_off..f_off + h * 2]);
            }
            let d_rec = alloc_buf(ctx, rec_bytes.len())?;
            d_rec.write(0, &rec_bytes)?;
            let d_h_bf16 = alloc_buf(ctx, h_bytes.len())?;
            d_h_bf16.write(0, &h_bytes)?;
            let d_f_bf16 = alloc_buf(ctx, f_bytes.len())?;
            d_f_bf16.write(0, &f_bytes)?;
            let h_fp8 = LinearWeight::quantize_from_bf16(ctx, stream, kernels, d_h_bf16, 3 * r, h)?;
            let f_fp8 = LinearWeight::quantize_from_bf16(ctx, stream, kernels, d_f_bf16, 3 * r, h)?;
            (alloc_buf(ctx, 16)?, Some(d_rec), Some(h_fp8), Some(f_fp8))
        } else {
            let d_full = alloc_buf(ctx, rnn_full_bytes.len())?;
            d_full.write(0, &rnn_full_bytes)?;
            (d_full, None, None, None)
        };
        let rnn_proj_b = upload_dft_bf16_1d(ctx, g_dspark, "joint_proj.bias", 3 * r)?;

        // `markov_w2.weight` (`[vocab_unpadded, r]`) & `markov_w2.bias` (`[vocab_unpadded]`) are already pre-folded in GGUF!
        let fw_bytes = dft_2d_bf16_padded(g_dspark, "markov_w2.weight", vocab_size, r)?;
        let fold_weight_bf16 = alloc_buf(ctx, fw_bytes.len())?;
        fold_weight_bf16.write(0, &fw_bytes)?;
        drop(fw_bytes);

        let mut fb_f32 = dft_f32(g_dspark, "markov_w2.bias")?;
        fb_f32.resize(vocab_size, 0.0);
        let fb_bytes = f32_to_bf16(&fb_f32);
        let fold_bias = alloc_buf(ctx, fb_bytes.len())?;
        fold_bias.write(0, &fb_bytes)?;

        let use_shortlist = fp8_mtp
            && vocab_size > 65_536
            && r == 256
            && unembed_w_quant.fp8_ptrs().is_some()
            && !crate::runner::env_flag("INK_FULL_MTP");
        let fold_weight = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, fold_weight_bf16, vocab_size, r, fp8_mtp)?;
        let gguf_tokens = g_target.meta.get_str_array("tokenizer.ggml.tokens");
        let shortlist = if use_shortlist {
            if let (LinearWeight::Fp8 { codes: fc, scales: fs }, LinearWeight::Fp8 { codes: uc, scales: us }) =
                (&fold_weight, unembed_w_quant)
            {
                Some(MtpShortlist::build(
                    None,
                    gguf_tokens.as_deref(),
                    ctx,
                    stream,
                    kernels,
                    &mw1_bytes,
                    uc.ptr(),
                    us,
                    fc,
                    fs,
                    &fold_bias,
                    vocab_size,
                    full_cfg.text.unpadded_vocab_size,
                    h,
                    r,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let bs = m.block_size;
        let gamma = bs - 1;
        let active_vocab = if shortlist.is_some() { SHORTLIST_CAP } else { vocab_size };
        let fold_parts = active_vocab.div_ceil(128).max(1);
        let ctx_rows_cap = max_rows.max(bs).max(crate::runner::MAX_SPEC_WIDTH);
        let max_mtp_k = h.max(qd).max(m.intermediate_size);
        let d_temp = alloc_buf(ctx, 16)?;
        d_temp.zero()?;
        let d_rng = alloc_buf(ctx, 16)?;
        d_rng.zero()?;
        let d_base_max_idx = alloc_buf(ctx, bs.max(16) * 4)?;
        d_base_max_idx.zero()?;

        let d_xq = alloc_buf(ctx, (ctx_rows_cap * max_mtp_k).max(4 * 16 * 4608 * 4 + 4096))?;
        d_xq.zero()?;
        let scratch = MtpScratch {
            d_ctx_mix: alloc_buf(ctx, ctx_rows_cap * h * 2)?,
            d_ctx_kv: alloc_buf(ctx, ctx_rows_cap * (2 * kvd) * 2)?,
            d_blk_hidden: alloc_buf(ctx, bs * h * 2)?,
            d_blk_norm: alloc_buf(ctx, bs * h * 2)?,
            d_blk_qkv: alloc_buf(ctx, bs * (qd + 2 * kvd) * 2)?,
            d_blk_q: alloc_buf(ctx, bs * qd * 2)?,
            d_blk_k: alloc_buf(ctx, bs * kvd * 2)?,
            d_blk_v: alloc_buf(ctx, bs * kvd * 2)?,
            d_blk_attn: alloc_buf(ctx, bs * qd * 2)?,
            d_blk_proj: alloc_buf(ctx, bs * h * 2)?,
            d_blk_gate_up: alloc_buf(ctx, bs * (2 * m.intermediate_size) * 2)?,
            d_blk_act: alloc_buf(ctx, bs * m.intermediate_size * 2)?,
            d_final_norm: alloc_buf(ctx, bs * h * 2)?,
            d_gqa_splitk: alloc_buf(ctx, bs * m.num_attention_heads * 32 * 130 * 4)?,
            d_rnn_state: alloc_buf(ctx, r * 2)?,
            d_rnn_state_next: alloc_buf(ctx, r * 2)?,
            d_rnn_in: alloc_buf(ctx, (2 * r + 2 * h) * 2)?,
            d_rnn_proj: alloc_buf(ctx, 3 * r * 2)?,
            d_rnn_ctx: alloc_buf(ctx, bs * 3 * r * 4)?,
            d_latent: alloc_buf(ctx, r * 2)?,
            d_base_logits: alloc_buf(ctx, gamma * active_vocab * 4)?,
            d_base_max_idx,
            d_fold_pvals: alloc_buf(ctx, 2 * fold_parts.max(64) * 4)?,
            d_fold_pidxs: alloc_buf(ctx, fold_parts.max(64) * 4)?,
            d_xq,
            d_xs: alloc_buf(ctx, ctx_rows_cap * (max_mtp_k / 16).max(4) * 8)?,
            d_temp,
            d_rng,
        };

        let fused_markov_rnn = !crate::runner::env_flag("INK_UNFUSED_RNN");
        let cs_prune = crate::runner::env_flag("INK_CS_PRUNE");
        Ok(Some(Self {
            cfg: m.clone(),
            vocab_size,
            unpadded_vocab: full_cfg.text.unpadded_vocab_size,
            softcap: full_cfg.text.final_logit_softcapping,
            fuse_alpha,
            mask_embed,
            norm,
            layers,
            head_dflare_norm,
            markov_w1,
            rnn_proj_w,
            rnn_rec_w,
            rnn_h_proj,
            rnn_f_proj,
            rnn_proj_b,
            fold_weight,
            fold_row_l2: None,
            fold_bias,
            shortlist,
            scratch,
            fused_markov_rnn,
            cs_prune,
        }))
    }

    fn launch<A: KernelArgs>(kernels: &Kernels, stream: &Stream, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut A) -> Result<()> {
        let mut lcfg = LaunchConfig::new(grid, block, stream);
        lcfg.pdl = !matches!(name, "ink2_mtp_gqa_fwd" | "ink2_mtp_rnn_step") && !crate::runner::env_flag("INK_NO_PDL");
        unsafe { kernels.launch(name, &lcfg, args) }
    }

    pub fn note_tokens_async(&mut self, toks: &[u32], weights: &InklingWeights, stream: &Stream, kernels: &Kernels) -> Result<()> {
        let Some(sl) = self.shortlist.as_mut() else {
            return Ok(());
        };
        let Some((uc, us)) = weights.unembed_w.fp8_ptrs() else {
            return Ok(());
        };
        let Some((fc, fs)) = self.fold_weight.fp8_ptrs() else {
            return Ok(());
        };
        sl.note_tokens_async(toks, uc, us, fc, fs, self.fold_bias.ptr(), stream, kernels)
    }

    pub fn reset_shortlist_async(&mut self, stream: &Stream) -> Result<()> {
        if let Some(sl) = self.shortlist.as_mut() {
            sl.reset_async(stream)?;
        }
        Ok(())
    }

    pub(crate) fn can_graph_commit(&self, n_rows: usize) -> bool {
        (1..=8).contains(&n_rows) && self.cfg.sliding_window_size + 16 >= n_rows
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_taps_device_body(
        &self,
        slot: &SingleSlot,
        taps: &[DeviceBuffer],
        n_rows: usize,
        use_pos_ptr: bool,
        mxfp8_scratch: Option<(u64, u64)>,
        stream: &Stream,
        kernels: &Kernels,
    ) -> Result<()> {
        self.commit_taps_device_body_ex(slot, taps, n_rows, if use_pos_ptr { Some(slot.mtp_pos_ptr()) } else { None }, None, mxfp8_scratch, stream, kernels)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_taps_device_body_ex(
        &self,
        slot: &SingleSlot,
        taps: &[DeviceBuffer],
        n_rows: usize,
        pos_ptr_override: Option<u64>,
        emitted_and_last_row_ptrs: Option<(u64, u64)>,
        mxfp8_scratch: Option<(u64, u64)>,
        stream: &Stream,
        kernels: &Kernels,
    ) -> Result<()> {
        self.commit_taps_device_body_skip(
            slot,
            taps,
            n_rows,
            0,
            pos_ptr_override,
            emitted_and_last_row_ptrs,
            mxfp8_scratch,
            stream,
            kernels,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_taps_device_body_skip(
        &self,
        slot: &SingleSlot,
        taps: &[DeviceBuffer],
        n_rows: usize,
        rem_safe_skip: usize,
        pos_ptr_override: Option<u64>,
        emitted_and_last_row_ptrs: Option<(u64, u64)>,
        mxfp8_scratch: Option<(u64, u64)>,
        stream: &Stream,
        kernels: &Kernels,
    ) -> Result<()> {
        self.commit_taps_device_body_impl(
            slot,
            taps,
            n_rows,
            rem_safe_skip,
            pos_ptr_override,
            emitted_and_last_row_ptrs,
            mxfp8_scratch,
            true,
            stream,
            kernels,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_taps_device_body_impl(
        &self,
        slot: &SingleSlot,
        taps: &[DeviceBuffer],
        n_rows: usize,
        rem_safe_skip: usize,
        pos_ptr_override: Option<u64>,
        emitted_and_last_row_ptrs: Option<(u64, u64)>,
        mxfp8_scratch: Option<(u64, u64)>,
        include_head_mix: bool,
        stream: &Stream,
        kernels: &Kernels,
    ) -> Result<()> {
        if n_rows == 0 || slot.mtp_layers.is_empty() {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let kvd = n_kv * hd;
        let n_taps = taps.len();
        let eff_mx_scr = if n_rows <= self.cfg.block_size {
            Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()))
        } else {
            mxfp8_scratch
        };

        let local_win = self.cfg.sliding_window_size + 16;
        for (li, layer) in self.layers.iter().enumerate() {
            let ml = &slot.mtp_layers[li];
            let keep = if layer.is_local && pos_ptr_override.is_none() {
                if rem_safe_skip >= local_win {
                    0
                } else {
                    (local_win - rem_safe_skip).min(n_rows)
                }
            } else if layer.is_local {
                local_win.min(n_rows)
            } else {
                n_rows
            };
            if keep == 0 {
                continue;
            }
            let skip = n_rows - keep;
            debug_assert!(pos_ptr_override.is_none() || skip == 0);
            let row_off = (skip * h * 2) as u64;
            let mut layer_taps = [0u64; 8];
            for (i, t) in taps.iter().enumerate() {
                layer_taps[i] = t.ptr() + row_off;
            }
            let mut mix = Ink2MtpMixArgs {
                taps: layer_taps,
                fuse_alpha: self.fuse_alpha.ptr(),
                norm_w: layer.dflare_norm.ptr(),
                out: self.scratch.d_ctx_mix.ptr(),
                tokens: keep as i32,
                num_taps: n_taps as i32,
                alpha_row: li as i32,
                hidden: h as i32,
                eps: self.cfg.rms_norm_eps,
                _pad: 0,
            };
            Self::launch(kernels, stream, "ink2_mtp_mix_rmsnorm", [keep as u32, 1, 1], [256, 1, 1], &mut mix)?;

            layer.kv_proj_ctx.as_ref().gemm_bf16_ex(
                kernels,
                stream,
                self.scratch.d_ctx_mix.ptr(),
                self.scratch.d_ctx_kv.ptr(),
                keep,
                2 * kvd,
                h,
                eff_mx_scr,
            )?;

            let (q_norm_ptr, ctx_len_val) = if let Some((emitted_ptr, _)) = emitted_and_last_row_ptrs {
                (emitted_ptr, -1i32)
            } else if pos_ptr_override.is_some() {
                (0, 0)
            } else {
                (0, (slot.mtp_len + skip) as i32)
            };
            let mut attn = Ink2MtpAttnArgs {
                q: 0,
                k: self.scratch.d_ctx_kv.ptr(),
                v: 0,
                q_norm: q_norm_ptr,
                k_norm: layer.k_norm_ctx.ptr(),
                ctx_k: ml.k_ptr,
                ctx_v: ml.v_ptr,
                out: 0,
                pos_ptr: pos_ptr_override.unwrap_or(0),
                ctx_len: ctx_len_val,
                bs: keep as i32,
                n_q: self.cfg.num_attention_heads as i32,
                n_kv: n_kv as i32,
                head_dim: hd as i32,
                is_local: i32::from(layer.is_local),
                sliding_window: self.cfg.sliding_window_size as i32,
                cache_is_ring: ml.cache_mode,
                cache_cap: ml.cache_cap as i32,
                rope_theta: self.cfg.rope_theta,
                eps: self.cfg.rms_norm_eps,
                mode: 2,
            };
            Self::launch(kernels, stream, "ink2_mtp_rope1d_qknorm", [keep as u32, n_kv as u32, 1], [128, 1, 1], &mut attn)?;
        }

        if include_head_mix && rem_safe_skip == 0 {
            self.launch_head_mix_only(slot, taps, n_rows, emitted_and_last_row_ptrs, stream, kernels)?;
        }
        Ok(())
    }

    fn launch_head_mix_only(
        &self,
        slot: &SingleSlot,
        taps: &[DeviceBuffer],
        n_rows: usize,
        emitted_and_last_row_ptrs: Option<(u64, u64)>,
        stream: &Stream,
        kernels: &Kernels,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let n_taps = taps.len();
        let mut last_taps = [0u64; 8];
        let head_pad = if let Some((_, last_row_ptr)) = emitted_and_last_row_ptrs {
            for (i, t) in taps.iter().enumerate() {
                last_taps[i] = t.ptr();
            }
            last_taps[7] = last_row_ptr;
            1i32
        } else {
            let last_off = ((n_rows - 1) * h * 2) as u64;
            for (i, t) in taps.iter().enumerate() {
                last_taps[i] = t.ptr() + last_off;
            }
            0i32
        };
        let mut head_mix = Ink2MtpMixArgs {
            taps: last_taps,
            fuse_alpha: self.fuse_alpha.ptr(),
            norm_w: self.head_dflare_norm.ptr(),
            out: slot.d_mtp_f_rnn_ptr,
            tokens: 1,
            num_taps: n_taps as i32,
            alpha_row: self.layers.len() as i32,
            hidden: h as i32,
            eps: self.cfg.rms_norm_eps,
            _pad: head_pad,
        };
        Self::launch(kernels, stream, "ink2_mtp_mix_rmsnorm", [1, 1, 1], [256, 1, 1], &mut head_mix)
    }

        pub(crate) fn commit_taps(
            &self,
            slot: &mut SingleSlot,
            taps: &[DeviceBuffer],
            n_rows: usize,
            mxfp8_scratch: Option<(u64, u64)>,
            stream: &Stream,
            kernels: &Kernels,
        ) -> Result<()> {
            self.commit_taps_prefill(slot, taps, n_rows, 0, mxfp8_scratch, stream, kernels)
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn commit_taps_prefill(
            &self,
            slot: &mut SingleSlot,
            taps: &[DeviceBuffer],
            n_rows: usize,
            rem_safe_skip: usize,
            mxfp8_scratch: Option<(u64, u64)>,
            stream: &Stream,
            kernels: &Kernels,
        ) -> Result<()> {
            if n_rows == 0 || slot.mtp_layers.is_empty() {
                return Ok(());
            }
            self.commit_taps_device_body_skip(slot, taps, n_rows, rem_safe_skip, None, None, mxfp8_scratch, stream, kernels)?;
            slot.mtp_len += n_rows;
            Ok(())
        }

    pub(crate) fn propose_device_body(
        &self,
        slot: &SingleSlot,
        weights: &InklingWeights,
        text_rms_eps: f32,
        stream: &Stream,
        kernels: &Kernels,
    ) -> Result<()> {
        self.propose_device_body_pipelined(slot, weights, text_rms_eps, stream, kernels, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_and_propose_pipelined(
        &self,
        slot: &SingleSlot,
        taps: &[DeviceBuffer],
        n_rows: usize,
        pos_ptr_override: Option<u64>,
        emitted_and_last_row_ptrs: Option<(u64, u64)>,
        runner_mx_scr: Option<(u64, u64)>,
        weights: &InklingWeights,
        text_rms_eps: f32,
        stream: &Stream,
        aux_stream: &Stream,
        ev_fork: &crate::runtime::Event,
        ev_join: &crate::runtime::Event,
        already_forked_aux: bool,
        kernels: &Kernels,
    ) -> Result<()> {
        if !already_forked_aux {
            ev_fork.record(stream)?;
            ev_fork.wait_on(aux_stream)?;
        }
        let aux_mx_scr = if n_rows <= self.cfg.block_size {
            runner_mx_scr
        } else {
            Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()))
        };
        if n_rows > 0 && !slot.mtp_layers.is_empty() {
            // Run `commit_taps` layers 0..2 on `stream` while `aux_stream` runs
            // `head_mix -> rnn_f_proj -> init_block -> l0.in_norm -> l0.qkv_proj -> l0.rope1d` concurrently!
            self.commit_taps_device_body_impl(
                slot,
                taps,
                n_rows,
                0,
                pos_ptr_override,
                emitted_and_last_row_ptrs,
                runner_mx_scr,
                false,
                stream,
                kernels,
            )?;
            self.launch_head_mix_only(slot, taps, n_rows, emitted_and_last_row_ptrs, aux_stream, kernels)?;
        }
        self.propose_device_body_pipelined(
            slot,
            weights,
            text_rms_eps,
            stream,
            kernels,
            Some((aux_stream, ev_fork, ev_join, aux_mx_scr)),
        )
    }

    fn propose_device_body_pipelined(
        &self,
        slot: &SingleSlot,
        weights: &InklingWeights,
        text_rms_eps: f32,
        stream: &Stream,
        kernels: &Kernels,
        aux: Option<(&Stream, &crate::runtime::Event, &crate::runtime::Event, Option<(u64, u64)>)>,
    ) -> Result<()> {
        let bs = self.cfg.block_size;
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let qd = n_q * hd;
        let kvd = n_kv * hd;
        let inter = self.cfg.intermediate_size;
        let r = self.cfg.markov_rank;
        let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
        let factored_rnn = self.fused_markov_rnn
            && self.rnn_rec_w.is_some()
            && self.rnn_h_proj.is_some()
            && self.rnn_f_proj.is_some();

        let (prep_stream, prep_mx_scr) = match aux {
            Some((aux_s, _, _, aux_mx)) => (aux_s, aux_mx),
            None => (stream, mx_scr),
        };
        if aux.is_some() && factored_rnn && !slot.mtp_layers.is_empty() {
            self.rnn_f_proj.as_ref().unwrap().as_ref().gemm_f32_ex(
                kernels,
                prep_stream,
                slot.d_mtp_f_rnn_ptr,
                self.scratch.d_rnn_ctx.ptr(),
                1,
                3 * r,
                h,
                prep_mx_scr,
            )?;
        }

        let mut init_args = Ink2MtpHeadArgs {
            anchor_tok: slot.draft_toks_ptr(),
            embed_w: weights.embed_w.ptr(),
            embed_norm_w: weights.embed_norm_w.ptr(),
            mask_embed: self.mask_embed.ptr(),
            hidden_out: self.scratch.d_blk_hidden.ptr(),
            rnn_state: self.scratch.d_rnn_state.ptr(),
            bs: bs as i32,
            hidden: h as i32,
            rank: r as i32,
            eps: text_rms_eps,
            ..Default::default()
        };
        Self::launch(kernels, prep_stream, "ink2_mtp_init_block", [bs as u32, 1, 1], [256, 1, 1], &mut init_args)?;

        if let Some(first_layer) = self.layers.first() {
            let mut in_rn = Ink2RmsNormArgs {
                x: self.scratch.d_blk_hidden.ptr(),
                weight: first_layer.in_norm.ptr(),
                out: self.scratch.d_blk_norm.ptr(),
                rows: bs as i32,
                dim: h as i32,
                eps: self.cfg.rms_norm_eps,
                input_is_f32: 0,
            };
            Self::launch(kernels, prep_stream, "ink2_rms_norm_bf16", [bs as u32, 1, 1], [256, 1, 1], &mut in_rn)?;
        }

        let eps_bits = self.cfg.rms_norm_eps.to_bits() as i32;
        if self.layers.is_empty() {
            if let Some((aux_s, _, ev_join, _)) = aux {
                ev_join.record(aux_s)?;
                ev_join.wait_on(stream)?;
            }
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let qkv_s = if li == 0 { prep_stream } else { stream };
            let qkv_mx = if li == 0 { prep_mx_scr } else { mx_scr };
            layer.qkv_proj.as_ref().gemm_bf16_ex(kernels, qkv_s, self.scratch.d_blk_norm.ptr(), self.scratch.d_blk_qkv.ptr(), bs, qd + 2 * kvd, h, qkv_mx)?;

            let ml = &slot.mtp_layers[li];
            let mut qk_args = Ink2MtpAttnArgs {
                q: self.scratch.d_blk_q.ptr(),
                k: self.scratch.d_blk_k.ptr(),
                v: self.scratch.d_blk_v.ptr(),
                q_norm: layer.q_norm.ptr(),
                k_norm: layer.k_norm.ptr(),
                ctx_k: ml.k_ptr,
                ctx_v: ml.v_ptr,
                out: self.scratch.d_blk_qkv.ptr(),
                pos_ptr: slot.mtp_pos_ptr(),
                ctx_len: 0,
                bs: bs as i32,
                n_q: n_q as i32,
                n_kv: n_kv as i32,
                head_dim: hd as i32,
                is_local: i32::from(layer.is_local),
                sliding_window: self.cfg.sliding_window_size as i32,
                cache_is_ring: ml.cache_mode,
                cache_cap: ml.cache_cap as i32,
                rope_theta: self.cfg.rope_theta,
                eps: self.cfg.rms_norm_eps,
                mode: 3,
            };
            Self::launch(kernels, qkv_s, "ink2_mtp_rope1d_qknorm", [bs as u32, (n_q + n_kv) as u32, 1], [128, 1, 1], &mut qk_args)?;
            if li == 0 {
                if let Some((aux_s, _, ev_join, _)) = aux {
                    ev_join.record(aux_s)?;
                    ev_join.wait_on(stream)?;
                }
            }

            qk_args.out = self.scratch.d_blk_attn.ptr();
            let use_block_splitk = hd == 128 && n_q == n_kv * 3 && (1..=8).contains(&bs);
            let mtp_splits: u32 = if use_block_splitk {
                16
            } else if hd == 128 && !layer.is_local {
                8
            } else if hd == 128 {
                2
            } else {
                1
            };
            let fast_mtp_attn = crate::runner::env_default_on("LUNATIC_INK_FAST_MTP_ATTN");
            let pipe_mtp_kv = fast_mtp_attn && crate::runner::env_default_on("LUNATIC_INK_OVERLAP_MTP_KV_PIPE");
            qk_args.q_norm = self.scratch.d_gqa_splitk.ptr();
            qk_args.mode = (mtp_splits as i32)
                | if fast_mtp_attn { 0x10000 } else { 0 }
                | if pipe_mtp_kv { 0x20000 } else { 0 };
            if use_block_splitk {
                Self::launch(kernels, stream, "ink2_mtp_gqa_block_splitk", [1, n_kv as u32, mtp_splits], [256, 1, 1], &mut qk_args)?;
            } else {
                Self::launch(kernels, stream, "ink2_mtp_gqa_fwd", [bs as u32, n_q as u32, mtp_splits], [256, 1, 1], &mut qk_args)?;
            }
            if mtp_splits > 1 {
                Self::launch(kernels, stream, "ink2_mtp_gqa_splitk_reduce", [bs as u32, n_q as u32, 1], [128, 1, 1], &mut qk_args)?;
            }

            layer.o_proj.as_ref().gemm_bf16_ex(kernels, stream, self.scratch.d_blk_attn.ptr(), self.scratch.d_blk_proj.ptr(), bs, h, qd, mx_scr)?;
            let mut res_post = Ink2ResidualAddArgs {
                partial_in: self.scratch.d_blk_hidden.ptr(),
                attn_out: self.scratch.d_blk_proj.ptr(),
                mlp_out: layer.post_norm.ptr(),
                partial_out: self.scratch.d_blk_norm.ptr(),
                n_elems: h as i32,
                _pad: eps_bits,
            };
            Self::launch(kernels, stream, "ink2_res_rmsnorm_bf16", [bs as u32, 1, 1], [256, 1, 1], &mut res_post)?;

            layer.gate_up_proj.as_ref().gemm_bf16_ex(kernels, stream, self.scratch.d_blk_norm.ptr(), self.scratch.d_blk_gate_up.ptr(), bs, 2 * inter, h, mx_scr)?;

            let mut swig = Ink2VisElemArgs {
                x: self.scratch.d_blk_gate_up.ptr(),
                y: 0,
                z: 0,
                out: self.scratch.d_blk_act.ptr(),
                rows: bs as i32,
                width: inter as i32,
                ..Default::default()
            };
            let n_bi = (bs * inter) as u32;
            Self::launch(kernels, stream, "ink2_mtp_swiglu", [n_bi.div_ceil(256), 1, 1], [256, 1, 1], &mut swig)?;

            layer.down_proj.as_ref().gemm_bf16_ex(kernels, stream, self.scratch.d_blk_act.ptr(), self.scratch.d_blk_proj.ptr(), bs, h, inter, mx_scr)?;
            let (next_norm_w, next_norm_out) = if let Some(nl) = self.layers.get(li + 1) {
                (nl.in_norm.ptr(), self.scratch.d_blk_norm.ptr())
            } else {
                (self.norm.ptr(), self.scratch.d_final_norm.ptr())
            };
            let mut res_next = Ink2ResidualAddArgs {
                partial_in: self.scratch.d_blk_hidden.ptr(),
                attn_out: self.scratch.d_blk_proj.ptr(),
                mlp_out: next_norm_w,
                partial_out: next_norm_out,
                n_elems: h as i32,
                _pad: eps_bits,
            };
            Self::launch(kernels, stream, "ink2_res_rmsnorm_bf16", [bs as u32, 1, 1], [256, 1, 1], &mut res_next)?;
        }

        if self.layers.is_empty() {
            let mut final_rn = Ink2RmsNormArgs {
                x: self.scratch.d_blk_hidden.ptr(),
                weight: self.norm.ptr(),
                out: self.scratch.d_final_norm.ptr(),
                rows: bs as i32,
                dim: h as i32,
                eps: self.cfg.rms_norm_eps,
                input_is_f32: 0,
            };
            Self::launch(kernels, stream, "ink2_rms_norm_bf16", [bs as u32, 1, 1], [256, 1, 1], &mut final_rn)?;
        }

        let gamma = bs - 1;
        let active_vocab = if self.shortlist.is_some() { SHORTLIST_CAP } else { self.vocab_size };
        let base_unembed = if let Some(sl) = &self.shortlist {
            sl.unembed.as_ref()
        } else {
            weights.unembed_w.as_ref()
        };
        let rnn_in_dim = 2 * r + 2 * h;
        let fold_parts = active_vocab.div_ceil(128).max(1);
        let overlap_h_proj = factored_rnn && aux.is_some();
        if let Some((aux_s, ev_fork, _, aux_mx)) = aux.filter(|_| overlap_h_proj) {
            ev_fork.record(stream)?;
            ev_fork.wait_on(aux_s)?;
            if slot.mtp_layers.is_empty() {
                self.rnn_f_proj.as_ref().unwrap().as_ref().gemm_f32_ex(
                    kernels,
                    aux_s,
                    slot.d_mtp_f_rnn_ptr,
                    self.scratch.d_rnn_ctx.ptr(),
                    1,
                    3 * r,
                    h,
                    aux_mx,
                )?;
            }
            self.rnn_h_proj.as_ref().unwrap().as_ref().gemm_f32_ex(
                kernels,
                aux_s,
                self.scratch.d_final_norm.ptr() + (h * 2) as u64,
                self.scratch.d_rnn_ctx.ptr() + (3 * r * 4) as u64,
                gamma,
                3 * r,
                h,
                aux_mx,
            )?;
        }
        base_unembed.gemm_f32_ex(
            kernels,
            stream,
            self.scratch.d_final_norm.ptr() + (h * 2) as u64,
            self.scratch.d_base_logits.ptr(),
            gamma,
            active_vocab,
            h,
            mx_scr,
        )?;

        let use_cs_prune = self.cs_prune && self.fold_row_l2.is_some() && self.shortlist.is_none();
        if use_cs_prune {
            let mut bm = Ink2MtpFoldSampleArgs {
                base_logits: self.scratch.d_base_logits.ptr(),
                fold_bias: self.fold_bias.ptr(),
                part_idxs: self.scratch.d_base_max_idx.ptr(),
                vocab_size: self.vocab_size as i32,
                unpadded_vocab: self.unpadded_vocab as i32,
                ..Default::default()
            };
            Self::launch(kernels, stream, "ink2_mtp_base_max", [gamma as u32, 1, 1], [256, 1, 1], &mut bm)?;
        }

        if let Some((aux_s, _, ev_join, _)) = aux.filter(|_| overlap_h_proj) {
            ev_join.record(aux_s)?;
            ev_join.wait_on(stream)?;
        } else if factored_rnn {
            self.rnn_f_proj.as_ref().unwrap().as_ref().gemm_f32_ex(
                kernels,
                stream,
                slot.d_mtp_f_rnn_ptr,
                self.scratch.d_rnn_ctx.ptr(),
                1,
                3 * r,
                h,
                mx_scr,
            )?;
            self.rnn_h_proj.as_ref().unwrap().as_ref().gemm_f32_ex(
                kernels,
                stream,
                self.scratch.d_final_norm.ptr() + (h * 2) as u64,
                self.scratch.d_rnn_ctx.ptr() + (3 * r * 4) as u64,
                gamma,
                3 * r,
                h,
                mx_scr,
            )?;
        }
        for s in 1..bs {
            let step_idx = s - 1;
            let h_norm_ptr = self.scratch.d_final_norm.ptr() + (s * h * 2) as u64;
            if self.fused_markov_rnn {
                let (st_in, st_out) = if step_idx % 2 == 0 {
                    (self.scratch.d_rnn_state.ptr(), self.scratch.d_rnn_state_next.ptr())
                } else {
                    (self.scratch.d_rnn_state_next.ptr(), self.scratch.d_rnn_state.ptr())
                };
                let (eff_h, eff_f, eff_w, eff_pad, eff_smem) = if factored_rnn {
                    (
                        self.scratch.d_rnn_ctx.ptr() + (s * 3 * r * 4) as u64,
                        self.scratch.d_rnn_ctx.ptr(),
                        self.rnn_rec_w.as_ref().unwrap().ptr(),
                        1i32,
                        (2 * r * 2) as u32,
                    )
                } else {
                    (
                        h_norm_ptr,
                        slot.d_mtp_f_rnn_ptr,
                        self.rnn_proj_w.ptr(),
                        0i32,
                        (rnn_in_dim * 2) as u32,
                    )
                };
                let mut fused = Ink2MtpRnnFusedArgs {
                    state_in: st_in,
                    state_out: st_out,
                    prev_tok: slot.draft_toks_ptr() + ((s - 1) * 4) as u64,
                    markov_w1: self.markov_w1.ptr(),
                    h_norm: eff_h,
                    f_rnn: eff_f,
                    rnn_proj_w: eff_w,
                    rnn_bias: self.rnn_proj_b.ptr(),
                    latent_out: self.scratch.d_latent.ptr(),
                    rank: r as i32,
                    hidden: h as i32,
                    batch_pack: 0,
                    _pad: eff_pad,
                };
                let lcfg = LaunchConfig {
                    grid: [(r as u32).div_ceil(8), 1, 1],
                    block: [256, 1, 1],
                    smem: eff_smem,
                    cluster: None,
                    pdl: !crate::runner::env_flag("INK_NO_PDL"),
                    stream,
                };
                unsafe { kernels.launch("ink2_mtp_rnn_fused_step", &lcfg, &mut fused)? };
            } else {
                let mut pack = Ink2MtpRnnArgs {
                    state: self.scratch.d_rnn_state.ptr(),
                    prev_tok: slot.draft_toks_ptr() + ((s - 1) * 4) as u64,
                    markov_w1: self.markov_w1.ptr(),
                    h_norm: h_norm_ptr,
                    f_rnn: slot.d_mtp_f_rnn_ptr,
                    rnn_in_out: self.scratch.d_rnn_in.ptr(),
                    rnn_bias: self.rnn_proj_b.ptr(),
                    latent_out: self.scratch.d_latent.ptr(),
                    rank: r as i32,
                    hidden: h as i32,
                    mode: 0,
                    _pad: 0,
                };
                Self::launch(kernels, stream, "ink2_mtp_rnn_step", [(rnn_in_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut pack)?;
                launch_bf16_linear(kernels, stream, self.scratch.d_rnn_in.ptr(), self.rnn_proj_w.ptr(), self.scratch.d_rnn_proj.ptr(), 1, 3 * r, rnn_in_dim)?;
                let mut gates = Ink2MtpRnnArgs {
                    state: self.scratch.d_rnn_state.ptr(),
                    rnn_in_out: self.scratch.d_rnn_proj.ptr(),
                    rnn_bias: self.rnn_proj_b.ptr(),
                    latent_out: self.scratch.d_latent.ptr(),
                    rank: r as i32,
                    hidden: h as i32,
                    mode: 1,
                    ..Default::default()
                };
                Self::launch(kernels, stream, "ink2_mtp_rnn_step", [(r as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut gates)?;
            }

            let step_base_ptr = self.scratch.d_base_logits.ptr() + (step_idx * active_vocab * 4) as u64;
            let mut fsa = Ink2MtpFoldSampleArgs {
                latent: self.scratch.d_latent.ptr(),
                fold_weight: 0,
                fold_bias: self.shortlist.as_ref().map_or(self.fold_bias.ptr(), |sl| sl.fold_bias.ptr()),
                base_logits: step_base_ptr,
                out_logits: 0,
                part_vals: self.scratch.d_fold_pvals.ptr(),
                part_idxs: self.scratch.d_fold_pidxs.ptr(),
                out_tok: slot.draft_toks_ptr() + (s * 4) as u64,
                temp_ptr: self.scratch.d_temp.ptr(),
                rng_ptr: self.scratch.d_rng.ptr(),
                vocab_size: active_vocab as i32,
                unpadded_vocab: self.unpadded_vocab as i32,
                rank: r as i32,
                step_idx: step_idx as i32,
                num_parts: fold_parts as i32,
                write_logits: 0,
                softcap: self.softcap,
                _pad: 1, // emit confidence exp_sum into part_vals[num_parts..]
            };
            if let Some(sl) = &self.shortlist {
                let mut fp8_args = Ink2MtpFoldFp8Args {
                    latent: fsa.latent,
                    fold_weight: sl.fold_codes.ptr(),
                    fold_scale: sl.fold_scales.ptr(),
                    fold_bias: fsa.fold_bias,
                    base_logits: fsa.base_logits,
                    out_logits: 0,
                    part_vals: fsa.part_vals,
                    part_idxs: fsa.part_idxs,
                    out_tok: fsa.out_tok,
                    temp_ptr: fsa.temp_ptr,
                    rng_ptr: sl.d_ids.ptr(),
                    vocab_size: fsa.vocab_size,
                    unpadded_vocab: fsa.unpadded_vocab,
                    rank: fsa.rank,
                    step_idx: fsa.step_idx,
                    num_parts: fsa.num_parts,
                    write_logits: 0,
                    softcap: fsa.softcap,
                    _pad: 1 | 4, // emit confidence + shortlist ID remap!
                };
                Self::launch(kernels, stream, "ink2_mtp_fold_stage1_fp8", [fold_parts as u32, 1, 1], [256, 1, 1], &mut fp8_args)?;
            } else {
                match &self.fold_weight {
                    LinearWeight::Bf16(fw) => {
                        fsa.fold_weight = fw.ptr();
                        Self::launch(kernels, stream, "ink2_mtp_fold_stage1", [fold_parts as u32, 1, 1], [256, 1, 1], &mut fsa)?;
                    }
                    LinearWeight::Fp8 { codes, scales } | LinearWeight::Mxfp8 { codes, scales } => {
                        let mut fp8_args = Ink2MtpFoldFp8Args {
                            latent: fsa.latent,
                            fold_weight: codes.ptr(),
                            fold_scale: scales.ptr(),
                            fold_bias: fsa.fold_bias,
                            base_logits: fsa.base_logits,
                            out_logits: self.fold_row_l2.as_ref().map_or(0, DeviceBuffer::ptr),
                            part_vals: fsa.part_vals,
                            part_idxs: fsa.part_idxs,
                            out_tok: fsa.out_tok,
                            temp_ptr: fsa.temp_ptr,
                            rng_ptr: if use_cs_prune { self.scratch.d_base_max_idx.ptr() } else { fsa.rng_ptr },
                            vocab_size: fsa.vocab_size,
                            unpadded_vocab: fsa.unpadded_vocab,
                            rank: fsa.rank,
                            step_idx: fsa.step_idx,
                            num_parts: fsa.num_parts,
                            write_logits: 0,
                            softcap: fsa.softcap,
                            _pad: if use_cs_prune { 3 } else { 1 },
                        };
                        Self::launch(kernels, stream, "ink2_mtp_fold_stage1_fp8", [fold_parts as u32, 1, 1], [256, 1, 1], &mut fp8_args)?;
                    }
                }
            }
            let mut fsa2 = fsa;
            fsa2.fold_bias = slot.draft_confs_ptr(bs) + (step_idx * 4) as u64;
            fsa2._pad = 0;
            Self::launch(kernels, stream, "ink2_mtp_fold_stage2", [1, 1, 1], [256, 1, 1], &mut fsa2)?;
        }
        Ok(())
    }



    pub fn perturb_for_test(&mut self, ctx: &Context, favored: &[u32]) -> Result<()> {
        ctx.bind()?;
        let mut bias_bytes = Vec::with_capacity(self.vocab_size * 2);
        for v in 0..self.vocab_size {
            let cnt = favored.iter().filter(|&&x| x == v as u32).count();
            let delta = if cnt > 0 {
                8.0_f32 + (cnt as f32) * 6.0_f32
            } else {
                -8.0_f32
            };
            bias_bytes.extend_from_slice(&bf16::from_f32(delta).to_bits().to_le_bytes());
        }
        self.fold_bias.write(0, &bias_bytes)
    }
}
