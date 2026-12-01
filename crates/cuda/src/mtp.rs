//! Single-slot 3-layer DSpark (`block_size = 8`, `gamma = 7`, `rnn_hidden`) CUDA speculative drafter.

use crate::config::{Inkling2Config, Inkling2MtpConfig};
use crate::cublas::Blas;
use crate::params::*;
use crate::runner::{try_capture_graph, SingleSlot};
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Stream};
use crate::safetensors::{Dtype, Safetensors};
use crate::weights::{InklingWeights, LinearWeight};
use anyhow::Result;
use half::bf16;
use std::path::Path;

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
    pub d_latent: DeviceBuffer,
    pub d_base_logits: DeviceBuffer,
    pub d_fold_pvals: DeviceBuffer,
    pub d_fold_pidxs: DeviceBuffer,
    pub d_temp: DeviceBuffer,
    pub d_rng: DeviceBuffer,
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
    pub rnn_proj_b: DeviceBuffer,
    pub fold_weight: LinearWeight,
    pub fold_bias: DeviceBuffer,
    pub scratch: MtpScratch,
    pub fused_markov_rnn: bool,
}

impl MtpCuda {
    #[allow(clippy::too_many_arguments)]
    pub fn load_optional(
        ckpt_dir: &Path,
        ctx: &Context,
        stream: &Stream,
        blas: &Blas,
        kernels: &Kernels,
        full_cfg: &Inkling2Config,
        unembed_w_bf16: &DeviceBuffer,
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
        let markov_w1 = upload_bf16(ctx, &st, "markov_head.markov_w1.weight", &[vocab_size, r])?;
        let rnn_proj_w = upload_bf16(ctx, &st, "markov_head.rnn_proj.weight", &[3 * r, 2 * r + 2 * h])?;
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
        blas.gemm_bf16_to_bf16(unembed_w_bf16.ptr(), d_hw_t.ptr(), fold_weight_bf16.ptr(), vocab_size, r, h)?;
        blas.gemm_bf16_to_bf16(unembed_w_bf16.ptr(), d_hb.ptr(), fold_bias.ptr(), vocab_size, 1, h)?;
        stream.synchronize()?;

        let fold_weight = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, fold_weight_bf16, vocab_size, r, fp8_mtp)?;

        let bs = m.block_size;
        let gamma = bs - 1;
        let fold_parts = vocab_size.div_ceil(128).max(1);
        let ctx_rows_cap = max_rows.max(bs);
        let d_temp = alloc_buf(ctx, 16)?;
        d_temp.zero()?;
        let d_rng = alloc_buf(ctx, 16)?;
        d_rng.zero()?;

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
            d_latent: alloc_buf(ctx, r * 2)?,
            d_base_logits: alloc_buf(ctx, gamma * vocab_size * 4)?,
            d_fold_pvals: alloc_buf(ctx, fold_parts.max(64) * 4)?,
            d_fold_pidxs: alloc_buf(ctx, fold_parts.max(64) * 4)?,
            d_temp,
            d_rng,
        };

        let fused_markov_rnn = !crate::runner::env_flag("INK_UNFUSED_RNN");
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
            rnn_proj_b,
            fold_weight,
            fold_bias,
            scratch,
            fused_markov_rnn,
        }))
    }

    fn launch<A: KernelArgs>(kernels: &Kernels, stream: &Stream, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut A) -> Result<()> {
        unsafe { kernels.launch(name, &LaunchConfig::new(grid, block, stream), args) }
    }

    pub(crate) fn commit_taps(
        &self,
        slot: &mut SingleSlot,
        taps: &[DeviceBuffer],
        n_rows: usize,
        stream: &Stream,
        blas: &Blas,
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

        for (li, layer) in self.layers.iter().enumerate() {
            let ml = &slot.mtp_layers[li];
            let keep = if layer.is_local {
                (self.cfg.sliding_window_size + 16).min(n_rows)
            } else {
                n_rows
            };
            let skip = n_rows - keep;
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

            layer.kv_proj_ctx.gemm_bf16(blas, kernels, stream, self.scratch.d_ctx_mix.ptr(), self.scratch.d_ctx_kv.ptr(), keep, 2 * kvd, h)?;

            let mut attn = Ink2MtpAttnArgs {
                q: 0,
                k: self.scratch.d_ctx_kv.ptr(),
                v: 0,
                q_norm: 0,
                k_norm: layer.k_norm_ctx.ptr(),
                ctx_k: ml.k_ptr,
                ctx_v: ml.v_ptr,
                out: 0,
                pos_ptr: 0,
                ctx_len: (slot.mtp_len + skip) as i32,
                bs: keep as i32,
                n_q: self.cfg.num_attention_heads as i32,
                n_kv: n_kv as i32,
                head_dim: hd as i32,
                is_local: i32::from(layer.is_local),
                sliding_window: self.cfg.sliding_window_size as i32,
                cache_is_ring: i32::from(ml.cache_is_ring),
                cache_cap: ml.cache_cap as i32,
                rope_theta: self.cfg.rope_theta,
                eps: self.cfg.rms_norm_eps,
                mode: 2,
            };
            Self::launch(kernels, stream, "ink2_mtp_rope1d_qknorm", [keep as u32, n_kv as u32, 1], [128, 1, 1], &mut attn)?;
        }

        let last_off = ((n_rows - 1) * h * 2) as u64;
        let mut last_taps = [0u64; 8];
        for (i, t) in taps.iter().enumerate() {
            last_taps[i] = t.ptr() + last_off;
        }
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
            _pad: 0,
        };
        Self::launch(kernels, stream, "ink2_mtp_mix_rmsnorm", [1, 1, 1], [256, 1, 1], &mut head_mix)?;
        slot.mtp_len += n_rows;
        Ok(())
    }

    fn propose_device_body(
        &self,
        slot: &SingleSlot,
        weights: &InklingWeights,
        text_rms_eps: f32,
        stream: &Stream,
        blas: &Blas,
        kernels: &Kernels,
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

        let mut init_args = Ink2MtpHeadArgs {
            anchor_tok: slot.d_draft_toks.ptr(),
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
        Self::launch(kernels, stream, "ink2_mtp_init_block", [bs as u32, 1, 1], [256, 1, 1], &mut init_args)?;

        for (li, layer) in self.layers.iter().enumerate() {
            let mut in_rn = Ink2RmsNormArgs {
                x: self.scratch.d_blk_hidden.ptr(),
                weight: layer.in_norm.ptr(),
                out: self.scratch.d_blk_norm.ptr(),
                rows: bs as i32,
                dim: h as i32,
                eps: self.cfg.rms_norm_eps,
                input_is_f32: 0,
            };
            Self::launch(kernels, stream, "ink2_rms_norm_bf16", [bs as u32, 1, 1], [256, 1, 1], &mut in_rn)?;

            layer.qkv_proj.gemm_bf16(blas, kernels, stream, self.scratch.d_blk_norm.ptr(), self.scratch.d_blk_qkv.ptr(), bs, qd + 2 * kvd, h)?;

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
                pos_ptr: slot.d_mtp_pos.ptr(),
                ctx_len: 0,
                bs: bs as i32,
                n_q: n_q as i32,
                n_kv: n_kv as i32,
                head_dim: hd as i32,
                is_local: i32::from(layer.is_local),
                sliding_window: self.cfg.sliding_window_size as i32,
                cache_is_ring: i32::from(ml.cache_is_ring),
                cache_cap: ml.cache_cap as i32,
                rope_theta: self.cfg.rope_theta,
                eps: self.cfg.rms_norm_eps,
                mode: 3,
            };
            Self::launch(kernels, stream, "ink2_mtp_rope1d_qknorm", [bs as u32, (n_q + n_kv) as u32, 1], [128, 1, 1], &mut qk_args)?;

            qk_args.out = self.scratch.d_blk_attn.ptr();
            let use_block_splitk = hd == 128 && n_q == n_kv * 3 && (1..=8).contains(&bs);
            let mtp_splits: u32 = if use_block_splitk {
                if !layer.is_local { 32 } else { 4 }
            } else if hd == 128 && !layer.is_local {
                8
            } else if hd == 128 {
                2
            } else {
                1
            };
            qk_args.q_norm = self.scratch.d_gqa_splitk.ptr();
            qk_args.mode = mtp_splits as i32;
            if use_block_splitk {
                Self::launch(kernels, stream, "ink2_mtp_gqa_block_splitk", [1, n_kv as u32, mtp_splits], [256, 1, 1], &mut qk_args)?;
            } else {
                Self::launch(kernels, stream, "ink2_mtp_gqa_fwd", [bs as u32, n_q as u32, mtp_splits], [256, 1, 1], &mut qk_args)?;
            }
            if mtp_splits > 1 {
                Self::launch(kernels, stream, "ink2_mtp_gqa_splitk_reduce", [bs as u32, n_q as u32, 1], [128, 1, 1], &mut qk_args)?;
            }

            layer.o_proj.gemm_bf16(blas, kernels, stream, self.scratch.d_blk_attn.ptr(), self.scratch.d_blk_proj.ptr(), bs, h, qd)?;
            let n_bh = (bs * h) as i32;
            let mut res1 = Ink2ResidualAddArgs {
                partial_in: self.scratch.d_blk_hidden.ptr(),
                attn_out: self.scratch.d_blk_proj.ptr(),
                mlp_out: 0,
                partial_out: self.scratch.d_blk_hidden.ptr(),
                n_elems: n_bh,
                _pad: 0,
            };
            Self::launch(kernels, stream, "ink2_residual_add_bf16", [(n_bh as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut res1)?;

            let mut post_rn = Ink2RmsNormArgs {
                x: self.scratch.d_blk_hidden.ptr(),
                weight: layer.post_norm.ptr(),
                out: self.scratch.d_blk_norm.ptr(),
                rows: bs as i32,
                dim: h as i32,
                eps: self.cfg.rms_norm_eps,
                input_is_f32: 0,
            };
            Self::launch(kernels, stream, "ink2_rms_norm_bf16", [bs as u32, 1, 1], [256, 1, 1], &mut post_rn)?;

            layer.gate_up_proj.gemm_bf16(blas, kernels, stream, self.scratch.d_blk_norm.ptr(), self.scratch.d_blk_gate_up.ptr(), bs, 2 * inter, h)?;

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

            layer.down_proj.gemm_bf16(blas, kernels, stream, self.scratch.d_blk_act.ptr(), self.scratch.d_blk_proj.ptr(), bs, h, inter)?;
            let mut res2 = Ink2ResidualAddArgs {
                partial_in: self.scratch.d_blk_hidden.ptr(),
                attn_out: self.scratch.d_blk_proj.ptr(),
                mlp_out: 0,
                partial_out: self.scratch.d_blk_hidden.ptr(),
                n_elems: n_bh,
                _pad: 0,
            };
            Self::launch(kernels, stream, "ink2_residual_add_bf16", [(n_bh as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut res2)?;
        }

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

        let gamma = bs - 1;
        weights.unembed_w.gemm_f32(
            blas,
            kernels,
            stream,
            self.scratch.d_final_norm.ptr() + (h * 2) as u64,
            self.scratch.d_base_logits.ptr(),
            gamma,
            self.vocab_size,
            h,
        )?;

        let rnn_in_dim = 2 * r + 2 * h;
        let fold_parts = self.vocab_size.div_ceil(128).max(1);
        for s in 1..bs {
            let step_idx = s - 1;
            let h_norm_ptr = self.scratch.d_final_norm.ptr() + (s * h * 2) as u64;
            if self.fused_markov_rnn {
                let (st_in, st_out) = if step_idx % 2 == 0 {
                    (self.scratch.d_rnn_state.ptr(), self.scratch.d_rnn_state_next.ptr())
                } else {
                    (self.scratch.d_rnn_state_next.ptr(), self.scratch.d_rnn_state.ptr())
                };
                let mut fused = Ink2MtpRnnFusedArgs {
                    state_in: st_in,
                    state_out: st_out,
                    prev_tok: slot.d_draft_toks.ptr() + ((s - 1) * 4) as u64,
                    markov_w1: self.markov_w1.ptr(),
                    h_norm: h_norm_ptr,
                    f_rnn: slot.d_mtp_f_rnn_ptr,
                    rnn_proj_w: self.rnn_proj_w.ptr(),
                    rnn_bias: self.rnn_proj_b.ptr(),
                    latent_out: self.scratch.d_latent.ptr(),
                    rank: r as i32,
                    hidden: h as i32,
                    batch_pack: 0,
                    _pad: 0,
                };
                let lcfg = LaunchConfig {
                    grid: [(r as u32).div_ceil(8), 1, 1],
                    block: [256, 1, 1],
                    smem: (rnn_in_dim * 2) as u32,
                    cluster: None,
                    pdl: false,
                    stream,
                };
                unsafe { kernels.launch("ink2_mtp_rnn_fused_step", &lcfg, &mut fused)? };
            } else {
                let mut pack = Ink2MtpRnnArgs {
                    state: self.scratch.d_rnn_state.ptr(),
                    prev_tok: slot.d_draft_toks.ptr() + ((s - 1) * 4) as u64,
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
                blas.gemm_bf16_to_bf16(self.scratch.d_rnn_in.ptr(), self.rnn_proj_w.ptr(), self.scratch.d_rnn_proj.ptr(), 1, 3 * r, rnn_in_dim)?;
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

            let step_base_ptr = self.scratch.d_base_logits.ptr() + (step_idx * self.vocab_size * 4) as u64;
            let mut fsa = Ink2MtpFoldSampleArgs {
                latent: self.scratch.d_latent.ptr(),
                fold_weight: 0,
                fold_bias: self.fold_bias.ptr(),
                base_logits: step_base_ptr,
                out_logits: 0,
                part_vals: self.scratch.d_fold_pvals.ptr(),
                part_idxs: self.scratch.d_fold_pidxs.ptr(),
                out_tok: slot.d_draft_toks.ptr() + (s * 4) as u64,
                temp_ptr: self.scratch.d_temp.ptr(),
                rng_ptr: self.scratch.d_rng.ptr(),
                vocab_size: self.vocab_size as i32,
                unpadded_vocab: self.unpadded_vocab as i32,
                rank: r as i32,
                step_idx: step_idx as i32,
                num_parts: fold_parts as i32,
                write_logits: 0,
                softcap: self.softcap,
                _pad: 0,
            };
            match &self.fold_weight {
                LinearWeight::Bf16(fw) => {
                    fsa.fold_weight = fw.ptr();
                    Self::launch(kernels, stream, "ink2_mtp_fold_stage1", [fold_parts as u32, 1, 1], [256, 1, 1], &mut fsa)?;
                }
                LinearWeight::Fp8 { codes, scales } => {
                    let mut fp8_args = Ink2MtpFoldFp8Args {
                        latent: fsa.latent,
                        fold_weight: codes.ptr(),
                        fold_scale: scales.ptr(),
                        fold_bias: fsa.fold_bias,
                        base_logits: fsa.base_logits,
                        out_logits: 0,
                        part_vals: fsa.part_vals,
                        part_idxs: fsa.part_idxs,
                        out_tok: fsa.out_tok,
                        temp_ptr: fsa.temp_ptr,
                        rng_ptr: fsa.rng_ptr,
                        vocab_size: fsa.vocab_size,
                        unpadded_vocab: fsa.unpadded_vocab,
                        rank: fsa.rank,
                        step_idx: fsa.step_idx,
                        num_parts: fsa.num_parts,
                        write_logits: 0,
                        softcap: fsa.softcap,
                        _pad: 0,
                    };
                    Self::launch(kernels, stream, "ink2_mtp_fold_stage1_fp8", [fold_parts as u32, 1, 1], [256, 1, 1], &mut fp8_args)?;
                }
            }
            Self::launch(kernels, stream, "ink2_mtp_fold_stage2", [1, 1, 1], [256, 1, 1], &mut fsa)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_bs8_async(
        &self,
        slot: &mut SingleSlot,
        anchor_tok: u32,
        weights: &InklingWeights,
        text_rms_eps: f32,
        stream: &Stream,
        blas: &Blas,
        kernels: &Kernels,
    ) -> Result<()> {
        let anchor_i32 = anchor_tok as i32;
        let mtp_pos_i32 = slot.mtp_len as i32;
        slot.d_draft_toks.write_async(0, &anchor_i32.to_le_bytes(), stream)?;
        slot.d_mtp_pos.write_async(0, &mtp_pos_i32.to_le_bytes(), stream)?;

        if let Some(exec) = slot.graph_mtp_draft.as_ref() {
            exec.launch(stream)?;
        } else if !slot.draft_warmed {
            self.propose_device_body(slot, weights, text_rms_eps, stream, blas, kernels)?;
            slot.draft_warmed = true;
        } else {
            slot.graph_mtp_draft = try_capture_graph(stream, || {
                self.propose_device_body(slot, weights, text_rms_eps, stream, blas, kernels)
            })?;
        }
        Ok(())
    }

    pub fn perturb_for_test(&mut self, ctx: &Context, favored: &[u32]) -> Result<()> {
        ctx.bind()?;
        let mut bias_bytes = Vec::with_capacity(self.vocab_size * 2);
        for v in 0..self.vocab_size {
            let delta = if favored.contains(&(v as u32)) { 18.0_f32 } else { -4.0_f32 };
            bias_bytes.extend_from_slice(&bf16::from_f32(delta).to_bits().to_le_bytes());
        }
        self.fold_bias.write(0, &bias_bytes)
    }
}
