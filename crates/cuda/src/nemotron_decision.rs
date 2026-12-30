//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a` Blackwell) forward-pass engine for
//! **NVIDIA Nemotron 3.5 Decision 8B** (`mistral3` bidirectional Ministral-3 decision encoder).
//!
//! Features:
//! - Full 23-format `.qsc` quantized `QscLinear` projections (`284 TOPS` `IMMA32` / `HMMA`)
//! - Exact YaRN Normal RoPE + Llama-4 per-position query temperature scaling (`nd_rope_qk_f16`)
//! - Bidirectional Multi-Segment Tensor-Core FlashAttention-2 (`nd_seg_fa_hmma_d128`, `BQ=64, BK=32, D=128`)
//! - Fused `fl_res_add_rmsnorm_q8` + `fl_swiglu_q8` + `nd_f32_to_bf16_q8` + `nd_gather_rmsnorm_f32`
//! - Label-only readout dot product (`read_decision_output_rows`, zero full-vocab projection!)

use anyhow::{ensure, Context as _, Result};
use gguf::Gguf;
use model::nemotron_decision::{
    read_decision_output_rows, yarn_inv_freqs, DecisionSegment, NemotronDecisionConfig,
};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::time::Instant;

use crate::cohere_asr::{alloc_buf, resolve_asr_device, upload_f32_buf};
use crate::params::{AsrOpArgs, FlintElemArgs, FlintMoeArgs};
use crate::qsc_cuda::QscLinear;
use crate::runtime::{Context, Device, DeviceBuffer, Kernels, LaunchConfig, MemBuffer, Sm, Stream};

fn dequant_gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let raw = g.tensor_bytes(name)?;
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let scale = model::flint::read_weight_scale_scalar(g, name)?;
    let mut out = vec![0u16; rows * cols];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        for (ti, dst_chunk) in out.chunks_mut(chunk * cols).enumerate() {
            let r0 = ti * chunk;
            let r_cnt = dst_chunk.len() / cols;
            s.spawn(move || {
                let mut f32_row = vec![0.0f32; cols];
                for i in 0..r_cnt {
                    let r = r0 + i;
                    dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut f32_row);
                    let dst = &mut dst_chunk[i * cols..(i + 1) * cols];
                    if scale != 1.0 {
                        for j in 0..cols {
                            dst[j] = half::bf16::from_f32(f32_row[j] * scale).to_bits();
                        }
                    } else {
                        for j in 0..cols {
                            dst[j] = half::bf16::from_f32(f32_row[j]).to_bits();
                        }
                    }
                }
            });
        }
    });
    Ok(bytemuck::cast_slice(&out).to_vec())
}

fn upload_qsc_full(ctx: &Context, g: &Gguf, sc: &Sidecar, name: &str) -> Result<QscLinear> {
    let sc_f32 = model::flint::read_weight_scale_scalar(g, name)?;
    let opt = if (sc_f32 - 1.0).abs() > 1e-7 { Some(sc_f32) } else { None };
    QscLinear::upload_full(ctx, sc, name, opt, true)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    let scale = model::flint::read_weight_scale_scalar(g, name)?;
    if scale != 1.0 {
        for v in &mut out {
            *v *= scale;
        }
    }
    Ok(out)
}

fn upload_f32_dev(ctx: &Context, data: &[f32]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, (data.len() * 4).max(16))?;
    if !data.is_empty() {
        b.write(0, bytemuck::cast_slice(data))?;
    }
    Ok(b)
}

struct NdLayerCuda {
    attn_norm: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    w_q: QscLinear,
    w_k: QscLinear,
    w_v: QscLinear,
    w_o: QscLinear,
    w_gate: QscLinear,
    w_up: QscLinear,
    w_down: QscLinear,
}

struct NdScratch {
    cap_tok: usize,
    cap_segs: usize,
    cap_readout: usize,
    d_tokens: DeviceBuffer,
    d_pos_and_inv: DeviceBuffer, // [cap_tok u32 (aligned 256) | half_rot f32]
    inv_freq_byte_off: usize,
    d_segs: DeviceBuffer,
    d_readout_pos: DeviceBuffer,
    d_readout_out: DeviceBuffer,
    d_h: DeviceBuffer,
    d_sub: DeviceBuffer,
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    d_q_f32: DeviceBuffer,
    d_k_f32: DeviceBuffer,
    d_v_f32: DeviceBuffer,
    d_q_f16: DeviceBuffer,
    d_k_f16: DeviceBuffer,
    d_v_f16: DeviceBuffer,
    d_attn_f32: DeviceBuffer,
    d_gate_f32: DeviceBuffer,
    d_up_f32: DeviceBuffer,
    d_sw_bf16: DeviceBuffer,
    d_sw_q8: DeviceBuffer,
    d_sw_ds: DeviceBuffer,
    d_splitk: DeviceBuffer,
}

impl NdScratch {
    fn alloc(
        ctx: &Context,
        cfg: &NemotronDecisionConfig,
        inv_freqs: &[f32],
        cap_tok: usize,
        cap_segs: usize,
        cap_readout: usize,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let qd = cfg.q_dim() as usize;
        let kvd = cfg.kv_dim() as usize;
        let ff = cfg.n_ff as usize;
        let a = |bytes: usize| DeviceBuffer::alloc(ctx, bytes.max(64).next_multiple_of(256));

        let inv_freq_byte_off = (cap_tok * 4).next_multiple_of(256);
        let d_pos_and_inv = a(inv_freq_byte_off + inv_freqs.len() * 4)?;
        if !inv_freqs.is_empty() {
            d_pos_and_inv.write(inv_freq_byte_off, bytemuck::cast_slice(inv_freqs))?;
        }

        let max_q8_dim = e.max(qd);
        Ok(Self {
            cap_tok,
            cap_segs,
            cap_readout,
            d_tokens: a(cap_tok * 4)?,
            d_pos_and_inv,
            inv_freq_byte_off,
            d_segs: a(cap_segs * 32)?,
            d_readout_pos: a(cap_readout * 4)?,
            d_readout_out: a(cap_readout * e * 4)?,
            d_h: a(cap_tok * e * 4)?,
            d_sub: a(cap_tok * e * 4)?,
            d_xn_bf16: a(cap_tok * max_q8_dim * 2)?,
            d_xn_q8: a(cap_tok * max_q8_dim)?,
            d_xn_ds: a(cap_tok * (max_q8_dim / 16) * 8)?,
            d_q_f32: a(cap_tok * qd * 4)?,
            d_k_f32: a(cap_tok * kvd * 4)?,
            d_v_f32: a(cap_tok * kvd * 4)?,
            d_q_f16: a(cap_tok * qd * 2)?,
            d_k_f16: a(cap_tok * kvd * 2)?,
            d_v_f16: a(cap_tok * kvd * 2)?,
            d_attn_f32: a(cap_tok * qd * 4)?,
            d_gate_f32: a(cap_tok * ff * 4)?,
            d_up_f32: a(cap_tok * ff * 4)?,
            d_sw_bf16: a(cap_tok * ff * 2)?,
            d_sw_q8: a(cap_tok * ff)?,
            d_sw_ds: a(cap_tok * (ff / 16) * 8)?,
            d_splitk: a(cap_tok * (e.max(qd) * 8).max(ff * 2) * 4)?,
        })
    }
}

pub struct NemotronDecisionCuda {
    pub cfg: NemotronDecisionConfig,
    pub device_name: String,
    pub label_token_ids: Vec<u32>,
    pub label_weights_f32: Vec<f32>,

    ctx: Context,
    stream: Stream,
    kernels: Kernels,
    embed_w: MemBuffer,
    out_norm: DeviceBuffer,
    layers: Vec<NdLayerCuda>,
    inv_freqs: Vec<f32>,
    yarn_attn_factor: f32,
    scratch: NdScratch,
    _keep: Vec<DeviceBuffer>,
}

impl NemotronDecisionCuda {
    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        label_token_ids: Vec<u32>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let device_name = dev.name()?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let vram_baseline_free = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let cfg = NemotronDecisionConfig::from_gguf(g)?;
        ensure!(
            cfg.head_dim == 128,
            "NemotronDecisionCuda currently expects head_dim == 128, got {}",
            cfg.head_dim
        );
        ensure!(cfg.n_embd % 32 == 0 && cfg.n_ff % 32 == 0, "n_embd and n_ff must be multiples of 32");

        let label_weights_f32 = read_decision_output_rows(g, &cfg, &label_token_ids)?;
        let (inv_freqs, yarn_attn_factor) = yarn_inv_freqs(&cfg);

        // Embedding table in VRAM if roomy, otherwise portable host-mapped pinned RAM
        let emb_bf = dequant_gguf_2d_bf16(g, "token_embd.weight")?;
        let embed_w = MemBuffer::upload_host_mapped_or_device(&ctx, &emb_bf)?;
        let out_norm = upload_f32_dev(&ctx, &dequant_gguf_f32(g, "output_norm.weight")?)?;

        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            layers.push(NdLayerCuda {
                attn_norm: upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?,
                ffn_norm: upload_f32_dev(&ctx, &dequant_gguf_f32(g, &pfx("ffn_norm.weight"))?)?,
                w_q: upload_qsc_full(&ctx, g, sc, &pfx("attn_q.weight"))?,
                w_k: upload_qsc_full(&ctx, g, sc, &pfx("attn_k.weight"))?,
                w_v: upload_qsc_full(&ctx, g, sc, &pfx("attn_v.weight"))?,
                w_o: upload_qsc_full(&ctx, g, sc, &pfx("attn_output.weight"))?,
                w_gate: upload_qsc_full(&ctx, g, sc, &pfx("ffn_gate.weight"))?,
                w_up: upload_qsc_full(&ctx, g, sc, &pfx("ffn_up.weight"))?,
                w_down: upload_qsc_full(&ctx, g, sc, &pfx("ffn_down.weight"))?,
            });
        }

        let scratch = NdScratch::alloc(&ctx, &cfg, &inv_freqs, 1024, 64, 64)?;
        let mut _keep = Vec::new();
        let _ = alloc_buf(&mut _keep, &ctx, 64)?;
        let _ = upload_f32_buf(&mut _keep, &ctx, &inv_freqs)?;

        let free_now = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let used_mib = vram_baseline_free.saturating_sub(free_now) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "NemotronDecisionCuda loaded ({device_name} {}): {}L mistral3 bidirectional (E={}, {}H/{}KV×{}D, labels={}) {:.1} MiB VRAM in {:.0} ms",
            sm.arch_name(),
            cfg.n_layer,
            cfg.n_embd,
            cfg.n_head,
            cfg.n_kv,
            cfg.head_dim,
            label_token_ids.len(),
            used_mib,
            t0.elapsed().as_secs_f64() * 1e3
        );

        Ok(Self {
            cfg,
            device_name,
            label_token_ids,
            label_weights_f32,
            ctx,
            stream,
            kernels,
            embed_w,
            out_norm,
            layers,
            inv_freqs,
            yarn_attn_factor,
            scratch,
            _keep,
        })
    }

    pub fn open_default(
        g: &Gguf,
        sc: &Sidecar,
        label_token_ids: Vec<u32>,
        device_ordinal: Option<usize>,
    ) -> Result<Self> {
        let dev = resolve_asr_device(device_ordinal)?;
        Self::open_on_device(dev, g, sc, label_token_ids)
    }

    pub fn backend_summary(&self) -> String {
        format!("cuda TP=1 ({}), nemotron-decision bidirectional", self.device_name)
    }

    pub fn eval_readout_hidden(
        &mut self,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
    ) -> Result<Vec<f32>> {
        let n_tok = input_ids.len();
        let n_segs = segments.len();
        let n_readout = readout_positions.len();
        ensure!(n_tok > 0 && n_segs > 0 && n_readout > 0, "empty decision batch");
        ensure!(position_ids.len() == n_tok, "position_ids len mismatch");

        self.ctx.bind()?;
        if n_tok > self.scratch.cap_tok
            || n_segs > self.scratch.cap_segs
            || n_readout > self.scratch.cap_readout
        {
            let new_tok = n_tok.max(self.scratch.cap_tok).next_multiple_of(512);
            let new_segs = n_segs.max(self.scratch.cap_segs).next_multiple_of(32);
            let new_ro = n_readout.max(self.scratch.cap_readout).next_multiple_of(32);
            self.scratch = NdScratch::alloc(&self.ctx, &self.cfg, &self.inv_freqs, new_tok, new_segs, new_ro)?;
        }

        let e = self.cfg.n_embd as usize;
        let nh = self.cfg.n_head as usize;
        let nkv = self.cfg.n_kv as usize;
        let hd = self.cfg.head_dim as usize;
        let qd = nh * hd;
        let ff = self.cfg.n_ff as usize;
        let eps = self.cfg.rms_eps;
        let norm_tpb: u32 = if e >= 4096 { 1024 } else if e >= 1024 { 512 } else { 256 };

        let max_seg_q = segments
            .iter()
            .map(|s| s.q_end.saturating_sub(s.q_start))
            .max()
            .unwrap_or(0);
        let max_q_tiles = max_seg_q.div_ceil(64).max(1);

        let i32_toks: Vec<i32> = input_ids.iter().map(|&t| t as i32).collect();
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32_toks), &self.stream)?;
        self.scratch.d_pos_and_inv.write_async(0, bytemuck::cast_slice(position_ids), &self.stream)?;
        self.scratch.d_segs.write_async(0, bytemuck::cast_slice(segments), &self.stream)?;
        self.scratch.d_readout_pos.write_async(0, bytemuck::cast_slice(readout_positions), &self.stream)?;

        // 0. Embedding lookup -> d_h [n_tok, e] F32 + Layer 0 attn_norm -> d_xn
        let mut emb = FlintElemArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.embed_w.ptr(),
            h: self.scratch.d_h.ptr(),
            m: n_tok as i32,
            dim: e as i32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("fl_embed_lookup", &LaunchConfig::new([n_tok as u32, 1, 1], [256, 1, 1], &self.stream), &mut emb)?;
        }
        let mut norm0 = FlintElemArgs {
            h: self.scratch.d_h.ptr(),
            norm_w: self.layers[0].attn_norm.ptr(),
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: n_tok as i32,
            dim: e as i32,
            flags: 2, // skip_add
            eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([n_tok as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut norm0)?;
        }

        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let sk_buf = Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len()));
        let n_layers = self.layers.len();
        for (il, lyr) in self.layers.iter().enumerate() {
            // 1. Q, K, V projections (batch-invariant IMMA32 with fixed (N,K)-only Split-K!)
            lyr.w_q.launch_prequant_bat_invariant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_q_f32.ptr(), n_tok, 1, sk_buf)?;
            lyr.w_k.launch_prequant_bat_invariant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k_f32.ptr(), n_tok, 1, sk_buf)?;
            lyr.w_v.launch_prequant_bat_invariant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_v_f32.ptr(), n_tok, 1, sk_buf)?;

            // 2. YaRN Normal RoPE + Llama-4 per-position Q scaling -> [H, N, 128] / [KV, N, 128] F16
            let mut rp = AsrOpArgs {
                b0: self.scratch.d_q_f32.ptr(),
                b1: self.scratch.d_k_f32.ptr(),
                b2: self.scratch.d_v_f32.ptr(),
                b3: self.scratch.d_q_f16.ptr(),
                b4: self.scratch.d_k_f16.ptr(),
                b5: self.scratch.d_v_f16.ptr(),
                b6: self.scratch.d_pos_and_inv.ptr(),
                a0: n_tok as u32,
                a1: (nh as u32) | ((nkv as u32) << 16),
                a2: (hd as u32) | (((self.cfg.rope_dims / 2) as u32) << 16),
                a3: self.cfg.rope_orig_ctx,
                a5: self.scratch.inv_freq_byte_off as u32,
                f0: self.cfg.attn_temp_scale,
                f1: self.yarn_attn_factor,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "nd_rope_qk_f16",
                    &LaunchConfig::new([n_tok as u32, (nh + 2 * nkv) as u32, 1], [64, 1, 1], &self.stream),
                    &mut rp,
                )?;
            }

            // 3. Bidirectional Multi-Segment Tensor-Core FlashAttention-2 -> d_attn_f32 [n_tok, qd]
            let mut fa = AsrOpArgs {
                b0: self.scratch.d_q_f16.ptr(),
                b1: self.scratch.d_k_f16.ptr(),
                b2: self.scratch.d_v_f16.ptr(),
                b3: self.scratch.d_attn_f32.ptr(),
                b4: self.scratch.d_segs.ptr(),
                a0: n_tok as u32,
                a1: nh as u32,
                a2: nkv as u32,
                a3: n_segs as u32,
                f0: attn_scale,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "nd_seg_fa_hmma_d128",
                    &LaunchConfig::new([max_q_tiles, nh as u32, n_segs as u32], [128, 1, 1], &self.stream),
                    &mut fa,
                )?;
            }

            // 4. Fused F32 -> BF16 + Q8_1_32 + attn_output projection
            let mut q8 = AsrOpArgs {
                b0: self.scratch.d_attn_f32.ptr(),
                b1: self.scratch.d_xn_bf16.ptr(),
                b2: self.scratch.d_xn_q8.ptr(),
                b3: self.scratch.d_xn_ds.ptr(),
                a0: qd as u32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("nd_f32_to_bf16_q8", &LaunchConfig::new([n_tok as u32, 1, 1], [256, 1, 1], &self.stream), &mut q8)?;
            }
            lyr.w_o.launch_prequant_bat_invariant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_sub.ptr(), n_tok, 1, sk_buf)?;

            // 5. Fused residual add (`h += sub`) + ffn_norm -> d_xn
            let mut fnm = FlintElemArgs {
                h: self.scratch.d_h.ptr(),
                sub_in: self.scratch.d_sub.ptr(),
                norm_w: lyr.ffn_norm.ptr(),
                out_bf16: self.scratch.d_xn_bf16.ptr(),
                out_q8: self.scratch.d_xn_q8.ptr(),
                out_ds: self.scratch.d_xn_ds.ptr(),
                m: n_tok as i32,
                dim: e as i32,
                flags: 0, // F32 residual add
                eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([n_tok as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut fnm)?;
            }

            // 6. SwiGLU MLP: gate & up -> fl_swiglu_q8 -> down
            lyr.w_gate.launch_prequant_bat_invariant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_gate_f32.ptr(), n_tok, 1, sk_buf)?;
            lyr.w_up.launch_prequant_bat_invariant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_up_f32.ptr(), n_tok, 1, sk_buf)?;
            let mut sw = FlintMoeArgs {
                gate_in: self.scratch.d_gate_f32.ptr(),
                up_in: self.scratch.d_up_f32.ptr(),
                sw_bf16: self.scratch.d_sw_bf16.ptr(),
                sw_q8: self.scratch.d_sw_q8.ptr(),
                sw_ds: self.scratch.d_sw_ds.ptr(),
                m: n_tok as i32,
                dim: ff as i32,
                ..Default::default()
            };
            let sw_gx = ((ff / 32) as u32).div_ceil(8).min(64);
            unsafe {
                self.kernels.launch("fl_swiglu_q8", &LaunchConfig::new([sw_gx, n_tok as u32, 1], [256, 1, 1], &self.stream), &mut sw)?;
            }
            lyr.w_down.launch_prequant_bat_invariant(&self.kernels, &self.stream, self.scratch.d_sw_bf16.ptr(), self.scratch.d_sw_q8.ptr(), self.scratch.d_sw_ds.ptr(), self.scratch.d_sub.ptr(), n_tok, 1, sk_buf)?;

            // 7. Fused residual add (`h += sub`) + next layer's attn_norm (or plain add on final layer)
            if il + 1 < n_layers {
                let mut nxt = FlintElemArgs {
                    h: self.scratch.d_h.ptr(),
                    sub_in: self.scratch.d_sub.ptr(),
                    norm_w: self.layers[il + 1].attn_norm.ptr(),
                    out_bf16: self.scratch.d_xn_bf16.ptr(),
                    out_q8: self.scratch.d_xn_q8.ptr(),
                    out_ds: self.scratch.d_xn_ds.ptr(),
                    m: n_tok as i32,
                    dim: e as i32,
                    flags: 0,
                    eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([n_tok as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut nxt)?;
                }
            } else {
                // Final layer: add d_sub -> d_h, then gather & RMSNorm ONLY readout positions!
                let mut add_last = FlintElemArgs {
                    h: self.scratch.d_h.ptr(),
                    sub_in: self.scratch.d_sub.ptr(),
                    norm_w: self.out_norm.ptr(),
                    out_bf16: self.scratch.d_xn_bf16.ptr(),
                    out_q8: self.scratch.d_xn_q8.ptr(),
                    out_ds: self.scratch.d_xn_ds.ptr(),
                    m: n_tok as i32,
                    dim: e as i32,
                    flags: 0,
                    eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([n_tok as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut add_last)?;
                }
            }
        }

        // 8. Gather readout positions + final RMSNorm -> [n_readout, e] F32
        let mut gnm = AsrOpArgs {
            b0: self.scratch.d_h.ptr(),
            b1: self.out_norm.ptr(),
            b2: self.scratch.d_readout_pos.ptr(),
            b3: self.scratch.d_readout_out.ptr(),
            a0: e as u32,
            f0: eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("nd_gather_rmsnorm_f32", &LaunchConfig::new([n_readout as u32, 1, 1], [256, 1, 1], &self.stream), &mut gnm)?;
        }
        self.stream.synchronize()?;

        let mut hidden = vec![0.0f32; n_readout * e];
        self.scratch.d_readout_out.read(0, bytemuck::cast_slice_mut(&mut hidden))?;
        Ok(hidden)
    }

    pub fn eval_readout_candidate_logits(
        &mut self,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readout_positions: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let hidden = self.eval_readout_hidden(input_ids, position_ids, segments, readout_positions)?;
        let e = self.cfg.n_embd as usize;
        let n_cand = self.label_token_ids.len();
        let mut out = Vec::with_capacity(readout_positions.len());
        for qi in 0..readout_positions.len() {
            let h = &hidden[qi * e..(qi + 1) * e];
            let mut row = Vec::with_capacity(n_cand);
            for ci in 0..n_cand {
                let w = &self.label_weights_f32[ci * e..(ci + 1) * e];
                let mut acc = 0.0f64;
                for i in 0..e {
                    acc += (h[i] as f64) * (w[i] as f64);
                }
                row.push(acc as f32);
            }
            out.push(row);
        }
        Ok(out)
    }
}
