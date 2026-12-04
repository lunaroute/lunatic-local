//! Single-slot 48-visit Inkling 2 (`sm_120a` Blackwell CUDA) runner with CUDA Graph decode.

use crate::config::{Inkling2Config, Inkling2QuantConfig};
use crate::cublas::Blas;
use crate::params::*;
use crate::runtime::{Context, Device, DeviceBuffer, Graph, GraphExec, Kernels, LaunchConfig, Sm, Stream};
use crate::safetensors::Safetensors;
use crate::weights::{DevExperts, DevLayerWeights, InklingWeights, LinearWeight};
use anyhow::{bail, Result};
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub struct CudaSampleCfg {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CudaSpecStats {
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
    pub prefill_secs: f64,
    pub draft_secs: f64,
    pub verify_secs: f64,
}

#[inline]
pub(crate) fn align256(x: usize) -> usize {
    (x + 255) & !255
}

pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

pub const AUTO_FP8_KV_CTX_THRESHOLD: usize = 196_608;
pub const FP8_PREFILL_ATTN_KEY_THRESHOLD: usize = 16_384;
pub const FP8_FA_KEY_TILE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaOpts {
    pub load_mtp: bool,
    pub fp8_dense_in: bool,
    pub fp8_unembed: bool,
    pub fp8_mtp: bool,
    pub kv_fp8: bool,
    pub fp8_prefill_attn_auto: bool,
}

impl CudaOpts {
    pub fn fast(load_mtp: bool) -> Self {
        let bf16 = env_flag("INK_BF16");
        let kv_bf16 = env_flag("INK_KV_BF16");
        Self {
            load_mtp,
            fp8_dense_in: !bf16,
            fp8_unembed: !bf16,
            fp8_mtp: !bf16,
            kv_fp8: !kv_bf16,
            fp8_prefill_attn_auto: !bf16 && !kv_bf16,
        }
    }

    pub fn bf16(load_mtp: bool) -> Self {
        Self {
            load_mtp,
            fp8_dense_in: false,
            fp8_unembed: false,
            fp8_mtp: false,
            kv_fp8: false,
            fp8_prefill_attn_auto: false,
        }
    }

    pub fn with_mtp(mut self, load_mtp: bool) -> Self {
        self.load_mtp = load_mtp;
        self
    }
}

pub(crate) struct VisitSlot {
    pub cache_mode: i32,
    pub cache_cap: usize,
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub k_conv_ptr: u64,
    pub v_conv_ptr: u64,
    pub attn_conv_ptr: u64,
    pub mlp_conv_ptr: u64,
}

#[allow(dead_code)]
pub(crate) struct MtpLayerSlot {
    pub cache_is_ring: bool,
    pub cache_cap: usize,
    pub k_ptr: u64,
    pub v_ptr: u64,
}

#[allow(dead_code)]
pub(crate) struct SingleSlot {
    pub ctx_cap: usize,
    pub pos: usize,
    pub mtp_len: usize,
    pub arena: DeviceBuffer,
    pub reset_zero_bytes: usize,
    pub visits: Vec<VisitSlot>,
    pub mtp_layers: Vec<MtpLayerSlot>,
    pub d_round_io: DeviceBuffer,    // [pos, mtp_pos, draft_toks[0..bs], spec_argmax[0..bs]] i32
    pub d_mtp_f_rnn_ptr: u64,        // [hidden] BF16 inside arena
    pub d_sconv_ptrs: DeviceBuffer,  // [num_visits * 4 * 2] u64
    pub decode_m1_warmed: bool,
    pub graph_decode_m1: Option<GraphExec>,
    pub verify_warmed: bool,
    pub graph_verify_bs8: Option<GraphExec>,
    pub spec_round_warmed: bool,
    pub graph_spec_round: Option<GraphExec>,
    pub commit_warmed: [bool; 8],
    pub graph_commit: [Option<GraphExec>; 8],
}

impl SingleSlot {
    #[inline]
    pub fn pos_ptr(&self) -> u64 {
        self.d_round_io.ptr()
    }

    #[inline]
    pub fn mtp_pos_ptr(&self) -> u64 {
        self.d_round_io.ptr() + 4
    }

    #[inline]
    pub fn draft_toks_ptr(&self) -> u64 {
        self.d_round_io.ptr() + 8
    }

    #[inline]
    pub fn spec_argmax_ptr(&self, bs: usize) -> u64 {
        self.d_round_io.ptr() + (8 + bs * 4) as u64
    }
}

impl SingleSlot {
    pub fn allocate(ctx: &Context, cfg: &Inkling2Config, ctx_cap: usize, max_rows: usize, has_mtp: bool, kv_fp8: bool) -> Result<Self> {
        let t = &cfg.text;
        let h = t.hidden_size;
        let kv_dim = t.num_key_value_heads * t.head_dim;
        let bf16_row_bytes = kv_dim * 2;
        let global_row_bytes = if kv_fp8 { kv_dim } else { bf16_row_bytes };
        let hist = t.sconv_kernel_size - 1;
        let ring_cap = t.sliding_window_size + max_rows + 16;

        let mut cursor = 0usize;
        for _ in 0..t.num_visits() {
            cursor += align256(hist * kv_dim * 2) * 2 + align256(hist * h * 2) * 2;
        }
        let mtp_h = cfg.mtp.as_ref().map_or(h, |m| m.hidden_size);
        if has_mtp {
            cursor += align256(mtp_h * 2);
        }
        let reset_zero_bytes = cursor;

        for v in 0..t.num_visits() {
            if t.is_local_visit(v) {
                cursor += align256(ring_cap * bf16_row_bytes) * 2;
            } else {
                cursor += align256(ctx_cap * global_row_bytes) * 2;
            }
        }
        if has_mtp {
            if let Some(m) = &cfg.mtp {
                let m_kv_row_bytes = m.num_key_value_heads * m.head_dim * 2;
                let m_ring_cap = m.sliding_window_size + max_rows + 16;
                for l in 0..m.num_hidden_layers {
                    let cap = if m.local_layer_ids.contains(&l) { m_ring_cap } else { ctx_cap };
                    cursor += align256(cap * m_kv_row_bytes) * 2;
                }
            }
        }

        let arena = DeviceBuffer::alloc(ctx, cursor.max(256))?;
        let base_ptr = arena.ptr();
        let mut off = 0usize;
        fn bump(base_ptr: u64, off: &mut usize, bytes: usize) -> u64 {
            let p = base_ptr + *off as u64;
            *off += align256(bytes);
            p
        }

        let mut conv_ptrs = Vec::with_capacity(t.num_visits());
        for _ in 0..t.num_visits() {
            let kc = bump(base_ptr, &mut off, hist * kv_dim * 2);
            let vc = bump(base_ptr, &mut off, hist * kv_dim * 2);
            let ac = bump(base_ptr, &mut off, hist * h * 2);
            let mc = bump(base_ptr, &mut off, hist * h * 2);
            conv_ptrs.push((kc, vc, ac, mc));
        }
        let d_mtp_f_rnn_ptr = if has_mtp { bump(base_ptr, &mut off, mtp_h * 2) } else { 0 };
        debug_assert_eq!(off, reset_zero_bytes);
        arena.write(0, &vec![0u8; reset_zero_bytes])?;

        let mut visits = Vec::with_capacity(t.num_visits());
        for (v, &(k_conv_ptr, v_conv_ptr, attn_conv_ptr, mlp_conv_ptr)) in conv_ptrs.iter().enumerate() {
            let is_local = t.is_local_visit(v);
            let (cache_mode, cache_cap, row_bytes) = if is_local {
                (1i32, ring_cap, bf16_row_bytes)
            } else if kv_fp8 {
                (2i32, ctx_cap, global_row_bytes)
            } else {
                (0i32, ctx_cap, bf16_row_bytes)
            };
            let k_ptr = bump(base_ptr, &mut off, cache_cap * row_bytes);
            let v_ptr = bump(base_ptr, &mut off, cache_cap * row_bytes);
            visits.push(VisitSlot {
                cache_mode,
                cache_cap,
                k_ptr,
                v_ptr,
                k_conv_ptr,
                v_conv_ptr,
                attn_conv_ptr,
                mlp_conv_ptr,
            });
        }

        let mut mtp_layers = Vec::new();
        if has_mtp {
            if let Some(m) = &cfg.mtp {
                let m_kv_row_bytes = m.num_key_value_heads * m.head_dim * 2;
                let m_ring_cap = m.sliding_window_size + max_rows + 16;
                for l in 0..m.num_hidden_layers {
                    let is_local = m.local_layer_ids.contains(&l);
                    let cache_cap = if is_local { m_ring_cap } else { ctx_cap };
                    let k_ptr = bump(base_ptr, &mut off, cache_cap * m_kv_row_bytes);
                    let v_ptr = bump(base_ptr, &mut off, cache_cap * m_kv_row_bytes);
                    mtp_layers.push(MtpLayerSlot { cache_is_ring: is_local, cache_cap, k_ptr, v_ptr });
                }
            }
        }

        let bs = cfg.mtp.as_ref().map_or(8, |m| m.block_size);
        let d_round_io = DeviceBuffer::alloc(ctx, ((2 + 2 * bs).max(64)) * 4)?;
        d_round_io.zero()?;
        let d_sconv_ptrs = DeviceBuffer::alloc(ctx, (t.num_visits() * 4 * 2 * 8).max(64))?;
        d_sconv_ptrs.zero()?;

        Ok(Self {
            ctx_cap,
            pos: 0,
            mtp_len: 0,
            arena,
            reset_zero_bytes,
            visits,
            mtp_layers,
            d_round_io,
            d_mtp_f_rnn_ptr,
            d_sconv_ptrs,
            decode_m1_warmed: false,
            graph_decode_m1: None,
            verify_warmed: false,
            graph_verify_bs8: None,
            spec_round_warmed: false,
            graph_spec_round: None,
            commit_warmed: [false; 8],
            graph_commit: std::array::from_fn(|_| None),
        })
    }
}

#[allow(dead_code)]
pub(crate) struct Scratch {
    pub max_rows: usize,
    pub max_logit_rows: usize,
    pub d_tokens: DeviceBuffer,
    pub d_partial: DeviceBuffer,
    pub d_prelude_partial: DeviceBuffer,
    pub d_blocks: Vec<DeviceBuffer>,
    pub d_prelude_blocks: Vec<DeviceBuffer>,
    pub d_bank: Vec<DeviceBuffer>,
    pub d_ares_f32: DeviceBuffer,
    pub d_loop_msgs_f32: DeviceBuffer,
    pub d_ctrl_out_f32: DeviceBuffer,
    pub d_ctrl_norm_cat: DeviceBuffer,
    pub d_ctrl_lat: DeviceBuffer,
    pub d_q_src: DeviceBuffer,
    pub d_k_src: DeviceBuffer,
    pub d_v_src: DeviceBuffer,
    pub d_qpack_tmp: DeviceBuffer,
    pub d_k_raw: DeviceBuffer,
    pub d_v_raw: DeviceBuffer,
    pub d_gate_raw: DeviceBuffer,
    pub d_sink_raw: DeviceBuffer,
    pub d_q_clip: DeviceBuffer,
    pub d_r_clip: DeviceBuffer,
    pub d_gqa_out: DeviceBuffer,
    pub d_attn_proj: DeviceBuffer,
    pub d_attn_out: DeviceBuffer,
    pub d_mlp_normed: DeviceBuffer,
    pub d_rtr_logits: DeviceBuffer,
    pub d_rtr_ids: DeviceBuffer,
    pub d_rtr_wts: DeviceBuffer,
    pub d_dst2src: DeviceBuffer,
    pub d_eoff: DeviceBuffer,
    pub d_xq: DeviceBuffer,
    pub d_xs: DeviceBuffer,
    pub d_xa: DeviceBuffer,
    pub d_mbf: DeviceBuffer,
    pub d_mq: DeviceBuffer,
    pub d_ms: DeviceBuffer,
    pub d_ma: DeviceBuffer,
    pub d_part: DeviceBuffer,
    pub d_moe_out: DeviceBuffer,
    pub d_final_norm: DeviceBuffer,
    pub d_logits: DeviceBuffer,
    pub d_vocab_pvals: DeviceBuffer,
    pub d_vocab_pidxs: DeviceBuffer,
    pub d_argmax_ids: DeviceBuffer,
    pub d_captured_taps: Vec<DeviceBuffer>,
    pub _d_verify_conv_arena: DeviceBuffer,
    pub verify_conv_ptrs: Vec<[u64; 4]>,
}

impl Scratch {
    pub fn allocate(ctx: &Context, cfg: &Inkling2Config, max_rows: usize, has_mtp: bool) -> Result<Self> {
        let t = &cfg.text;
        let h = t.hidden_size;
        let q_dim = t.num_attention_heads * t.head_dim;
        let kv_dim = t.num_key_value_heads * t.head_dim;
        let r_dim = t.num_attention_heads * t.d_rel;
        let sc = t.sconv_kernel_size;
        let n_exp = t.n_routed_experts;
        let top_k = t.num_experts_per_tok;
        let inter = t.intermediate_size;
        let gate_rank = t.loop_config.as_ref().map_or(64, |lc| lc.gate_rank);
        let verify_max_rows = cfg.mtp.as_ref().map_or(8, |m| m.block_size);
        let n_taps = if has_mtp { cfg.mtp.as_ref().map_or(0, |m| m.target_layer_ids.len()) } else { 0 };

        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, bytes.max(16));

        let mut d_blocks = Vec::with_capacity(10);
        for _ in 0..10 {
            d_blocks.push(alloc(max_rows * h * 2)?);
        }
        let mut d_prelude_blocks = Vec::with_capacity(4);
        let mut d_bank = Vec::with_capacity(4);
        for _ in 0..4 {
            d_prelude_blocks.push(alloc(max_rows * h * 2)?);
            d_bank.push(alloc(max_rows * h * 2)?);
        }
        let mut d_captured_taps = Vec::with_capacity(n_taps);
        for _ in 0..n_taps {
            d_captured_taps.push(alloc(max_rows * h * 2)?);
        }

        let per_visit_vconv = align256(verify_max_rows * kv_dim * 2) * 2 + align256(verify_max_rows * h * 2) * 2;
        let d_verify_conv_arena = alloc(if has_mtp { (t.num_visits() * per_visit_vconv).max(256) } else { 256 })?;
        let vc_base = d_verify_conv_arena.ptr();
        let mut vc_cur = 0usize;
        let mut verify_conv_ptrs = Vec::with_capacity(t.num_visits());
        for _ in 0..t.num_visits() {
            if has_mtp {
                let p0 = vc_base + vc_cur as u64;
                vc_cur += align256(verify_max_rows * kv_dim * 2);
                let p1 = vc_base + vc_cur as u64;
                vc_cur += align256(verify_max_rows * kv_dim * 2);
                let p2 = vc_base + vc_cur as u64;
                vc_cur += align256(verify_max_rows * h * 2);
                let p3 = vc_base + vc_cur as u64;
                vc_cur += align256(verify_max_rows * h * 2);
                verify_conv_ptrs.push([p0, p1, p2, p3]);
            } else {
                verify_conv_ptrs.push([0; 4]);
            }
        }

        let full_pack_rows = q_dim + r_dim + q_dim + t.num_attention_heads + 2 * (kv_dim + t.num_key_value_heads * sc);
        let max_logit_rows = verify_max_rows.max(16);
        let vocab_parts = 64usize;
        let d_eoff = alloc((n_exp + 4) * 4)?;
        d_eoff.zero()?;

        Ok(Self {
            max_rows,
            max_logit_rows,
            d_tokens: alloc(max_rows * 4)?,
            d_partial: alloc(max_rows * h * 2)?,
            d_prelude_partial: alloc(max_rows * h * 2)?,
            d_blocks,
            d_prelude_blocks,
            d_bank,
            d_ares_f32: alloc(3 * max_rows * h * 4)?,
            d_loop_msgs_f32: alloc(3 * max_rows * h * 4)?,
            d_ctrl_out_f32: alloc(3 * max_rows * h * 4)?,
            d_ctrl_norm_cat: alloc(3 * max_rows * 2 * h * 2)?,
            d_ctrl_lat: alloc(3 * max_rows * gate_rank * 2)?,
            d_q_src: alloc(max_rows * h * 2)?,
            d_k_src: alloc(max_rows * h * 2)?,
            d_v_src: alloc(max_rows * h * 2)?,
            d_qpack_tmp: alloc(max_rows * full_pack_rows * 2)?,
            d_k_raw: alloc(max_rows * (kv_dim + t.num_key_value_heads * sc) * 2)?,
            d_v_raw: alloc(max_rows * (kv_dim + t.num_key_value_heads * sc) * 2)?,
            d_gate_raw: alloc(max_rows * q_dim * 2)?,
            d_sink_raw: alloc(max_rows * t.num_attention_heads * 2)?,
            d_q_clip: alloc(max_rows * q_dim * 2)?,
            d_r_clip: alloc(max_rows * r_dim * 2)?,
            d_gqa_out: alloc(max_rows * q_dim * 2)?,
            d_attn_proj: alloc(max_rows * h * 2)?,
            d_attn_out: alloc(max_rows * h * 2)?,
            d_mlp_normed: alloc(max_rows * h * 2)?,
            d_rtr_logits: alloc(max_rows * n_exp * 4)?,
            d_rtr_ids: alloc(max_rows * top_k * 4)?,
            d_rtr_wts: alloc(max_rows * top_k * 4)?,
            d_dst2src: alloc(max_rows * top_k * 4)?,
            d_eoff,
            d_xq: alloc(max_rows * h)?,
            d_xs: alloc(max_rows * (h / 16).max(1))?,
            d_xa: alloc(max_rows * 4)?,
            d_mbf: alloc(max_rows * top_k * inter * 2)?,
            d_mq: alloc(max_rows * top_k * inter)?,
            d_ms: alloc(max_rows * top_k * (inter / 16).max(1))?,
            d_ma: alloc(max_rows * top_k * 4)?,
            d_part: alloc(
                (max_rows * top_k * h * 4)
                    .max(max_rows * t.num_attention_heads * 18 * 130 * 4)
                    .max(64 * t.num_attention_heads * 32 * 130 * 4),
            )?,
            d_moe_out: alloc(max_rows * h * 2)?,
            d_final_norm: alloc(max_rows * h * 2)?,
            d_logits: alloc(max_logit_rows * t.vocab_size * 4)?,
            d_vocab_pvals: alloc(max_logit_rows * vocab_parts * 4 * 4)?,
            d_vocab_pidxs: alloc(max_logit_rows * vocab_parts * 4)?,
            d_argmax_ids: alloc(max_logit_rows.max(32) * 4)?,
            d_captured_taps,
            _d_verify_conv_arena: d_verify_conv_arena,
            verify_conv_ptrs,
        })
    }
}

pub(crate) fn try_capture_graph<F>(stream: &Stream, mut body: F) -> Result<Option<GraphExec>>
where
    F: FnMut() -> Result<()>,
{
    stream.synchronize()?;
    let cap = match Graph::begin_capture_relaxed(stream) {
        Ok(c) => c,
        Err(_) => {
            body()?;
            return Ok(None);
        }
    };
    if body().is_err() {
        drop(cap);
        body()?;
        return Ok(None);
    }
    let g = match cap.end() {
        Ok(g) => g,
        Err(_) => {
            body()?;
            return Ok(None);
        }
    };
    let exec = g.instantiate(0)?;
    exec.upload(stream)?;
    exec.launch(stream)?;
    Ok(Some(exec))
}

impl Drop for InklingCuda {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

pub struct InklingCuda {
    pub(crate) ctx: Context,
    pub(crate) dev: Device,
    pub(crate) sm: Sm,
    pub(crate) stream: Stream,
    pub(crate) blas: Blas,
    pub(crate) kernels: Kernels,
    pub cfg: Inkling2Config,
    pub(crate) weights: InklingWeights,
    pub(crate) mtp: Option<crate::mtp::MtpCuda>,
    pub(crate) slot: SingleSlot,
    pub(crate) scratch: Scratch,
    pub chunk: usize,
    pub(crate) opts: CudaOpts,
    pub(crate) force_fp8_prefill_attn: bool,
    pub(crate) use_pdl: bool,
}

impl InklingCuda {
    pub fn open(ckpt_dir: &Path, ctx_len: usize, chunk: usize, load_mtp: bool) -> Result<Self> {
        let eff_chunk = if ctx_len > AUTO_FP8_KV_CTX_THRESHOLD { chunk.min(1024) } else { chunk };
        Self::open_with_cuda_opts(ckpt_dir, ctx_len, eff_chunk, CudaOpts::fast(load_mtp))
    }

    pub fn open_with_fp8(
        ckpt_dir: &Path,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
        fp8_mtp: bool,
        fp8_unembed: bool,
    ) -> Result<Self> {
        let kv_fp8 = ctx_len > AUTO_FP8_KV_CTX_THRESHOLD || env_flag("INK_KV_FP8");
        Self::open_with_opts(ckpt_dir, ctx_len, chunk, load_mtp, fp8_mtp, fp8_unembed, kv_fp8)
    }

    pub fn open_with_opts(
        ckpt_dir: &Path,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
        fp8_mtp: bool,
        fp8_unembed: bool,
        kv_fp8: bool,
    ) -> Result<Self> {
        Self::open_with_cuda_opts(
            ckpt_dir,
            ctx_len,
            chunk,
            CudaOpts {
                load_mtp,
                fp8_dense_in: false,
                fp8_unembed,
                fp8_mtp,
                kv_fp8,
                fp8_prefill_attn_auto: false,
            },
        )
    }

    pub fn open_with_cuda_opts(
        ckpt_dir: &Path,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
    ) -> Result<Self> {
        if ctx_len < 16 {
            bail!("ctx must be >= 16, got {ctx_len}");
        }
        let chunk = chunk.clamp(16, 4096);
        let cfg = Inkling2Config::load(ckpt_dir)?;
        let quant = Inkling2QuantConfig::load_optional(ckpt_dir, cfg.text.num_hidden_layers)?;
        let st = Safetensors::open_dir(ckpt_dir)?;

        let dev = Device::get(0)?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let blas = Blas::new(&ctx, &stream)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let mut weights = InklingWeights::load(&ctx, &stream, &kernels, &st, &cfg, quant.as_ref(), opts.fp8_dense_in)?;
        let max_rows = chunk.max(cfg.mtp.as_ref().map_or(8, |m| m.block_size));

        let mtp = if opts.load_mtp {
            let LinearWeight::Bf16(ref unembed_bf16) = weights.unembed_w else {
                unreachable!("unembed starts as Bf16 before MTP fold");
            };
            crate::mtp::MtpCuda::load_optional(ckpt_dir, &ctx, &stream, &blas, &kernels, &cfg, unembed_bf16, max_rows, opts.fp8_mtp)?
        } else {
            None
        };

        if opts.fp8_unembed {
            let old = std::mem::replace(&mut weights.unembed_w, LinearWeight::Bf16(DeviceBuffer::alloc(&ctx, 16)?));
            if let LinearWeight::Bf16(bf) = old {
                weights.unembed_w = LinearWeight::quantize_from_bf16(&ctx, &stream, &kernels, bf, cfg.text.vocab_size, cfg.text.hidden_size)?;
            }
        }

        let has_mtp = mtp.is_some();
        let scratch = Scratch::allocate(&ctx, &cfg, max_rows, has_mtp)?;
        let slot = SingleSlot::allocate(&ctx, &cfg, ctx_len, max_rows, has_mtp, opts.kv_fp8)?;
        if has_mtp {
            let mut sconv_pairs = Vec::with_capacity(cfg.text.num_visits() * 4 * 2);
            for visit in 0..cfg.text.num_visits() {
                let vs = &slot.visits[visit];
                let vcp = scratch.verify_conv_ptrs[visit];
                for (vx_ptr, cache_ptr) in [
                    (vcp[0], vs.k_conv_ptr),
                    (vcp[1], vs.v_conv_ptr),
                    (vcp[2], vs.attn_conv_ptr),
                    (vcp[3], vs.mlp_conv_ptr),
                ] {
                    sconv_pairs.push(vx_ptr);
                    sconv_pairs.push(cache_ptr);
                }
            }
            slot.d_sconv_ptrs.write(0, bytemuck::cast_slice(&sconv_pairs))?;
        }
        stream.synchronize()?;

        let force_fp8_prefill_attn = env_flag("INK_FORCE_FP8_FA");
        let use_pdl = !env_flag("INK_NO_PDL");
        Ok(Self {
            ctx,
            dev,
            sm,
            stream,
            blas,
            kernels,
            cfg,
            weights,
            mtp,
            slot,
            scratch,
            chunk,
            opts,
            force_fp8_prefill_attn,
            use_pdl,
        })
    }

    pub fn set_force_fp8_prefill_attn_for_test(&mut self, force: bool) {
        self.force_fp8_prefill_attn = force;
    }

    pub fn opts(&self) -> CudaOpts {
        self.opts
    }

    pub fn kv_fp8(&self) -> bool {
        self.opts.kv_fp8
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA GPU".into())
    }

    pub fn sm(&self) -> Sm {
        self.sm
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.ctx.mem_info().map(|(free, total)| total.saturating_sub(free)).unwrap_or(0)
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn pos(&self) -> usize {
        self.slot.pos
    }

    pub fn mtp_len(&self) -> usize {
        self.slot.mtp_len
    }

    pub fn spec_graph_captured_for_test(&self) -> (bool, usize) {
        (
            self.slot.graph_spec_round.is_some(),
            self.slot.graph_commit.iter().flatten().count(),
        )
    }

    pub fn reset(&mut self) -> Result<()> {
        self.ctx.bind()?;
        self.slot.pos = 0;
        self.slot.mtp_len = 0;
        self.slot.d_round_io.zero_async(&self.stream)?;
        crate::runtime::check(
            unsafe {
                cudarc::driver::sys::cuMemsetD8Async(
                    self.slot.arena.ptr(),
                    0,
                    self.slot.reset_zero_bytes,
                    self.stream.raw(),
                )
            },
            "cuMemsetD8Async(reset)",
        )?;
        self.stream.synchronize()
    }

    pub(crate) fn launch<A: KernelArgs>(&self, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut A) -> Result<()> {
        let cfg = LaunchConfig::new(grid, block, &self.stream);
        unsafe { self.kernels.launch(name, &cfg, args) }
    }

    pub(crate) fn launch_pdl<A: KernelArgs>(&self, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut A) -> Result<()> {
        let mut cfg = LaunchConfig::new(grid, block, &self.stream);
        cfg.pdl = self.use_pdl;
        unsafe { self.kernels.launch(name, &cfg, args) }
    }

    pub(crate) fn copy_bf16_device(&self, dst: u64, src: u64, n_elems: usize) -> Result<()> {
        if n_elems == 0 || dst == src {
            return Ok(());
        }
        let mut c = Ink2ResidualAddArgs {
            partial_in: src,
            attn_out: 0,
            mlp_out: 0,
            partial_out: dst,
            n_elems: n_elems as i32,
            _pad: 0,
        };
        self.launch("ink2_residual_add_bf16", [(n_elems as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut c)
    }

    pub fn prefill(&mut self, ids: &[u32], capture_taps: bool) -> Result<u32> {
        if ids.is_empty() {
            bail!("prefill requires at least 1 token");
        }
        let vocab_cap = self.cfg.text.vocab_size;
        if let Some(&bad) = ids.iter().find(|&&t| (t as usize) >= vocab_cap) {
            bail!("prefill token id {bad} out of range (vocab_size={vocab_cap})");
        }
        if self.slot.pos + ids.len() > self.slot.ctx_cap {
            bail!("prefill pos {} + len {} exceeds ctx {}", self.slot.pos, ids.len(), self.slot.ctx_cap);
        }
        self.ctx.bind()?;
        let cap_taps = capture_taps && self.mtp.is_some();
        let mut cursor = 0usize;
        while cursor < ids.len() {
            let step = (ids.len() - cursor).min(self.chunk);
            let is_last = cursor + step == ids.len();
            let i32s: Vec<i32> = ids[cursor..cursor + step].iter().map(|&t| t as i32).collect();
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32s), &self.stream)?;
            if step * 4 > 64 * 1024 {
                self.stream.synchronize()?;
            }
            let h = self.cfg.text.hidden_size;
            let mut emb = Ink2EmbedArgs {
                tokens: self.scratch.d_tokens.ptr(),
                embed_w: self.weights.embed_w.ptr(),
                norm_w: self.weights.embed_norm_w.ptr(),
                out: self.scratch.d_partial.ptr(),
                num_tokens: step as i32,
                hidden: h as i32,
                eps: self.cfg.text.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_embed_lookup", [step as u32, 1, 1], [256, 1, 1], &mut emb)?;
            let start_pos = self.slot.pos;
            self.forward_post_embed_body(step, start_pos, false, true, false, cap_taps, usize::from(is_last))?;
            self.slot.pos += step;
            if cap_taps {
                if let Some(mtp) = self.mtp.as_ref() {
                    mtp.commit_taps(&mut self.slot, &self.scratch.d_captured_taps, step, &self.stream, &self.blas, &self.kernels)?;
                }
            }
            cursor += step;
        }
        self.argmax_row0()
    }

    pub(crate) fn launch_argmax_row0(&self) -> Result<()> {
        let v = self.cfg.text.vocab_size;
        let n = self.cfg.text.unpadded_vocab_size;
        let num_parts = 64.min(n.max(1));
        let mut vra = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: self.scratch.d_vocab_pvals.ptr(),
            part_idxs: self.scratch.d_vocab_pidxs.ptr(),
            out_tok: self.scratch.d_argmax_ids.ptr(),
            temp_ptr: 0,
            rng_ptr: 0,
            rows: 1,
            vocab_size: v as i32,
            unpadded_vocab: n as i32,
            num_parts: num_parts as i32,
        };
        self.launch("ink2_argmax_stage1", [1, num_parts as u32, 1], [256, 1, 1], &mut vra)?;
        self.launch("ink2_argmax_stage2", [1, 1, 1], [64, 1, 1], &mut vra)
    }

    pub(crate) fn argmax_row0(&self) -> Result<u32> {
        self.launch_argmax_row0()?;
        self.stream.synchronize()?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }

    fn decode_m1_device_body(&self) -> Result<()> {
        let h = self.cfg.text.hidden_size;
        let mut emb = Ink2EmbedArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: 1,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
        self.forward_post_embed_body(1, 0, true, true, false, false, 1)?;
        self.launch_argmax_row0()
    }

    /// CUDA-graphed single-token greedy decode step (`m = 1`).
    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        if (tok as usize) >= self.cfg.text.vocab_size {
            bail!("step_m1 token id {tok} out of range (vocab_size={})", self.cfg.text.vocab_size);
        }
        if pos + 1 > self.slot.ctx_cap {
            bail!("step_m1 pos {pos} + 1 exceeds ctx {}", self.slot.ctx_cap);
        }
        self.ctx.bind()?;
        let tok_i32 = tok as i32;
        let pos_i32 = pos as i32;
        self.scratch.d_tokens.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        self.slot.d_round_io.write_async(0, &pos_i32.to_le_bytes(), &self.stream)?;

        if let Some(exec) = self.slot.graph_decode_m1.as_ref() {
            exec.launch(&self.stream)?;
        } else if !self.slot.decode_m1_warmed {
            self.decode_m1_device_body()?;
            self.slot.decode_m1_warmed = true;
        } else {
            let captured = try_capture_graph(&self.stream, || self.decode_m1_device_body())?;
            self.slot.graph_decode_m1 = captured;
        }
        self.slot.pos = pos + 1;
        self.stream.synchronize()?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }

    /// Teacher-forced 1-token step returning `(argmax, softcapped_logits[..unpadded_vocab_size])`.
    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        let cap_taps = self.mtp.is_some() && self.slot.mtp_len == pos;
        self.step_logits_inner(tok, pos, cap_taps)
    }

    fn step_logits_inner(&mut self, tok: u32, pos: usize, capture_taps: bool) -> Result<(u32, Vec<f32>)> {
        if (tok as usize) >= self.cfg.text.vocab_size {
            bail!("step_logits token id {tok} out of range (vocab_size={})", self.cfg.text.vocab_size);
        }
        if pos + 1 > self.slot.ctx_cap {
            bail!("step_logits pos {pos} + 1 exceeds ctx {}", self.slot.ctx_cap);
        }
        self.ctx.bind()?;
        let tok_i32 = tok as i32;
        let pos_i32 = pos as i32;
        self.scratch.d_tokens.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        self.slot.d_round_io.write_async(0, &pos_i32.to_le_bytes(), &self.stream)?;
        let cap_taps = capture_taps && self.mtp.is_some();
        let h = self.cfg.text.hidden_size;
        let mut emb = Ink2EmbedArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: 1,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
        self.forward_post_embed_body(1, pos, true, true, false, cap_taps, 1)?;
        self.slot.pos = pos + 1;
        if cap_taps {
            if let Some(mtp) = self.mtp.as_ref() {
                mtp.commit_taps(&mut self.slot, &self.scratch.d_captured_taps, 1, &self.stream, &self.blas, &self.kernels)?;
            }
        }
        let pred = self.argmax_row0()?;
        let unpad = self.cfg.text.unpadded_vocab_size;
        let mut raw = vec![0u8; unpad * 4];
        self.scratch.d_logits.read(0, &mut raw)?;
        let logits: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok((pred, logits))
    }

    pub fn perturb_mtp_for_test(&mut self, favored: &[u32]) -> Result<()> {
        self.stream.synchronize()?;
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.perturb_for_test(&self.ctx, favored)?;
        }
        Ok(())
    }

    /// Test helper: run `bs = 8` verify rounds with caller-supplied draft continuations (`corrupt_every = 0` -> full 7/7 accepts;
    /// `corrupt_every = 3` -> partial `k = 2` rollback every round) to prove exact ShortConv & KV rollback on identical `m = 8` cuBLAS tiles.
    pub fn generate_scripted_bs8_for_test(
        &mut self,
        ids: &[u32],
        max_new: usize,
        truth: &[u32],
        corrupt_every: usize,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        if !self.has_mtp() {
            bail!("generate_scripted_bs8_for_test requires MTP loaded (load_mtp = true)");
        }
        let mut stats = CudaSpecStats::default();
        let mut anchor = self.prefill(ids, self.mtp.is_some())?;
        let mut out = vec![anchor];
        let bs = self.cfg.mtp.as_ref().map_or(8, |m| m.block_size);
        let gamma = bs - 1;

        while out.len() + 1 < max_new && self.slot.pos + bs <= self.slot.ctx_cap {
            self.ctx.bind()?;
            let mut blk = vec![anchor as i32; bs];
            for j in 0..gamma {
                let idx = out.len() + j;
                let mut cand = truth.get(idx).copied().unwrap_or(0);
                if corrupt_every > 0 && (j + 1) % corrupt_every == 0 {
                    cand = (cand + 1) % (self.cfg.text.unpadded_vocab_size as u32);
                }
                blk[1 + j] = cand as i32;
            }
            let mut upload_hdr = Vec::with_capacity(2 + bs);
            upload_hdr.push(self.slot.pos as i32);
            upload_hdr.push(self.slot.mtp_len as i32);
            upload_hdr.extend_from_slice(&blk);
            self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&upload_hdr), &self.stream)?;

            if let Some(exec) = self.slot.graph_verify_bs8.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.slot.verify_warmed {
                self.verify_bs8_device_body(bs)?;
                self.slot.verify_warmed = true;
            } else {
                self.slot.graph_verify_bs8 = try_capture_graph(&self.stream, || self.verify_bs8_device_body(bs))?;
            }
            self.stream.synchronize()?;

            let mut raw_ids = vec![0u8; bs * 4];
            self.slot.d_round_io.read(8 + bs * 4, &mut raw_ids)?;
            let preds: Vec<u32> = raw_ids.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32).collect();

            stats.rounds += 1;
            stats.drafted += gamma;
            let mut n_acc = 0usize;
            for j in 0..gamma {
                if preds[j] == blk[1 + j] as u32 {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            stats.accepted += n_acc;

            let mut emitted = 0usize;
            let mut done = false;
            for j in 0..n_acc {
                out.push(blk[1 + j] as u32);
                emitted += 1;
                if out.len() >= max_new {
                    done = true;
                    break;
                }
            }
            if !done {
                let bonus = preds[n_acc];
                out.push(bonus);
                emitted += 1;
                anchor = bonus;
                if out.len() >= max_new {
                    done = true;
                }
            }
            self.commit_verify_round(emitted)?;
            if done {
                break;
            }
        }
        while out.len() < max_new && self.slot.pos < self.slot.ctx_cap {
            let pos = self.slot.pos;
            anchor = self.step_m1(anchor, pos)?;
            out.push(anchor);
        }
        Ok((out, stats))
    }

    fn verify_bs8_device_body(&self, bs: usize) -> Result<()> {
        let h = self.cfg.text.hidden_size;
        let v = self.cfg.text.vocab_size;
        let n_unpad = self.cfg.text.unpadded_vocab_size;
        let num_parts = 64.min(n_unpad.max(1));
        let mut emb = Ink2EmbedArgs {
            tokens: self.slot.draft_toks_ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: bs as i32,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [bs as u32, 1, 1], [256, 1, 1], &mut emb)?;
        self.forward_post_embed_body(bs, 0, true, false, true, true, bs)?;
        let mut vra = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: self.scratch.d_vocab_pvals.ptr(),
            part_idxs: self.scratch.d_vocab_pidxs.ptr(),
            out_tok: self.slot.spec_argmax_ptr(bs),
            temp_ptr: 0,
            rng_ptr: 0,
            rows: bs as i32,
            vocab_size: v as i32,
            unpadded_vocab: n_unpad as i32,
            num_parts: num_parts as i32,
        };
        self.launch("ink2_argmax_stage1", [bs as u32, num_parts as u32, 1], [256, 1, 1], &mut vra)?;
        self.launch("ink2_argmax_stage2", [bs as u32, 1, 1], [64, 1, 1], &mut vra)
    }

    fn spec_round_device_body(&self, bs: usize) -> Result<()> {
        self.mtp.as_ref().unwrap().propose_device_body(
            &self.slot,
            &self.weights,
            self.cfg.text.rms_norm_eps,
            &self.stream,
            &self.blas,
            &self.kernels,
        )?;
        self.verify_bs8_device_body(bs)
    }

    fn commit_verify_round_device_body(&self, committed: usize, use_mtp_pos_ptr: bool) -> Result<()> {
        let t_cfg = &self.cfg.text;
        let h = t_cfg.hidden_size;
        let kv_dim = t_cfg.num_key_value_heads * t_cfg.head_dim;
        let sconv_count = (t_cfg.num_visits() * 4) as i32;
        let mut sc = Ink2SconvCommitArgs {
            verify_x: self.slot.d_sconv_ptrs.ptr(),
            cache: 0,
            accepted: committed as i32,
            dim: h as i32,
            kernel: t_cfg.sconv_kernel_size as i32,
            _pad: ((kv_dim as i32) << 16) | sconv_count,
        };
        self.launch(
            "ink2_sconv_commit_batched",
            [(h.max(kv_dim) as u32).div_ceil(256), sconv_count as u32, 1],
            [256, 1, 1],
            &mut sc,
        )?;
        if let Some(mtp) = self.mtp.as_ref() {
            mtp.commit_taps_device_body(
                &self.slot,
                &self.scratch.d_captured_taps,
                committed,
                use_mtp_pos_ptr,
                &self.stream,
                &self.blas,
                &self.kernels,
            )?;
        }
        Ok(())
    }

    fn commit_verify_round(&mut self, committed: usize) -> Result<()> {
        if committed == 0 {
            return Ok(());
        }
        let can_graph = (1..=8).contains(&committed)
            && self.mtp.as_ref().is_none_or(|m| m.can_graph_commit(committed));
        if can_graph {
            let idx = committed - 1;
            if let Some(exec) = self.slot.graph_commit[idx].as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.slot.commit_warmed[idx] {
                self.commit_verify_round_device_body(committed, true)?;
                self.slot.commit_warmed[idx] = true;
            } else {
                self.slot.graph_commit[idx] = try_capture_graph(&self.stream, || {
                    self.commit_verify_round_device_body(committed, true)
                })?;
            }
            self.slot.pos += committed;
            if self.mtp.is_some() && !self.slot.mtp_layers.is_empty() {
                self.slot.mtp_len += committed;
            }
            return Ok(());
        }
        self.commit_verify_round_device_body(committed, false)?;
        self.slot.pos += committed;
        if self.mtp.is_some() && !self.slot.mtp_layers.is_empty() {
            self.slot.mtp_len += committed;
        }
        Ok(())
    }

    /// Generate up to `max_new` tokens using 8-token DSpark speculative verify+draft when greedy & MTP loaded,
    /// falling back cleanly to `m = 1` near `ctx` limits, when `--no-draft`, or when `temp > 0.0`.
    pub fn generate_stream(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let mut stats = CudaSpecStats::default();
        if ids.is_empty() || max_new == 0 {
            return Ok((Vec::new(), stats));
        }
        let vocab_cap = self.cfg.text.vocab_size;
        if let Some(&bad) = ids.iter().find(|&&t| (t as usize) >= vocab_cap) {
            bail!("prompt token id {bad} out of range (vocab_size={vocab_cap})");
        }
        if self.slot.pos + ids.len() > self.slot.ctx_cap {
            bail!("prompt pos {} + len {} exceeds ctx {}", self.slot.pos, ids.len(), self.slot.ctx_cap);
        }
        let greedy = sample.is_none_or(|(sc, _)| sc.temp <= 0.0);
        let use_spec = greedy && self.mtp.is_some() && self.slot.mtp_len == self.slot.pos;
        let mut rng = sample.map_or(1u64, |(_, seed)| seed.max(1));

        let t_pre = std::time::Instant::now();
        let mut anchor = if greedy {
            self.prefill(ids, use_spec)?
        } else {
            if ids.len() > 1 {
                let _ = self.prefill(&ids[..ids.len() - 1], false)?;
            }
            let pos = self.slot.pos;
            let (_, logits) = self.step_logits_inner(ids[ids.len() - 1], pos, false)?;
            sample_host_logits(&logits, sample.unwrap().0, &mut rng)
        };
        stats.prefill_secs = t_pre.elapsed().as_secs_f64();

        let mut out = Vec::with_capacity(max_new);
        out.push(anchor);
        if !sink(anchor) || out.len() >= max_new || self.slot.pos >= self.slot.ctx_cap {
            return Ok((out, stats));
        }

        let bs = self.cfg.mtp.as_ref().map_or(8, |m| m.block_size);
        let gamma = bs.saturating_sub(1);

        while out.len() < max_new && self.slot.pos < self.slot.ctx_cap {
            let rem_toks = max_new - out.len();
            let rem_ctx = self.slot.ctx_cap - self.slot.pos;

            if !use_spec || rem_toks <= 1 || rem_ctx < bs || (anchor as usize) >= self.cfg.text.unpadded_vocab_size {
                let t_v = std::time::Instant::now();
                let pos = self.slot.pos;
                let tok = if greedy {
                    self.step_m1(anchor, pos)?
                } else {
                    let (_, logits) = self.step_logits_inner(anchor, pos, false)?;
                    sample_host_logits(&logits, sample.unwrap().0, &mut rng)
                };
                stats.verify_secs += t_v.elapsed().as_secs_f64();
                out.push(tok);
                if !sink(tok) {
                    break;
                }
                anchor = tok;
                continue;
            }

            self.ctx.bind()?;
            let t_v = std::time::Instant::now();
            let hdr = [self.slot.pos as i32, self.slot.mtp_len as i32, anchor as i32];
            self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&hdr), &self.stream)?;

            if let Some(exec) = self.slot.graph_spec_round.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.slot.spec_round_warmed {
                self.spec_round_device_body(bs)?;
                self.slot.spec_round_warmed = true;
            } else {
                self.slot.graph_spec_round = try_capture_graph(&self.stream, || self.spec_round_device_body(bs))?;
            }
            self.stream.synchronize()?;

            let mut raw_stack = [0u8; 64];
            let mut raw_vec;
            let raw_io: &[u8] = if bs * 8 <= 64 {
                self.slot.d_round_io.read(8, &mut raw_stack[..bs * 8])?;
                &raw_stack[..bs * 8]
            } else {
                raw_vec = vec![0u8; bs * 8];
                self.slot.d_round_io.read(8, &mut raw_vec)?;
                &raw_vec
            };
            let drafts: Vec<u32> = raw_io[4..bs * 4]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                .collect();
            let preds: Vec<u32> = raw_io[bs * 4..bs * 8]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                .collect();

            stats.rounds += 1;
            stats.drafted += gamma;

            let mut n_acc = 0usize;
            for i in 0..gamma {
                if preds[i] == drafts[i] {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            stats.accepted += n_acc;

            let mut emitted_this_round = 0usize;
            let mut stopped = false;
            for &d in &drafts[..n_acc] {
                out.push(d);
                emitted_this_round += 1;
                if !sink(d) || out.len() >= max_new {
                    stopped = true;
                    break;
                }
            }
            if !stopped {
                let bonus = preds[n_acc];
                out.push(bonus);
                emitted_this_round += 1;
                if !sink(bonus) || out.len() >= max_new {
                    stopped = true;
                }
                anchor = bonus;
            }
            self.commit_verify_round(emitted_this_round)?;
            stats.verify_secs += t_v.elapsed().as_secs_f64();
            if stopped {
                break;
            }
        }
        Ok((out, stats))
    }

    pub(crate) fn forward_post_embed_body(
        &self,
        n_rows: usize,
        start_pos: usize,
        use_pos_ptr: bool,
        commit_conv: bool,
        save_verify_conv: bool,
        capture_taps: bool,
        logit_tail_rows: usize,
    ) -> Result<()> {
        let t_cfg = self.cfg.text.clone();
        let h = t_cfg.hidden_size;
        let tap_visits: Vec<usize> = if capture_taps && self.mtp.is_some() {
            self.cfg.mtp.as_ref().map(|m| m.target_layer_ids.clone()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut next_tap_slot = 0usize;
        let row_elems_h = n_rows * h;
        let mut num_blocks = 0usize;

        if let Some(lc) = t_cfg.loop_config.clone() {
            for l in 0..lc.core_start {
                if tap_visits.get(next_tap_slot) == Some(&l) {
                    self.copy_bf16_device(self.scratch.d_captured_taps[next_tap_slot].ptr(), self.scratch.d_partial.ptr(), row_elems_h)?;
                    next_tap_slot += 1;
                }
                self.run_layer_gpu(l, l, n_rows, start_pos, use_pos_ptr, &mut num_blocks, 0, commit_conv, save_verify_conv)?;
            }

            let prelude_blocks_len = num_blocks;
            self.copy_bf16_device(self.scratch.d_prelude_partial.ptr(), self.scratch.d_partial.ptr(), row_elems_h)?;
            for bi in 0..prelude_blocks_len {
                self.copy_bf16_device(self.scratch.d_prelude_blocks[bi].ptr(), self.scratch.d_blocks[bi].ptr(), row_elems_h)?;
            }

            let mut bank_len = 0usize;
            for pass_idx in 0..lc.num_passes {
                if pass_idx > 0 {
                    bank_len = 0;
                    for bi in (prelude_blocks_len + 1)..num_blocks {
                        self.copy_bf16_device(self.scratch.d_bank[bank_len].ptr(), self.scratch.d_blocks[bi].ptr(), row_elems_h)?;
                        bank_len += 1;
                    }
                    self.copy_bf16_device(self.scratch.d_bank[bank_len].ptr(), self.scratch.d_partial.ptr(), row_elems_h)?;
                    bank_len += 1;

                    self.copy_bf16_device(self.scratch.d_partial.ptr(), self.scratch.d_prelude_partial.ptr(), row_elems_h)?;
                    for bi in 0..prelude_blocks_len {
                        self.copy_bf16_device(self.scratch.d_blocks[bi].ptr(), self.scratch.d_prelude_blocks[bi].ptr(), row_elems_h)?;
                    }
                    num_blocks = prelude_blocks_len;
                }

                for l in lc.core_start..lc.core_end {
                    let visit = t_cfg.visit_index(l, pass_idx);
                    if tap_visits.get(next_tap_slot) == Some(&visit) {
                        self.copy_bf16_device(self.scratch.d_captured_taps[next_tap_slot].ptr(), self.scratch.d_partial.ptr(), row_elems_h)?;
                        next_tap_slot += 1;
                    }
                    self.run_layer_gpu(
                        l,
                        visit,
                        n_rows,
                        start_pos,
                        use_pos_ptr,
                        &mut num_blocks,
                        if pass_idx > 0 { bank_len } else { 0 },
                        commit_conv,
                        save_verify_conv,
                    )?;
                }
            }

            for l in lc.core_end..t_cfg.num_hidden_layers {
                let visit = t_cfg.visit_index(l, 0);
                if tap_visits.get(next_tap_slot) == Some(&visit) {
                    self.copy_bf16_device(self.scratch.d_captured_taps[next_tap_slot].ptr(), self.scratch.d_partial.ptr(), row_elems_h)?;
                    next_tap_slot += 1;
                }
                self.run_layer_gpu(l, visit, n_rows, start_pos, use_pos_ptr, &mut num_blocks, 0, commit_conv, save_verify_conv)?;
            }
        } else {
            for l in 0..t_cfg.num_hidden_layers {
                if tap_visits.get(next_tap_slot) == Some(&l) {
                    self.copy_bf16_device(self.scratch.d_captured_taps[next_tap_slot].ptr(), self.scratch.d_partial.ptr(), row_elems_h)?;
                    next_tap_slot += 1;
                }
                self.run_layer_gpu(l, l, n_rows, start_pos, use_pos_ptr, &mut num_blocks, 0, commit_conv, save_verify_conv)?;
            }
        }

        let num_visits = t_cfg.num_visits();
        let need_tap_final = tap_visits.get(next_tap_slot) == Some(&num_visits);
        let tail_logits = logit_tail_rows.min(n_rows).min(self.scratch.max_logit_rows);

        if need_tap_final || tail_logits > 0 {
            let norm_rows = if need_tap_final { n_rows } else { tail_logits };
            let src_row_off = ((n_rows - norm_rows) * h * 2) as u64;
            let mut sources = [0u64; 10];
            for bi in 0..num_blocks {
                sources[bi] = self.scratch.d_blocks[bi].ptr() + src_row_off;
            }
            sources[num_blocks] = self.scratch.d_partial.ptr() + src_row_off;
            let final_dst = if need_tap_final {
                self.scratch.d_captured_taps[next_tap_slot].ptr()
            } else {
                self.scratch.d_final_norm.ptr()
            };
            let mut out_arn = Ink2AttnResNormArgs {
                sources,
                partial_addend: 0,
                queries: self.weights.output_query_scaled.ptr(),
                norm_weights: [self.weights.norm_w.ptr(), 0, 0],
                norm_outs: [final_dst, 0, 0],
                num_sources: (num_blocks + 1) as i32,
                n_q: 1,
                tokens: norm_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                norm_eps: t_cfg.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_attn_res_rmsnorm_fwd", [norm_rows as u32, 1, 1], [256, 1, 1], &mut out_arn)?;

            if tail_logits > 0 {
                let unembed_in = final_dst + ((norm_rows - tail_logits) * h * 2) as u64;
                let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
                let fused_softcap = self.weights.unembed_w.as_ref().gemm_softcap_f32_ex(
                    &self.blas,
                    &self.kernels,
                    &self.stream,
                    unembed_in,
                    self.scratch.d_logits.ptr(),
                    tail_logits,
                    t_cfg.vocab_size,
                    h,
                    t_cfg.final_logit_softcapping,
                    t_cfg.unpadded_vocab_size,
                    mx_scr,
                )?;
                if !fused_softcap {
                    let total_logits = (tail_logits * t_cfg.vocab_size) as u32;
                    let mut sc_args = Ink2SoftcapLogitsArgs {
                        raw_logits: self.scratch.d_logits.ptr(),
                        out_logits: self.scratch.d_logits.ptr(),
                        tokens: tail_logits as i32,
                        vocab_size: t_cfg.vocab_size as i32,
                        unpadded_vocab: t_cfg.unpadded_vocab_size as i32,
                        input_is_bf16: 0,
                        softcap: t_cfg.final_logit_softcapping,
                        _pad: 0,
                    };
                    self.launch("ink2_softcap_logits", [total_logits.div_ceil(256), 1, 1], [256, 1, 1], &mut sc_args)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_gpu(
        &self,
        layer_id: usize,
        visit: usize,
        n_rows: usize,
        start_pos: usize,
        use_pos_ptr: bool,
        num_blocks: &mut usize,
        bank_len: usize,
        commit_conv: bool,
        save_verify_conv: bool,
    ) -> Result<()> {
        let t_cfg = &self.cfg.text;
        let h = t_cfg.hidden_size;
        let q_dim = t_cfg.num_attention_heads * t_cfg.head_dim;
        let kv_dim = t_cfg.num_key_value_heads * t_cfg.head_dim;
        let lw: &DevLayerWeights = &self.weights.layers[layer_id];
        let is_local = lw.is_local;
        let stream_f32_bytes = (n_rows * h * 4) as u64;

        let has_blocks = *num_blocks > 0;
        let same_qkv_src: bool;
        if bank_len > 0 && lw.controllers.is_some() && t_cfg.loop_config.is_some() {
            let ctrls = lw.controllers.as_ref().unwrap();
            let lc = t_cfg.loop_config.as_ref().unwrap();
            same_qkv_src = false;
            let mut sources = [0u64; 10];
            for bi in 0..*num_blocks {
                sources[bi] = self.scratch.d_blocks[bi].ptr();
            }
            sources[*num_blocks] = self.scratch.d_partial.ptr();
            let c_idx = layer_id - lc.core_start;
            let n_dest_q = if is_local { 1 } else { 3 };
            let d0 = self.scratch.d_ares_f32.ptr();
            let dests = if is_local { [d0, d0, d0] } else { [d0, d0 + stream_f32_bytes, d0 + 2 * stream_f32_bytes] };
            let m0 = self.scratch.d_loop_msgs_f32.ptr();
            let norms = if is_local {
                let an = lw.attn_norm.as_ref().unwrap().ptr();
                [an, an, an]
            } else {
                [
                    lw.q_input_norm.as_ref().unwrap().ptr(),
                    lw.k_input_norm.as_ref().unwrap().ptr(),
                    lw.v_input_norm.as_ref().unwrap().ptr(),
                ]
            };
            let mut cba = Ink2CtrlBatchArgs {
                dests,
                msgs: [m0, m0 + stream_f32_bytes, m0 + 2 * stream_f32_bytes],
                down_ws: [ctrls[0].down.ptr(), ctrls[1].down.ptr(), ctrls[2].down.ptr()],
                gain_ws: [ctrls[0].gain.ptr(), ctrls[1].gain.ptr(), ctrls[2].gain.ptr()],
                forget_ws: [ctrls[0].forget.ptr(), ctrls[1].forget.ptr(), ctrls[2].forget.ptr()],
                norm_ws: norms,
                norm_cats: self.scratch.d_ctrl_norm_cat.ptr(),
                scratch_hs: self.scratch.d_ctrl_lat.ptr(),
                ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                norm_outs: [self.scratch.d_q_src.ptr(), self.scratch.d_k_src.ptr(), self.scratch.d_v_src.ptr()],
                tokens: n_rows as i32,
                hidden: h as i32,
                rank: lc.gate_rank as i32,
                n_mods: 3,
                ctrl_eps: t_cfg.rms_norm_eps,
                norm_eps: t_cfg.rms_norm_eps,
            };

            let mut bank_srcs = [0u64; 4];
            for (bi, dst) in bank_srcs.iter_mut().enumerate().take(bank_len) {
                *dst = self.scratch.d_bank[bi].ptr();
            }
            let mut dual = Ink2AttnResDualNormCatArgs {
                dest_sources: sources,
                dest_addend: 0,
                dest_queries: self.weights.attn_queries_scaled[layer_id - 1].ptr(),
                bank_sources: bank_srcs,
                msg_queries: self.weights.loop_attn_kv_queries[c_idx].ptr(),
                dest_out: self.scratch.d_ares_f32.ptr(),
                msg_out: self.scratch.d_loop_msgs_f32.ptr(),
                norm_cats_out: self.scratch.d_ctrl_norm_cat.ptr(),
                num_dest_sources: (*num_blocks + 1) as i32,
                num_bank_sources: bank_len as i32,
                n_dest_q,
                n_mods: 3,
                tokens: n_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                ctrl_eps: t_cfg.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_attn_res_dual_norm_cat", [n_rows as u32, 2, 1], [256, 1, 1], &mut dual)?;

            if n_rows > 128 {
                let nc_bytes = (n_rows * 2 * h * 2) as u64;
                let sh_bytes = (n_rows * lc.gate_rank * 2) as u64;
                let gf_bytes = (n_rows * h * 4) as u64;
                for mi in 0..3 {
                    let nc_ptr = self.scratch.d_ctrl_norm_cat.ptr() + (mi as u64) * nc_bytes;
                    let sh_ptr = self.scratch.d_ctrl_lat.ptr() + (mi as u64) * sh_bytes;
                    self.blas.gemm_bf16_to_bf16(nc_ptr, cba.down_ws[mi], sh_ptr, n_rows, lc.gate_rank, 2 * h)?;
                    self.blas.gemm_bf16_to_f32(sh_ptr, cba.gain_ws[mi], self.scratch.d_ctrl_out_f32.ptr(), n_rows, h, lc.gate_rank)?;
                    self.blas.gemm_bf16_to_f32(sh_ptr, cba.forget_ws[mi], self.scratch.d_ctrl_out_f32.ptr() + gf_bytes, n_rows, h, lc.gate_rank)?;
                    let mut ap = Ink2CtrlBatchArgs {
                        dests: [cba.dests[mi], 0, 0],
                        msgs: [cba.msgs[mi], 0, 0],
                        norm_ws: [cba.norm_ws[mi], 0, 0],
                        ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                        norm_outs: [cba.norm_outs[mi], 0, 0],
                        tokens: n_rows as i32,
                        hidden: h as i32,
                        rank: lc.gate_rank as i32,
                        n_mods: 1,
                        ctrl_eps: t_cfg.rms_norm_eps,
                        norm_eps: t_cfg.rms_norm_eps,
                        ..Default::default()
                    };
                    self.launch("ink2_ctrl_apply_gates_rmsnorm", [n_rows as u32, 1, 1], [256, 1, 1], &mut ap)?;
                }
            } else if h <= 4096 {
                self.launch("ink2_ctrl_down_batched", [n_rows as u32, (lc.gate_rank as u32).div_ceil(8), 3], [256, 1, 1], &mut cba)?;
                self.launch("ink2_ctrl_up_rmsnorm_batched", [n_rows as u32, 1, 3], [256, 1, 1], &mut cba)?;
            } else {
                self.launch("ink2_ctrl_down_batched", [n_rows as u32, (lc.gate_rank as u32).div_ceil(8), 3], [256, 1, 1], &mut cba)?;
                self.launch("ink2_ctrl_up_batched", [n_rows as u32, (h as u32).div_ceil(16), 3], [256, 1, 1], &mut cba)?;
                self.launch("ink2_rms_norm_batched3", [n_rows as u32, 1, 3], [256, 1, 1], &mut cba)?;
            }
        } else if has_blocks {
            let mut sources = [0u64; 10];
            for bi in 0..*num_blocks {
                sources[bi] = self.scratch.d_blocks[bi].ptr();
            }
            sources[*num_blocks] = self.scratch.d_partial.ptr();
            same_qkv_src = is_local;
            let (norm_ws, norm_outs, n_q) = if is_local {
                ([lw.attn_norm.as_ref().unwrap().ptr(), 0, 0], [self.scratch.d_q_src.ptr(), 0, 0], 1)
            } else {
                (
                    [
                        lw.q_input_norm.as_ref().unwrap().ptr(),
                        lw.k_input_norm.as_ref().unwrap().ptr(),
                        lw.v_input_norm.as_ref().unwrap().ptr(),
                    ],
                    [self.scratch.d_q_src.ptr(), self.scratch.d_k_src.ptr(), self.scratch.d_v_src.ptr()],
                    3,
                )
            };
            let mut arn = Ink2AttnResNormArgs {
                sources,
                partial_addend: 0,
                queries: self.weights.attn_queries_scaled[layer_id - 1].ptr(),
                norm_weights: norm_ws,
                norm_outs,
                num_sources: (*num_blocks + 1) as i32,
                n_q,
                tokens: n_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                norm_eps: t_cfg.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_attn_res_rmsnorm_fwd", [n_rows as u32, 1, 1], [256, 1, 1], &mut arn)?;
        } else if is_local {
            same_qkv_src = true;
            let mut rn = Ink2RmsNormArgs {
                x: self.scratch.d_partial.ptr(),
                weight: lw.attn_norm.as_ref().unwrap().ptr(),
                out: self.scratch.d_q_src.ptr(),
                rows: n_rows as i32,
                dim: h as i32,
                eps: t_cfg.rms_norm_eps,
                input_is_f32: 0,
            };
            self.launch("ink2_rms_norm_bf16", [n_rows as u32, 1, 1], [256, 1, 1], &mut rn)?;
        } else {
            same_qkv_src = false;
            let mut cba = Ink2CtrlBatchArgs {
                norm_cats: self.scratch.d_partial.ptr(),
                ctrl_outs: 0,
                norm_ws: [
                    lw.q_input_norm.as_ref().unwrap().ptr(),
                    lw.k_input_norm.as_ref().unwrap().ptr(),
                    lw.v_input_norm.as_ref().unwrap().ptr(),
                ],
                norm_outs: [self.scratch.d_q_src.ptr(), self.scratch.d_k_src.ptr(), self.scratch.d_v_src.ptr()],
                tokens: n_rows as i32,
                hidden: h as i32,
                n_mods: 3,
                norm_eps: t_cfg.rms_norm_eps,
                ..Default::default()
            };
            self.launch("ink2_rms_norm_batched3", [n_rows as u32, 1, 3], [256, 1, 1], &mut cba)?;
        }

        let k_src_ptr = if same_qkv_src { self.scratch.d_q_src.ptr() } else { self.scratch.d_k_src.ptr() };
        let v_src_ptr = if same_qkv_src { self.scratch.d_q_src.ptr() } else { self.scratch.d_v_src.ptr() };
        let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
        if same_qkv_src {
            lw.q_all_pack.as_ref().gemm_bf16_ex(&self.blas, &self.kernels, &self.stream, self.scratch.d_q_src.ptr(), self.scratch.d_qpack_tmp.ptr(), n_rows, lw.full_pack_rows, h, mx_scr)?;
        } else {
            lw.q_all_pack.as_ref().gemm_bf16_ex(&self.blas, &self.kernels, &self.stream, self.scratch.d_q_src.ptr(), self.scratch.d_qpack_tmp.ptr(), n_rows, lw.q_only_pack_rows, h, mx_scr)?;
            lw.q_all_pack.slice_rows(lw.wk_row_offset, h).gemm_bf16_ex(&self.blas, &self.kernels, &self.stream, k_src_ptr, self.scratch.d_k_raw.ptr(), n_rows, lw.kv_pack_rows, h, mx_scr)?;
            lw.q_all_pack.slice_rows(lw.wv_row_offset, h).gemm_bf16_ex(&self.blas, &self.kernels, &self.stream, v_src_ptr, self.scratch.d_v_raw.ptr(), n_rows, lw.kv_pack_rows, h, mx_scr)?;
        }

        let vslot = &self.slot.visits[visit];
        let pos_ptr = if use_pos_ptr { self.slot.pos_ptr() } else { 0 };
        let log_floor = if !is_local { t_cfg.log_scaling_n_floor.unwrap_or(0) as i32 } else { 0 };
        let (save_k_ptr, save_v_ptr) = if save_verify_conv {
            (self.scratch.verify_conv_ptrs[visit][0], self.scratch.verify_conv_ptrs[visit][1])
        } else if commit_conv && same_qkv_src {
            (self.scratch.d_k_raw.ptr(), self.scratch.d_v_raw.ptr())
        } else {
            (0, 0)
        };

        let mut prep = Ink2AttnPrepArgs {
            qpack: self.scratch.d_qpack_tmp.ptr(),
            k_in: if same_qkv_src { 0 } else { self.scratch.d_k_raw.ptr() },
            v_in: if same_qkv_src { 0 } else { self.scratch.d_v_raw.ptr() },
            q_scale: lw.q_clip_scale.ptr(),
            rel_scale: lw.rel_clip_scale.ptr(),
            k_sconv_w: lw.k_sconv_w.ptr(),
            v_sconv_w: lw.v_sconv_w.ptr(),
            k_dyn_w: 0,
            v_dyn_w: 0,
            k_conv_cache: vslot.k_conv_ptr,
            v_conv_cache: vslot.v_conv_ptr,
            pos_ptr,
            q_clipped: self.scratch.d_q_clip.ptr(),
            r_clipped: self.scratch.d_r_clip.ptr(),
            gate_out: self.scratch.d_gate_raw.ptr(),
            sink_out: self.scratch.d_sink_raw.ptr(),
            save_k: save_k_ptr,
            save_v: save_v_ptr,
            k_cache: vslot.k_ptr,
            v_cache: vslot.v_ptr,
            tokens: n_rows as i32,
            n_heads: t_cfg.num_attention_heads as i32,
            n_kv_heads: t_cfg.num_key_value_heads as i32,
            head_dim: t_cfg.head_dim as i32,
            d_rel: t_cfg.d_rel as i32,
            kernel: t_cfg.sconv_kernel_size as i32,
            is_dynamic: i32::from(!is_local),
            has_packed_kv: i32::from(same_qkv_src),
            start_pos: start_pos as i32,
            log_floor,
            cache_is_ring: vslot.cache_mode,
            cache_cap: vslot.cache_cap as i32,
            log_alpha: t_cfg.log_scaling_alpha,
            qk_clip: t_cfg.qk_l2_clip_threshold,
            rel_clip: t_cfg.rel_l2_clip_threshold,
            clip_eps: 1e-6,
            rms_eps: t_cfg.rms_norm_eps,
            _pad: 0,
        };
        self.launch(
            "ink2_attn_prep_fused",
            [n_rows as u32, (t_cfg.num_attention_heads + t_cfg.num_key_value_heads) as u32, 1],
            [128, 1, 1],
            &mut prep,
        )?;

        if commit_conv {
            let sconv_in_stride = if same_qkv_src { 0 } else { lw.kv_pack_rows as i32 };
            let mut kc = Ink2SconvCommitArgs {
                verify_x: self.scratch.d_k_raw.ptr(),
                cache: vslot.k_conv_ptr,
                accepted: n_rows as i32,
                dim: kv_dim as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                _pad: sconv_in_stride,
            };
            self.launch("ink2_sconv_commit", [(kv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut kc)?;
            let mut vc = Ink2SconvCommitArgs {
                verify_x: self.scratch.d_v_raw.ptr(),
                cache: vslot.v_conv_ptr,
                accepted: n_rows as i32,
                dim: kv_dim as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                _pad: sconv_in_stride,
            };
            self.launch("ink2_sconv_commit", [(kv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut vc)?;
        }

        let fast_gqa = t_cfg.head_dim == 128 && t_cfg.d_rel <= 32 && lw.rel_extent <= 1024;
        let group = t_cfg.num_attention_heads / t_cfg.num_key_value_heads;
        let mut gqa = Ink2GqaArgs {
            q_clipped: self.scratch.d_q_clip.ptr(),
            k_conv: 0,
            v_conv: 0,
            r_clipped: self.scratch.d_r_clip.ptr(),
            rel_proj: lw.rel_proj.ptr(),
            gate_raw: self.scratch.d_gate_raw.ptr(),
            sink_raw: self.scratch.d_sink_raw.ptr(),
            k_cache: vslot.k_ptr,
            v_cache: vslot.v_ptr,
            out: self.scratch.d_gqa_out.ptr(),
            pos_ptr,
            start_pos: start_pos as i32,
            tokens: n_rows as i32,
            n_heads: t_cfg.num_attention_heads as i32,
            n_kv_heads: t_cfg.num_key_value_heads as i32,
            head_dim: t_cfg.head_dim as i32,
            d_rel: t_cfg.d_rel as i32,
            rel_extent: lw.rel_extent as i32,
            is_local: i32::from(is_local),
            sliding_window: t_cfg.sliding_window_size as i32,
            cache_is_ring: vslot.cache_mode,
            cache_cap: vslot.cache_cap as i32,
            qk_clip: t_cfg.qk_l2_clip_threshold,
            rms_eps: t_cfg.rms_norm_eps,
            _pad: if fast_gqa { 1 } else { 2 },
        };
        if fast_gqa && t_cfg.d_rel <= 16 && n_rows >= 64 {
            let use_fp8_fa = self.opts.fp8_prefill_attn_auto
                && !is_local
                && vslot.cache_mode == 2
                && group == 3
                && (start_pos + n_rows > FP8_PREFILL_ATTN_KEY_THRESHOLD || self.force_fp8_prefill_attn);
            if use_fp8_fa {
                self.launch(
                    "ink2_gqa_prefill_fp8_tc",
                    [(n_rows as u32).div_ceil(64), t_cfg.num_key_value_heads as u32, 1],
                    [384, 1, 1],
                    &mut gqa,
                )?;
            } else if group == 3 {
                self.launch(
                    "ink2_gqa_prefill_tc",
                    [(n_rows as u32).div_ceil(64), t_cfg.num_key_value_heads as u32, 1],
                    [384, 1, 1],
                    &mut gqa,
                )?;
            } else {
                self.launch(
                    "ink2_gqa_prefill_tc",
                    [(n_rows as u32).div_ceil(64), t_cfg.num_attention_heads as u32, 1],
                    [128, 1, 1],
                    &mut gqa,
                )?;
            }
        } else if fast_gqa && group == 3 && t_cfg.d_rel <= 16 && n_rows * group <= 64 && (use_pos_ptr || start_pos + n_rows >= 256) {
            let num_splits: u32 = if is_local { 8 } else { 32 };
            gqa.k_conv = self.scratch.d_part.ptr();
            gqa._pad = num_splits as i32;
            self.launch("ink2_gqa_verify_tc_splitk", [t_cfg.num_key_value_heads as u32, num_splits, 1], [128, 1, 1], &mut gqa)?;
            self.launch("ink2_gqa_splitk_reduce", [n_rows as u32, t_cfg.num_attention_heads as u32, 1], [128, 1, 1], &mut gqa)?;
        } else {
            self.launch("ink2_gqa_rel_sink_fwd", [n_rows as u32, t_cfg.num_attention_heads as u32, 1], [if fast_gqa { 256 } else { 128 }, 1, 1], &mut gqa)?;
        }

        crate::weights::launch_bf16_linear(
            &self.blas,
            &self.kernels,
            &self.stream,
            self.scratch.d_gqa_out.ptr(),
            lw.wo.ptr(),
            self.scratch.d_attn_proj.ptr(),
            n_rows,
            h,
            q_dim,
        )?;

        let mut as2d = Ink2Sconv2dArgs {
            x: self.scratch.d_attn_proj.ptr(),
            weight: lw.attn_sconv_w.ptr(),
            cache: vslot.attn_conv_ptr,
            out: self.scratch.d_attn_out.ptr(),
            save_x: if save_verify_conv { self.scratch.verify_conv_ptrs[visit][2] } else { 0 },
            partial_prev: 0,
            attn_in: 0,
            partial_out: 0,
            save_block_out: 0,
            tokens: n_rows as i32,
            dim: h as i32,
            kernel: t_cfg.sconv_kernel_size as i32,
            is_boundary: 0,
        };
        self.launch("ink2_sconv_2d_fwd", [n_rows as u32, (h as u32).div_ceil(256), 1], [256, 1, 1], &mut as2d)?;
        if commit_conv {
            let mut ac = Ink2SconvCommitArgs {
                verify_x: self.scratch.d_attn_proj.ptr(),
                cache: vslot.attn_conv_ptr,
                accepted: n_rows as i32,
                dim: h as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                _pad: 0,
            };
            self.launch("ink2_sconv_commit", [(h as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut ac)?;
        }

        let is_boundary = layer_id.is_multiple_of(t_cfg.n_layers_per_attn_res_block);
        let mut m_sources = [0u64; 10];
        for bi in 0..*num_blocks {
            m_sources[bi] = self.scratch.d_blocks[bi].ptr();
        }
        m_sources[*num_blocks] = self.scratch.d_partial.ptr();
        let (num_m_src, addend_ptr) = if is_boundary {
            m_sources[*num_blocks + 1] = self.scratch.d_attn_out.ptr();
            (*num_blocks + 2, 0)
        } else {
            (*num_blocks + 1, self.scratch.d_attn_out.ptr())
        };

        if bank_len > 0 && lw.controllers.is_some() && t_cfg.loop_config.is_some() {
            let ctrls = lw.controllers.as_ref().unwrap();
            let lc = t_cfg.loop_config.as_ref().unwrap();
            let c_idx = layer_id - lc.core_start;
            let mut cbm = Ink2CtrlBatchArgs {
                dests: [self.scratch.d_ares_f32.ptr(), 0, 0],
                msgs: [self.scratch.d_loop_msgs_f32.ptr(), 0, 0],
                down_ws: [ctrls[3].down.ptr(), 0, 0],
                gain_ws: [ctrls[3].gain.ptr(), 0, 0],
                forget_ws: [ctrls[3].forget.ptr(), 0, 0],
                norm_ws: [lw.mlp_norm.ptr(), 0, 0],
                norm_cats: self.scratch.d_ctrl_norm_cat.ptr(),
                scratch_hs: self.scratch.d_ctrl_lat.ptr(),
                ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                norm_outs: [self.scratch.d_mlp_normed.ptr(), 0, 0],
                tokens: n_rows as i32,
                hidden: h as i32,
                rank: lc.gate_rank as i32,
                n_mods: 1,
                ctrl_eps: t_cfg.rms_norm_eps,
                norm_eps: t_cfg.rms_norm_eps,
            };
            let mut bank_srcs = [0u64; 4];
            for (bi, dst) in bank_srcs.iter_mut().enumerate().take(bank_len) {
                *dst = self.scratch.d_bank[bi].ptr();
            }
            let mut dual = Ink2AttnResDualNormCatArgs {
                dest_sources: m_sources,
                dest_addend: addend_ptr,
                dest_queries: self.weights.mlp_queries_scaled[layer_id].ptr(),
                bank_sources: bank_srcs,
                msg_queries: self.weights.loop_mlp_queries[c_idx].ptr(),
                dest_out: self.scratch.d_ares_f32.ptr(),
                msg_out: self.scratch.d_loop_msgs_f32.ptr(),
                norm_cats_out: self.scratch.d_ctrl_norm_cat.ptr(),
                num_dest_sources: num_m_src as i32,
                num_bank_sources: bank_len as i32,
                n_dest_q: 1,
                n_mods: 1,
                tokens: n_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                ctrl_eps: t_cfg.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_attn_res_dual_norm_cat", [n_rows as u32, 2, 1], [256, 1, 1], &mut dual)?;
            if n_rows > 128 {
                let gf_bytes = (n_rows * h * 4) as u64;
                self.blas.gemm_bf16_to_bf16(self.scratch.d_ctrl_norm_cat.ptr(), cbm.down_ws[0], self.scratch.d_ctrl_lat.ptr(), n_rows, lc.gate_rank, 2 * h)?;
                self.blas.gemm_bf16_to_f32(self.scratch.d_ctrl_lat.ptr(), cbm.gain_ws[0], self.scratch.d_ctrl_out_f32.ptr(), n_rows, h, lc.gate_rank)?;
                self.blas.gemm_bf16_to_f32(self.scratch.d_ctrl_lat.ptr(), cbm.forget_ws[0], self.scratch.d_ctrl_out_f32.ptr() + gf_bytes, n_rows, h, lc.gate_rank)?;
                self.launch("ink2_ctrl_apply_gates_rmsnorm", [n_rows as u32, 1, 1], [256, 1, 1], &mut cbm)?;
            } else if h <= 4096 {
                self.launch("ink2_ctrl_down_batched", [n_rows as u32, (lc.gate_rank as u32).div_ceil(8), 1], [256, 1, 1], &mut cbm)?;
                self.launch("ink2_ctrl_up_rmsnorm_batched", [n_rows as u32, 1, 1], [256, 1, 1], &mut cbm)?;
            } else {
                self.launch("ink2_ctrl_down_batched", [n_rows as u32, (lc.gate_rank as u32).div_ceil(8), 1], [256, 1, 1], &mut cbm)?;
                self.launch("ink2_ctrl_up_batched", [n_rows as u32, (h as u32).div_ceil(16), 1], [256, 1, 1], &mut cbm)?;
                self.launch("ink2_rms_norm_batched3", [n_rows as u32, 1, 1], [256, 1, 1], &mut cbm)?;
            }
        } else {
            let mut mlp_arn = Ink2AttnResNormArgs {
                sources: m_sources,
                partial_addend: addend_ptr,
                queries: self.weights.mlp_queries_scaled[layer_id].ptr(),
                norm_weights: [lw.mlp_norm.ptr(), 0, 0],
                norm_outs: [self.scratch.d_mlp_normed.ptr(), 0, 0],
                num_sources: num_m_src as i32,
                n_q: 1,
                tokens: n_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                norm_eps: t_cfg.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_attn_res_rmsnorm_fwd", [n_rows as u32, 1, 1], [256, 1, 1], &mut mlp_arn)?;
        }

        let total_pairs = n_rows * t_cfg.num_experts_per_tok;
        let bias_ptr = lw.gate_b.as_ref().map_or(0, DeviceBuffer::ptr);
        let is_mxfp8_layer = matches!(&lw.experts, DevExperts::Mxfp8 { .. });
        let fused_moe_prep = n_rows <= 16 && t_cfg.n_routed_experts <= 256;
        if fused_moe_prep {
            let mut pf = Ink2MoePrepFusedArgs {
                x: self.scratch.d_mlp_normed.ptr(),
                gate_w: lw.gate_w.ptr(),
                bias: bias_ptr,
                logits_scratch: self.scratch.d_rtr_logits.ptr(),
                out_ids: self.scratch.d_rtr_ids.ptr(),
                out_weights: self.scratch.d_rtr_wts.ptr(),
                dst2src: self.scratch.d_dst2src.ptr(),
                expert_offsets: self.scratch.d_eoff.ptr(),
                x_q: self.scratch.d_xq.ptr(),
                x_scale: self.scratch.d_xs.ptr(),
                x_amax: if is_mxfp8_layer { 0 } else { self.scratch.d_xa.ptr() },
                tokens: n_rows as i32,
                hidden: h as i32,
                n_experts: t_cfg.n_routed_experts as i32,
                top_k: t_cfg.num_experts_per_tok as i32,
                route_scale: t_cfg.route_scale,
                is_mxfp8: i32::from(is_mxfp8_layer),
            };
            let rtr_ctas = (n_rows as u32) * (t_cfg.n_routed_experts as u32).div_ceil(8);
            self.launch("ink2_moe_prep_fused", [n_rows as u32 + rtr_ctas, 1, 1], [256, 1, 1], &mut pf)?;
        } else {
            self.blas.gemm_bf16_to_f32(self.scratch.d_mlp_normed.ptr(), lw.gate_w.ptr(), self.scratch.d_rtr_logits.ptr(), n_rows, t_cfg.n_routed_experts, h)?;
            let mut rtr = Ink2RouteArgs {
                logits: self.scratch.d_rtr_logits.ptr(),
                bias: bias_ptr,
                out_ids: self.scratch.d_rtr_ids.ptr(),
                out_weights: self.scratch.d_rtr_wts.ptr(),
                tokens: n_rows as i32,
                n_experts: t_cfg.n_routed_experts as i32,
                top_k: t_cfg.num_experts_per_tok as i32,
                logits_is_bf16: 0,
                route_scale: t_cfg.route_scale,
                _pad: 0,
            };
            self.launch("ink2_route_topk8", [n_rows as u32, 1, 1], [64, 1, 1], &mut rtr)?;
            let mut bo = Ink2MoeBuildOffsetsArgs {
                ids: self.scratch.d_rtr_ids.ptr(),
                dst2src: self.scratch.d_dst2src.ptr(),
                expert_offsets: self.scratch.d_eoff.ptr(),
                total_pairs: total_pairs as i32,
                n_experts: t_cfg.n_routed_experts as i32,
            };
            self.launch("ink2_moe_build_offsets", [1, 1, 1], [1024, 1, 1], &mut bo)?;
        }

        let grid_batches = if n_rows > 16 { 256u32 } else { total_pairs.clamp(1, 64) as u32 };
        let m13_blocks = ((2 * t_cfg.intermediate_size) as u32).div_ceil(64);
        let m2_blocks = (h as u32).div_ceil(64);
        let fuse_combine_sconv = n_rows <= 16;

        match &lw.experts {
            DevExperts::Nvfp4 { w13, w13_scale, w13_amax, w13_denom, w2, w2_scale, w2_amax, w2_denom, repacked } => {
                let mut nv = Ink2MoeNvfp4Args {
                    x: self.scratch.d_mlp_normed.ptr(),
                    ids: self.scratch.d_rtr_ids.ptr(),
                    weights: self.scratch.d_rtr_wts.ptr(),
                    dst2src: self.scratch.d_dst2src.ptr(),
                    expert_offsets: self.scratch.d_eoff.ptr(),
                    w13: w13.ptr(),
                    w13_scale: w13_scale.ptr(),
                    w13_amax: w13_amax.ptr(),
                    w13_denom: w13_denom.ptr(),
                    w2: w2.ptr(),
                    w2_scale: w2_scale.ptr(),
                    w2_amax: w2_amax.ptr(),
                    w2_denom: w2_denom.ptr(),
                    x_q: self.scratch.d_xq.ptr(),
                    x_scale: self.scratch.d_xs.ptr(),
                    x_amax: self.scratch.d_xa.ptr(),
                    mid_bf16: self.scratch.d_mbf.ptr(),
                    mid_q: self.scratch.d_mq.ptr(),
                    mid_scale: self.scratch.d_ms.ptr(),
                    mid_amax: self.scratch.d_ma.ptr(),
                    partials: self.scratch.d_part.ptr(),
                    out: self.scratch.d_moe_out.ptr(),
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    inter: t_cfg.intermediate_size as i32,
                    top_k: t_cfg.num_experts_per_tok as i32,
                    n_experts: t_cfg.n_routed_experts as i32,
                    gate_cap: t_cfg.mlp_gate_softcap,
                    up_cap: t_cfg.mlp_up_softcap,
                    _pad: i32::from(*repacked),
                };
                if !fused_moe_prep {
                    self.launch("ink2_nvfp4_quant_x", [n_rows as u32, 1, 1], [256, 1, 1], &mut nv)?;
                }
                self.launch_pdl("ink2_nvfp4_w13_swiglu", [grid_batches, m13_blocks, 1], [128, 1, 1], &mut nv)?;
                self.launch_pdl("ink2_nvfp4_quant_mid", [total_pairs as u32, 1, 1], [256, 1, 1], &mut nv)?;
                self.launch_pdl("ink2_nvfp4_w2", [grid_batches, m2_blocks, 1], [128, 1, 1], &mut nv)?;
                if !fuse_combine_sconv {
                    self.launch_pdl("ink2_moe_combine_partials", [n_rows as u32, 1, 1], [256, 1, 1], &mut nv)?;
                }
            }
            DevExperts::Mxfp8 { w13, w13_scale, w2, w2_scale, repacked } => {
                let mut mx = Ink2MoeMxfp8Args {
                    x: self.scratch.d_mlp_normed.ptr(),
                    ids: self.scratch.d_rtr_ids.ptr(),
                    weights: self.scratch.d_rtr_wts.ptr(),
                    dst2src: self.scratch.d_dst2src.ptr(),
                    expert_offsets: self.scratch.d_eoff.ptr(),
                    w13: w13.ptr(),
                    w13_scale: w13_scale.ptr(),
                    w2: w2.ptr(),
                    w2_scale: w2_scale.ptr(),
                    x_q: self.scratch.d_xq.ptr(),
                    x_scale: self.scratch.d_xs.ptr(),
                    mid_bf16: self.scratch.d_mbf.ptr(),
                    mid_q: self.scratch.d_mq.ptr(),
                    mid_scale: self.scratch.d_ms.ptr(),
                    partials: self.scratch.d_part.ptr(),
                    out: self.scratch.d_moe_out.ptr(),
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    inter: t_cfg.intermediate_size as i32,
                    top_k: t_cfg.num_experts_per_tok as i32,
                    n_experts: t_cfg.n_routed_experts as i32,
                    gate_cap: t_cfg.mlp_gate_softcap,
                    up_cap: t_cfg.mlp_up_softcap,
                    _pad: i32::from(*repacked),
                };
                if !fused_moe_prep {
                    self.launch("ink2_mxfp8_quant_x", [n_rows as u32, 1, 1], [256, 1, 1], &mut mx)?;
                }
                self.launch_pdl("ink2_mxfp8_w13_swiglu", [grid_batches, m13_blocks, 1], [128, 1, 1], &mut mx)?;
                self.launch_pdl("ink2_mxfp8_quant_mid", [total_pairs as u32, 1, 1], [256, 1, 1], &mut mx)?;
                self.launch_pdl("ink2_mxfp8_w2", [grid_batches, m2_blocks, 1], [128, 1, 1], &mut mx)?;
                if !fuse_combine_sconv {
                    self.launch_pdl("ink2_mxfp8_combine_partials", [n_rows as u32, 1, 1], [256, 1, 1], &mut mx)?;
                }
            }
            DevExperts::Bf16 { .. } => bail!("unquantized BF16 experts not enabled"),
        }

        let save_block_ptr = if is_boundary {
            let p = self.scratch.d_blocks[*num_blocks].ptr();
            *num_blocks += 1;
            p
        } else {
            0
        };
        if fuse_combine_sconv {
            let mut ms2d = Ink2Sconv2dArgs {
                x: self.scratch.d_part.ptr(),
                weight: lw.mlp_sconv_w.ptr(),
                cache: vslot.mlp_conv_ptr,
                out: 0,
                save_x: if save_verify_conv {
                    self.scratch.verify_conv_ptrs[visit][3]
                } else if commit_conv {
                    self.scratch.d_moe_out.ptr()
                } else {
                    0
                },
                partial_prev: self.scratch.d_partial.ptr(),
                attn_in: self.scratch.d_attn_out.ptr(),
                partial_out: self.scratch.d_partial.ptr(),
                save_block_out: save_block_ptr,
                tokens: n_rows as i32,
                dim: h as i32,
                kernel: ((t_cfg.num_experts_per_tok as i32) << 16) | (t_cfg.sconv_kernel_size as i32),
                is_boundary: i32::from(is_boundary),
            };
            self.launch_pdl("ink2_moe_combine_sconv_2d", [(h as u32).div_ceil(16), 1, 1], [256, 1, 1], &mut ms2d)?;
        } else {
            let mut ms2d = Ink2Sconv2dArgs {
                x: self.scratch.d_moe_out.ptr(),
                weight: lw.mlp_sconv_w.ptr(),
                cache: vslot.mlp_conv_ptr,
                out: 0,
                save_x: if save_verify_conv { self.scratch.verify_conv_ptrs[visit][3] } else { 0 },
                partial_prev: self.scratch.d_partial.ptr(),
                attn_in: self.scratch.d_attn_out.ptr(),
                partial_out: self.scratch.d_partial.ptr(),
                save_block_out: save_block_ptr,
                tokens: n_rows as i32,
                dim: h as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                is_boundary: i32::from(is_boundary),
            };
            self.launch("ink2_sconv_2d_fwd", [n_rows as u32, (h as u32).div_ceil(256), 1], [256, 1, 1], &mut ms2d)?;
        }
        if commit_conv {
            let mut mc = Ink2SconvCommitArgs {
                verify_x: self.scratch.d_moe_out.ptr(),
                cache: vslot.mlp_conv_ptr,
                accepted: n_rows as i32,
                dim: h as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                _pad: 0,
            };
            self.launch("ink2_sconv_commit", [(h as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut mc)?;
        }
        Ok(())
    }
}

fn xorshift_f64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / (1u64 << 53) as f64
}

fn sample_host_logits(logits: &[f32], cfg: &CudaSampleCfg, rng: &mut u64) -> u32 {
    if cfg.temp <= 0.0 {
        return logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map_or(0, |(i, _)| i as u32);
    }
    let k = if cfg.top_k == 0 { 64 } else { cfg.top_k.min(64) };
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < k {
            top.push((v, i as u32));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
        } else if v > top[k - 1].0 {
            top[k - 1] = (v, i as u32);
            top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        }
    }
    if top.is_empty() {
        return 0;
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let max = top[0].0;
    let mut probs: Vec<f32> = top.iter().map(|&(v, _)| ((v - max) / cfg.temp).exp()).collect();
    if cfg.min_p > 0.0 {
        let floor = probs[0] * cfg.min_p;
        let keep = probs.iter().take_while(|&&p| p >= floor).count().max(1);
        probs.truncate(keep);
    }
    let mut n = probs.len();
    let mut sum: f32 = probs.iter().sum();
    if cfg.top_p < 1.0 && sum > 0.0 {
        let mut cum = 0.0f32;
        let mut keep = n;
        for (j, &p) in probs.iter().enumerate() {
            cum += p / sum;
            if cum >= cfg.top_p {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n);
        probs.truncate(n);
        sum = probs.iter().sum();
    }
    let r = xorshift_f64(rng) as f32 * sum;
    let mut acc = 0.0f32;
    for (j, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return top[j].1;
        }
    }
    top[n - 1].1
}
