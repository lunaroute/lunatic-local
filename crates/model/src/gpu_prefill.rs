//! Hardware `simdgroup_matrix` (`qwen4_mm.metal`, 3.34 TFLOPS/s) + parallel chunked Gated DeltaNet
//! (`qwen4_gdn_chunk.metal`) batched prompt prefill AND dynamic `M <= 16` speculative verifier for `qwen35` (`GpuDecode`).
use crate::blocks::BlockKind;
use crate::gpu::{GpuDecode, Step};
use anyhow::{ensure, Context, Result};
use gguf::Gguf;
use kernels::elementwise::{self, Elem};
use kernels::qwen4::{
    gdn_nax_scratch, pipe_q4_gdn_chunk_opt, pipe_q4_gdn_nax, pipe_q4_gdn_nax_fast, pipe_q4_mm_acc,
    verify_nax_ok, GDN_NAX_BLOCK, PcQ4GdnChunk, PcQ4Mm,
};
use kernels::{attn_pipe, delta_pipe_snap, upload_sidecar_stream, AttnPush, DeltaPush, Resident};
use quant::Canonical;
use sidecar::Sidecar;
use vk::{Buf, Gpu, Item, Pipe};

pub enum PfCmd<'a> {
    Copy(&'a Buf, u64, &'a Buf, u64, u64),
    Dispatch(&'a Pipe, usize, u32, u32, bool),
}

struct MmOp {
    pipe: usize,
    /// The same multiply with the wide token tile, for chunks of at least `WIDE_BN` tokens; for a
    /// Q4_K or Q6_K tensor with 16-bit weight copies it is the pipe that reads the copy.
    pipe_w: Option<usize>,
    /// Token tile of `pipe_w`.
    w_tile: u32,
    bm: u32,
    rows: u32,
    k: u32,
    /// Pipe that fills this multiply's 16-bit weight copy before `pipe_w` reads it (see
    /// [`f16_weight_copies`]).
    dequant: Option<usize>,
}

/// Whether the trunk matrix multiplies read their Q4_K and Q6_K tensors as 16-bit copies for
/// chunks of at least [`WIDE_BN`] tokens. The quantized kernel dequantizes every weight tile
/// once per token tile; one flat dequantizing dispatch into a shared scratch, then the direct
/// Metal 4 path over it, is faster on the chips listed here and gives the same 16-bit products
/// and sums bit for bit. A chunk shorter than `WIDE_BN` keeps the quantized pipe, because the
/// dequantizing dispatch costs the same for any chunk length while the multiply time it saves
/// grows with the chunk: with copies on shorter chunks the prefill is 7 to 14 percent slower at
/// 40 to 96 tokens on the M1 and 6 to 8 percent slower at 32 tokens on the M5 Ultra. Measured on
/// Qwen3.5-0.8B and 4B (hidden size at most 2560); the 9B model loses on the M5 Ultra because its
/// 16-bit weights are re-read by every token tile. `LUNATIC_PF_F16=0` disables and `=1` forces
/// the copies on any Metal device, for a model in that scope (Hy-MT3 and models with a hidden
/// size above 2560 never read copies).
fn f16_weight_copies(gpu: &Gpu, cfg: &crate::Config) -> bool {
    // Measured on dense Qwen3.5 models only (hidden size at most 2560).
    if !cfg!(target_os = "macos") || cfg.hunyuan || cfg.n_embd > 2560 {
        return false;
    }
    match std::env::var("LUNATIC_PF_F16").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => matches!(gpu.device_name().as_str(), "Apple M2 Ultra" | "Apple M4 Max" | "Apple M5 Ultra"),
    }
}

/// Fewest tokens a chunk must have to use the wide token tile; shorter chunks keep the 64-token tile,
/// which does less work on a partly empty tile.
pub const WIDE_BN: u32 = 128;

impl MmOp {
    /// The pipe for a chunk of `n_tok` tokens and the token tile its `n` grid divides by.
    fn tile_for(&self, n_tok: u32) -> (usize, u32) {
        match self.pipe_w {
            Some(p) if n_tok >= WIDE_BN => (p, self.w_tile),
            _ => (self.pipe, 64),
        }
    }

    /// The dequantizing dispatch this chunk needs before its multiply, when the chunk reads a
    /// 16-bit weight copy.
    fn copies_for(&self, n_tok: u32) -> Option<usize> {
        self.dequant.filter(|_| n_tok >= WIDE_BN && self.pipe_w.is_some())
    }
}

const MAX_SPEC_ROWS: usize = 16;
type SpecTiers = [(usize, u32); 3]; // [(pipe_idx, bm) for n<=4 (4x4 GEMV), n<=8 (32x8 M1-M4 / 64x8 M5+ NAX), n<=16 (32x16 MMA)]

enum PfTail<'a> {
    DecodeHead,
    None,
    AllNormF16 { bak_ssm: &'a Buf },
}

struct WideBurstHead64 {
    p_lm_64: Pipe,
    p_am1_64: Pipe,
    p_am2_64: Pipe,
    logits_64: Buf,
    _am_val_64: Buf,
    _am_idx_64: Buf,
    out_64: Buf,
}

/// M5+ NAX GDN block solve + scan shared by every linear layer's ordinary prompt chunk.
struct GdnNax {
    solve: usize,
    scan: usize,
    scan_gy: u32,
}

struct SpecGdnLayer {
    mm_qkv_s: SpecTiers,
    p_ab_spec: usize,
    p_conv_spec: usize,
    p_gdn_replay: usize,
}

struct SpecAttnLayer {
    mm_q_s: SpecTiers,
    mm_k_s: SpecTiers,
    mm_v_s: SpecTiers,
    mm_out_s: SpecTiers,
    mm_fg_s: SpecTiers,
    mm_fu_s: SpecTiers,
    mm_fd_s: SpecTiers,
}

enum PfLayer {
    Gdn {
        blk: u32,
        p_norm: usize,
        mm_qkv: MmOp,
        mm_gate: MmOp,
        mm_beta: MmOp,
        mm_alpha: MmOp,
        p_ab: usize,
        p_conv: usize,
        p_gdn_chunk: usize,
        p_gate_norm: usize,
        mm_out: MmOp,
        p_post_norm: usize,
        mm_ffn_gate: MmOp,
        mm_ffn_up: MmOp,
        p_swiglu: usize,
        mm_ffn_down: MmOp,
        spec: SpecGdnLayer,
        spec_mm: (SpecTiers, SpecTiers, SpecTiers, SpecTiers, SpecTiers, SpecTiers, SpecTiers),
    },
    Attn {
        p_norm: usize,
        mm_q: MmOp,
        mm_k: MmOp,
        mm_v: MmOp,
        p_q_prep: usize,
        p_k_prep: usize,
        p_attend: usize,
        p_attend_nax: Option<usize>,
        mm_out: MmOp,
        p_post_norm: usize,
        mm_ffn_gate: MmOp,
        mm_ffn_up: MmOp,
        p_swiglu: usize,
        mm_ffn_down: MmOp,
        spec_mm: SpecAttnLayer,
    },
}

struct PfTaps {
    target_layers: Vec<usize>,
    i_taps: usize,
    p_pack: usize,
    max_tok: usize,
}

pub struct GpuPrefill {
    pub max_batch: usize,
    pub max_spec: usize,
    pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    /// The 16-bit weight scratch of the trunk multiplies (`f16_weight_copies`), empty otherwise.
    f16_keep: Vec<Buf>,
    layers: Vec<PfLayer>,
    i_h: usize,
    i_x_f16: usize,
    i_frame: usize,
    p_copy_last: usize,
    // Speculative `M <= 16` batch verify resources
    p_out_norm_spec: usize,
    mm_lm_spec: SpecTiers,
    mm_lm_rows: u32,
    mm_lm_k: u32,
    lm_fmt: u32,
    lm_is_nvfp4: bool,
    lm_meta_idx: usize,
    i_dummy: usize,
    i_ones_ws: usize,
    gdn_nax: Option<GdnNax>,
    p_am1_spec: usize,
    p_am2_spec: usize,
    i_logits_spec: usize,
    i_spec_out: usize,
    i_bak_ssm: usize,
    i_bak_conv: usize,
    wb_bak_ssm: Option<Buf>,
    wb_head64: Option<WideBurstHead64>,
    ssm_bytes: u64,
    conv_bytes: u64,
    qkv_spec_bufs: Vec<usize>,
    conv_spec_bufs: Vec<usize>,
    gb_spec_bufs: Vec<usize>,
    taps: Option<PfTaps>,
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
}

impl crate::config::Config {
    // PF_ATTN_PREP_KV bit 30 selects packed Q (no gate); Metal attention op 5
    // consumes that layout without applying the Qwen sigmoid epilogue.
    fn q_prep_pos(&self, pos: u32) -> u32 {
        if self.hunyuan { pos | 0x4000_0000 } else { pos }
    }

    fn prefill_op(&self) -> u32 {
        if self.hunyuan { 5 } else { 2 }
    }
}

fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(16))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let b = gpu.alloc((data.len().max(1) * 4) as u64)?;
    gpu.write_buf(&b, bytemuck::cast_slice(data))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn dequant_1d(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let bytes = g.tensor_bytes(name)?;
    let canon = Canonical::from_ggml(t.ty.unwrap()).context("canon")?;
    let n: usize = t.dims.iter().map(|&d| d as usize).product();
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let mut out = vec![0f32; n];
    for (i, chunk) in bytes.chunks_exact(bb).enumerate() {
        quant::dequant_block(canon, chunk, &mut out[i * be..(i + 1) * be]);
    }
    Ok(out)
}

fn mm_fmt(c: Canonical) -> Result<u32> {
    Ok(kernels::qwen4::canonical_mm_fmt(c))
}

/// Token tile of the trunk matrix multiplies for long chunks: `WIDE_BN` when
/// `LUNATIC_PF_TRUNK_BN` is `128`, otherwise the stock 64.
fn wide_bn_from_env() -> u32 {
    match std::env::var("LUNATIC_PF_TRUNK_BN").ok().and_then(|v| v.parse::<u32>().ok()) {
        Some(v) if v == WIDE_BN => WIDE_BN,
        _ => 64,
    }
}

impl GpuPrefill {
    pub fn new(dec: &GpuDecode, g: &Gguf, sc: &Sidecar, gpu: &Gpu, max_batch: usize) -> Result<Self> {
        Self::with_wide_bn(dec, g, sc, gpu, max_batch, wide_bn_from_env())
    }

    /// `wide_bn` is the token tile of the trunk matrix multiplies for chunks of at least `WIDE_BN`
    /// tokens: `WIDE_BN` to use it, anything else to keep the 64-token tile on every chunk.
    pub fn with_wide_bn(
        dec: &GpuDecode,
        g: &Gguf,
        sc: &Sidecar,
        gpu: &Gpu,
        max_batch: usize,
        wide_bn: u32,
    ) -> Result<Self> {
        Self::with_wide_bn_and_copies(dec, g, sc, gpu, max_batch, wide_bn, None)
    }

    /// As [`Self::with_wide_bn`], with the 16-bit weight copies chosen explicitly instead of by
    /// device and `LUNATIC_PF_F16` (`f16_weight_copies`); tests use this to exercise the
    /// quantized pipes on a device that would read copies by default.
    #[allow(clippy::too_many_arguments)]
    pub fn with_wide_bn_and_copies(
        dec: &GpuDecode,
        g: &Gguf,
        sc: &Sidecar,
        gpu: &Gpu,
        max_batch: usize,
        wide_bn: u32,
        f16_copies: Option<bool>,
    ) -> Result<Self> {
        let cfg = &dec.cfg;
        let max_spec = MAX_SPEC_ROWS;
        let bmax = max_batch.max(max_spec);
        let e = cfg.n_embd as usize;
        let ffn = cfg.n_ff as usize;
        let inner = cfg.value_dim() as usize;
        let cd = cfg.conv_dim() as usize;
        let hd = cfg.head_dim as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let hv = cfg.dt_rank as usize;
        let sk = cfg.d_state as usize;
        let vocab = dec.vocab as usize;
        let n_gdn = (0..cfg.n_layer()).filter(|&i| cfg.block_kind(i) == BlockKind::Gdn).count();

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();

        let i_h       = alloc_bytes(&mut keep, gpu, (bmax * e * 4) as u64)?;
        let i_y       = alloc_bytes(&mut keep, gpu, (bmax * e * 2) as u64)?;
        let i_x_f16   = alloc_bytes(&mut keep, gpu, (bmax * e * 2) as u64)?;
        let i_qkv     = alloc_bytes(&mut keep, gpu, (bmax * cd * 2) as u64)?;
        let i_conv16  = alloc_bytes(&mut keep, gpu, (bmax * cd * 2) as u64)?;
        let i_z       = alloc_bytes(&mut keep, gpu, (bmax * inner * 2) as u64)?;
        let i_beta    = alloc_bytes(&mut keep, gpu, (bmax * hv * 4) as u64)?;
        let i_alpha   = alloc_bytes(&mut keep, gpu, (bmax * hv * 4) as u64)?;
        let i_gb      = alloc_bytes(&mut keep, gpu, (bmax * 2 * hv * 4) as u64)?;
        let i_gdn_out = alloc_bytes(&mut keep, gpu, (bmax * inner * 4) as u64)?;
        let i_mid16   = alloc_bytes(&mut keep, gpu, (bmax * inner.max(nh * hd).max(ffn) * 2) as u64)?;
        let i_q_full  = alloc_bytes(&mut keep, gpu, (bmax * 2 * nh * hd * 4) as u64)?;
        let i_qg      = alloc_bytes(&mut keep, gpu, (bmax * 2 * nh * hd * 4) as u64)?;
        let i_k       = alloc_bytes(&mut keep, gpu, (bmax * nkv * hd * 4) as u64)?;
        let i_v       = alloc_bytes(&mut keep, gpu, (bmax * nkv * hd * 4) as u64)?;
        let i_gate    = alloc_bytes(&mut keep, gpu, (bmax * 2 * ffn * 2) as u64)?;
        let i_up      = alloc_bytes(&mut keep, gpu, (bmax * ffn * 2) as u64)?;
        let i_dummy   = alloc_bytes(&mut keep, gpu, 64)?;
        let i_frame   = {
            let idx = alloc_bytes(&mut keep, gpu, ((8 + bmax + 256 * 4) * 4) as u64)?;
            gpu.write_buf(&keep[idx], bytemuck::cast_slice(&[0u32; 8]))?;
            idx
        };

        // Speculative `M <= 16` buffers (`ReplaySSM` on macOS keeps GDN state read-only during verify -> 0-byte `bak_ssm`!):
        let ssm_bytes  = (n_gdn * hv * sk * sk * if dec.gdn_f16 { 2 } else { 4 }) as u64;
        let conv_bytes = (n_gdn * 3 * cd * 4) as u64;
        let use_replay_ssm = cfg!(target_os = "macos") && cfg.d_state == 128;
        let i_bak_ssm  = alloc_bytes(&mut keep, gpu, if use_replay_ssm { 16 } else { ssm_bytes })?;
        let i_bak_conv = alloc_bytes(&mut keep, gpu, conv_bytes)?;
        let i_logits_spec = alloc_bytes(&mut keep, gpu, (max_spec * vocab * 4) as u64)?;
        let i_am_val_spec = alloc_bytes(&mut keep, gpu, (max_spec * 32 * 4) as u64)?;
        let i_am_idx_spec = alloc_bytes(&mut keep, gpu, (max_spec * 32 * 4) as u64)?;
        let i_spec_out    = alloc_bytes(&mut keep, gpu, (max_spec * 4) as u64)?;
        // Per-GDN-layer `[max_spec][cd] half` (`3.9 MB` total!) + `[max_spec][2*hv] f32` (`98 KB` total!) for 1-ms partial-accept replay!
        let mut qkv_spec_bufs = Vec::with_capacity(n_gdn);
        let mut conv_spec_bufs = Vec::with_capacity(n_gdn);
        let mut gb_spec_bufs  = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            qkv_spec_bufs.push(alloc_bytes(&mut keep, gpu, (max_spec * cd * 2) as u64)?);
            conv_spec_bufs.push(alloc_bytes(&mut keep, gpu, (max_spec * cd * 2) as u64)?);
            gb_spec_bufs.push(alloc_bytes(&mut keep, gpu, (max_spec * 2 * hv * 4) as u64)?);
        }

        let i_ones_ws = upload_f32(&mut keep, gpu, &[1.0f32; 4])?;

        // Wide token tile of the trunk matrix multiplies. Each 64-row weight tile is converted back
        // to 16-bit for every token tile it meets. On the M1 and M2 GPUs that conversion is 38 to 47
        // percent of the multiply (an M2 Ultra runs the quantized trunk matrices at 8.3 to 11.3
        // TFLOPS and the same pipe with 16-bit copies of the same weights at 14.0 to 18.6), so a
        // tile twice as wide halves it per token. Measured on that chip, one dispatch drained,
        // every trunk matrix of Qwen3.5-4B and 9B at 512 and 4,096 tokens ran 6 to 24 percent
        // faster with 128 and the whole prefill 4 to 9 percent faster. A chunk shorter than the
        // tile pays for the empty part (16 tokens: 1.4 to 2.3 times slower drained), so those
        // keep the 64-token tile.
        let wide_bn = if wide_bn == WIDE_BN { WIDE_BN } else { 64 };

        // M5+ runs the chunkwise delta rule on the Neural Accelerators (qwen4_gdn_nax.metal);
        // older Metal GPUs and Hunyuan keep the portable simdgroup chunk kernel.
        let gdn_nax = if cfg!(target_os = "macos")
            && !cfg.hunyuan
            && cfg.d_state == 128
            && cfg.n_group > 0
            && hv % cfg.n_group as usize == 0
            && !matches!(std::env::var("LUNATIC_GDN_NAX").ok().as_deref(), Some("0" | "false" | "off"))
            && verify_nax_ok(gpu)
        {
            let gdn_fast = !matches!(
                std::env::var("LUNATIC_GDN_FAST").ok().as_deref(),
                Some("0" | "false" | "off")
            );
            let blocks = bmax.div_ceil(GDN_NAX_BLOCK);
            let (kb, sb) = gdn_nax_scratch(cfg.n_group as usize, hv, blocks);
            let i_keys = alloc_bytes(&mut keep, gpu, kb)?;
            let i_sols = alloc_bytes(&mut keep, gpu, sb)?;
            let heads_per_key = (hv / cfg.n_group as usize) as u32;
            let (solve, scan) = if gdn_fast {
                let (s, c) = pipe_q4_gdn_nax_fast(
                    gpu,
                    dec.gdn_f16,
                    heads_per_key,
                    4,
                    &keep[i_conv16],
                    &keep[i_gb],
                    &keep[i_keys],
                    &keep[i_sols],
                    &dec.keep[dec.i_ssm],
                    &keep[i_gdn_out],
                    &keep[i_frame],
                )?;
                (push_pipe(&mut pipes, s), push_pipe(&mut pipes, c))
            } else {
                let (s, c) = pipe_q4_gdn_nax(
                    gpu,
                    dec.gdn_f16,
                    heads_per_key,
                    &keep[i_conv16],
                    &keep[i_gb],
                    &keep[i_keys],
                    &keep[i_sols],
                    &dec.keep[dec.i_ssm],
                    &keep[i_gdn_out],
                    &keep[i_frame],
                )?;
                (push_pipe(&mut pipes, s), push_pipe(&mut pipes, c))
            };
            Some(GdnNax { solve, scan, scan_gy: if gdn_fast { 4 } else { kernels::Q4_GDN_CHUNK_GY } })
        } else {
            None
        };

        let f16_copies = f16_copies.unwrap_or_else(|| f16_weight_copies(gpu, cfg));
        let mut f16_keep: Vec<Buf> = Vec::new();
        // (index into `f16_keep`, bytes) of the shared 16-bit weight scratch.
        let mut f16_scratch: Option<(usize, u64)> = None;
        let make_mm_bn = |pipes: &mut Vec<Pipe>, f16: Option<(&mut Vec<Buf>, &mut Option<(usize, u64)>)>, keep: &[Buf], name: &str, x_idx: usize, y_idx: usize, out_f16: bool, bn: u32| -> Result<MmOp> {
            let plan = Resident::plan(sc, name)?;
            let fmt = mm_fmt(plan.canonical)?;
            let meta = dec.matvecs.iter().find(|m| m.name == name).with_context(|| format!("missing trunk matvec {name}"))?;
            let (codes, params, tab) = (&meta.keep[0], &meta.keep[1], &meta.keep[2]);
            let aux_in = if plan.canonical == Canonical::Nvfp4 { &keep[i_ones_ws] } else { tab };
            let eff_bn = if cfg!(target_os = "macos") && bn == 4 && plan.canonical == Canonical::Nvfp4 { 8 } else { bn };
            let bm = if cfg!(target_os = "macos") && eff_bn == 4 {
                4
            } else if cfg!(target_os = "macos") && eff_bn == 8 {
                kernels::qwen4::mm8_tile_rows(gpu, plan.rows)
            } else if cfg!(target_os = "macos") && eff_bn <= 16 {
                32
            } else {
                64
            };
            let bn_tile = if bn == 64 { wide_bn } else { eff_bn };
            let make = |pipes: &mut Vec<Pipe>, bn: u32| -> Result<usize> {
                let p = pipe_q4_mm_acc(
                    gpu,
                    fmt,
                    true,
                    u32::from(out_f16),
                    bm,
                    bn,
                    false,
                    codes,
                    params,
                    &keep[x_idx],
                    &keep[y_idx],
                    aux_in,
                    &keep[i_dummy],
                )?;
                Ok(push_pipe(pipes, p))
            };
            // 16-bit weight copies for the 64-token-tile request over a Q4_K or Q6_K tensor.
            if bn == 64 && f16_copies && plan.canonical != Canonical::Nvfp4
                && matches!(plan.canonical, Canonical::Q4K | Canonical::Q6K)
            {
                if let Some((fk, scratch)) = f16 {
                    let bytes = plan.rows as u64 * plan.weights_per_row as u64 * 2;
                    let idx = match *scratch {
                        Some((i, have)) if have >= bytes => i,
                        _ => {
                            let buf = gpu.alloc(bytes)?;
                            fk.push(buf);
                            let i = fk.len() - 1;
                            *scratch = Some((i, bytes));
                            i
                        }
                    };
                    let p_deq = push_pipe(pipes, kernels::qwen4::pipe_q4_dequant_f16(gpu, fmt, codes, params, tab, &fk[idx], &keep[i_dummy])?);
                    let p_f16 = pipe_q4_mm_acc(
                        gpu,
                        kernels::qwen4::Q4_MM_F16,
                        true,
                        u32::from(out_f16),
                        64,
                        64,
                        false,
                        &fk[idx],
                        params,
                        &keep[x_idx],
                        &keep[y_idx],
                        tab,
                        &keep[i_dummy],
                    )?;
                    return Ok(MmOp { pipe: make(pipes, 64)?, pipe_w: Some(push_pipe(pipes, p_f16)), w_tile: 64, bm, rows: plan.rows, k: plan.weights_per_row, dequant: Some(p_deq) });
                }
            }
            let pipe_w = if bn == 64 && bn_tile != 64 { Some(make(pipes, bn_tile)?) } else { None };
            let pipe = if pipe_w.is_some() { make(pipes, 64)? } else { make(pipes, bn_tile)? };
            Ok(MmOp {
                pipe,
                pipe_w,
                w_tile: bn_tile,
                bm,
                rows: plan.rows,
                k: plan.weights_per_row,
                dequant: None,
            })
        };
        let make_mm_opt = |pipes: &mut Vec<Pipe>, keep: &[Buf], name: &str, x_idx: usize, y_idx: usize, out_f16: bool, _f16_acc: bool, f16: Option<(&mut Vec<Buf>, &mut Option<(usize, u64)>)>| -> Result<MmOp> {
            make_mm_bn(pipes, f16, keep, name, x_idx, y_idx, out_f16, 64)
        };
        let make_mm_tiers = |pipes: &mut Vec<Pipe>, keep: &[Buf], name: &str, x_idx: usize, y_idx: usize, out_f16: bool| -> Result<(SpecTiers, u32, u32)> {
            let p16 = make_mm_bn(pipes, None, keep, name, x_idx, y_idx, out_f16, 16)?;
            let p8 = if cfg!(target_os = "macos") {
                let op = make_mm_bn(pipes, None, keep, name, x_idx, y_idx, out_f16, 8)?;
                (op.pipe, op.bm)
            } else {
                (p16.pipe, p16.bm)
            };
            let p4 = if cfg!(target_os = "macos") {
                let op = make_mm_bn(pipes, None, keep, name, x_idx, y_idx, out_f16, 4)?;
                (op.pipe, op.bm)
            } else {
                (p16.pipe, p16.bm)
            };
            Ok(([p4, p8, (p16.pipe, p16.bm)], p16.rows, p16.k))
        };

        let mut layers: Vec<PfLayer> = Vec::with_capacity(cfg.n_layer() as usize);
        let mut gdn_no = 0u32;
        let mut attn_no = 0usize;

        for il in 0..cfg.n_layer() {
            let anw = upload_f32(&mut keep, gpu, &dequant_1d(g, &format!("blk.{il}.attn_norm.weight"))?)?;
            let pnw = upload_f32(&mut keep, gpu, &dequant_1d(g, &cfg.ffn_norm(il))?)?;

            let p_norm = push_pipe(
                &mut pipes,
                Elem::new_ext(gpu, &keep[i_h], &keep[i_dummy], &keep[anw], &keep[i_dummy], &keep[i_x_f16], &keep[i_y], &keep[i_dummy])?.pipe,
            );
            let p_post_norm = push_pipe(
                &mut pipes,
                Elem::new_ext(gpu, &keep[i_h], &keep[i_dummy], &keep[pnw], &keep[i_dummy], &keep[i_x_f16], &keep[i_y], &keep[i_dummy])?.pipe,
            );

            let g_name = format!("blk.{il}.ffn_gate.weight");
            let u_name = format!("blk.{il}.ffn_up.weight");
            let fused_gu = match (sc.tensor(&g_name), sc.tensor(&u_name)) {
                (Some(eg), Some(eu))
                    if cfg!(target_os = "macos")
                        && eg.canonical == eu.canonical
                        && eu.codes_off == eg.codes_off + eg.codes_len
                        && eu.params_off == eg.params_off + eg.params_len =>
                {
                    let fmt = mm_fmt(eg.canonical)?;
                    let plan_g = Resident::plan(sc, &g_name)?;
                    let plan_u = Resident::plan(sc, &u_name)?;
                    let tot_rows = plan_g.rows + plan_u.rows;
                    let k = plan_g.weights_per_row;
                    let raw = sc.raw_bytes();
                    let cb = upload_sidecar_stream(
                        gpu,
                        sc,
                        eg.codes_off,
                        &raw[eg.codes_off as usize..(eu.codes_off + eu.codes_len) as usize],
                    )?;
                    keep.push(cb);
                    let ci = keep.len() - 1;
                    let pb = if eg.params_len + eu.params_len > 0 {
                        upload_sidecar_stream(
                            gpu,
                            sc,
                            eg.params_off,
                            &raw[eg.params_off as usize..(eu.params_off + eu.params_len) as usize],
                        )?
                    } else {
                        gpu.alloc(4)?
                    };
                    keep.push(pb);
                    let pi = keep.len() - 1;
                    let meta_g = dec.matvecs.iter().find(|m| m.name == g_name).context("missing trunk ffn_gate")?;
                    let tab = if eg.canonical == Canonical::Nvfp4 { &keep[i_ones_ws] } else { &meta_g.keep[2] };
                    let p64 = push_pipe(
                        &mut pipes,
                        pipe_q4_mm_acc(gpu, fmt, true, 1, 64, 64, false, &keep[ci], &keep[pi], &keep[i_x_f16], &keep[i_gate], tab, &keep[i_dummy])?,
                    );
                    let p16 = push_pipe(
                        &mut pipes,
                        pipe_q4_mm_acc(gpu, fmt, true, 1, 32, 16, false, &keep[ci], &keep[pi], &keep[i_x_f16], &keep[i_gate], tab, &keep[i_dummy])?,
                    );
                    let bm8 = kernels::qwen4::mm8_tile_rows(gpu, tot_rows);
                    let p8 = push_pipe(
                        &mut pipes,
                        pipe_q4_mm_acc(gpu, fmt, true, 1, bm8, 8, false, &keep[ci], &keep[pi], &keep[i_x_f16], &keep[i_gate], tab, &keep[i_dummy])?,
                    );
                    let (p4, bm4) = if eg.canonical == Canonical::Nvfp4 {
                        (p8, bm8)
                    } else {
                        (
                            push_pipe(
                                &mut pipes,
                                pipe_q4_mm_acc(gpu, fmt, true, 1, 4, 4, false, &keep[ci], &keep[pi], &keep[i_x_f16], &keep[i_gate], tab, &keep[i_dummy])?,
                            ),
                            4,
                        )
                    };
                    // 16-bit copies of the fused tensor: one dequantizing dispatch over the merged
                    // codes, then the direct path; `p64` stays for short chunks.
                    let mut f16 = Some((&mut f16_keep, &mut f16_scratch));
                    let (p_wide, w_tile, dequant) = if f16_copies && matches!(eg.canonical, Canonical::Q4K | Canonical::Q6K) {
                        let (fk, scratch) = f16.take().context("16-bit copy of the fused gate and up tensors")?;
                        let bytes = tot_rows as u64 * k as u64 * 2;
                        let idx = match *scratch {
                            Some((i, have)) if have >= bytes => i,
                            _ => {
                                let buf = gpu.alloc(bytes)?;
                                fk.push(buf);
                                let i = fk.len() - 1;
                                *scratch = Some((i, bytes));
                                i
                            }
                        };
                        let p_deq = push_pipe(&mut pipes, kernels::qwen4::pipe_q4_dequant_f16(gpu, fmt, &keep[ci], &keep[pi], tab, &fk[idx], &keep[i_dummy])?);
                        let p = push_pipe(
                            &mut pipes,
                            pipe_q4_mm_acc(gpu, kernels::qwen4::Q4_MM_F16, true, 1, 64, 64, false, &fk[idx], &keep[pi], &keep[i_x_f16], &keep[i_gate], tab, &keep[i_dummy])?,
                        );
                        (Some(p), 64, Some(p_deq))
                    } else if wide_bn != 64 {
                        (
                            Some(push_pipe(
                                &mut pipes,
                                pipe_q4_mm_acc(gpu, fmt, true, 1, 64, wide_bn, false, &keep[ci], &keep[pi], &keep[i_x_f16], &keep[i_gate], tab, &keep[i_dummy])?,
                            )),
                            wide_bn,
                            None,
                        )
                    } else {
                        (None, 64, None)
                    };
                    Some((MmOp { pipe: p64, pipe_w: p_wide, w_tile, bm: 64, rows: tot_rows, k, dequant }, [(p4, bm4), (p8, bm8), (p16, 32)]))
                }
                _ => None,
            };

            let (mm_ffn_gate, mm_ffn_up, fused_fg_tiers) = if let Some((gu_op, gu_tiers)) = fused_gu {
                (gu_op, MmOp { pipe: 0, pipe_w: None, w_tile: 64, bm: 64, rows: 0, k: 0, dequant: None }, Some(gu_tiers))
            } else {
                (
                    make_mm_opt(&mut pipes, &keep, &g_name, i_x_f16, i_gate, true, false, Some((&mut f16_keep, &mut f16_scratch)))?,
                    make_mm_opt(&mut pipes, &keep, &u_name, i_x_f16, i_up, true, false, Some((&mut f16_keep, &mut f16_scratch)))?,
                    None,
                )
            };
            let p_swiglu = push_pipe(
                &mut pipes,
                Elem::new(gpu, &keep[i_gate], &keep[i_up], &keep[i_dummy], &keep[i_dummy], &keep[i_mid16])?.pipe,
            );
            let mm_ffn_down = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.ffn_down.weight"), i_mid16, i_y, true, false, Some((&mut f16_keep, &mut f16_scratch)))?;

            match cfg.block_kind(il) {
                BlockKind::Gdn => {
                    let blk = gdn_no;
                    let b_idx = blk as usize;
                    gdn_no += 1;
                    let mm_qkv   = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.attn_qkv.weight"), i_x_f16, i_qkv, true, false, Some((&mut f16_keep, &mut f16_scratch)))?;
                    let mm_gate  = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.attn_gate.weight"), i_x_f16, i_z, true, false, Some((&mut f16_keep, &mut f16_scratch)))?;
                    let mm_beta  = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.ssm_beta.weight"), i_x_f16, i_beta, false, false, Some((&mut f16_keep, &mut f16_scratch)))?;
                    let mm_alpha = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.ssm_alpha.weight"), i_x_f16, i_alpha, false, false, Some((&mut f16_keep, &mut f16_scratch)))?;

                    let dtb = upload_f32(&mut keep, gpu, &dequant_1d(g, &format!("blk.{il}.ssm_dt.bias"))?)?;
                    let ssa = upload_f32(&mut keep, gpu, &dequant_1d(g, &format!("blk.{il}.ssm_a"))?)?;
                    let cvw = upload_f32(&mut keep, gpu, &dequant_1d(g, &format!("blk.{il}.ssm_conv1d.weight"))?)?;
                    let snw = upload_f32(&mut keep, gpu, &dequant_1d(g, &format!("blk.{il}.ssm_norm.weight"))?)?;

                    let p_ab = push_pipe(
                        &mut pipes,
                        Elem::new(gpu, &keep[i_alpha], &keep[i_beta], &keep[dtb], &keep[ssa], &keep[i_gb])?.pipe,
                    );
                    let p_conv = push_pipe(
                        &mut pipes,
                        Elem::new(gpu, &keep[i_qkv], &dec.keep[dec.i_conv_state], &keep[cvw], &keep[i_frame], &keep[i_conv16])?.pipe,
                    );
                    let p_gdn_chunk = push_pipe(
                        &mut pipes,
                        pipe_q4_gdn_chunk_opt(gpu, true, &keep[i_conv16], &keep[i_gb], &dec.keep[dec.i_ssm], &keep[i_gdn_out], &keep[i_frame])?,
                    );
                    let p_gate_norm = push_pipe(
                        &mut pipes,
                        Elem::new(gpu, &keep[i_gdn_out], &keep[i_z], &keep[snw], &keep[i_dummy], &keep[i_mid16])?.pipe,
                    );
                    let mm_out = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.ssm_out.weight"), i_mid16, i_y, true, false, Some((&mut f16_keep, &mut f16_scratch)))?;

                    let mm_qkv_s   = make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.attn_qkv.weight"), i_x_f16, qkv_spec_bufs[b_idx], true)?.0;
                    let mm_gate_s  = make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.attn_gate.weight"), i_x_f16, i_z, true)?.0;
                    let mm_beta_s  = make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ssm_beta.weight"), i_x_f16, i_beta, false)?.0;
                    let mm_alpha_s = make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ssm_alpha.weight"), i_x_f16, i_alpha, false)?.0;
                    let mm_out_s   = make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ssm_out.weight"), i_mid16, i_y, true)?.0;
                    let (mm_fg_s, mm_fu_s) = if let Some(gu_t) = fused_fg_tiers {
                        (gu_t, [(0usize, 32u32); 3])
                    } else {
                        (
                            make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ffn_gate.weight"), i_x_f16, i_gate, true)?.0,
                            make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ffn_up.weight"), i_x_f16, i_up, true)?.0,
                        )
                    };
                    let mm_fd_s    = make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ffn_down.weight"), i_mid16, i_y, true)?.0;
                    let p_ab_spec = push_pipe(
                        &mut pipes,
                        Elem::new(gpu, &keep[i_alpha], &keep[i_beta], &keep[dtb], &keep[ssa], &keep[gb_spec_bufs[b_idx]])?.pipe,
                    );
                    let p_conv_spec = push_pipe(
                        &mut pipes,
                        Elem::new(gpu, &keep[qkv_spec_bufs[b_idx]], &dec.keep[dec.i_conv_state], &keep[cvw], &keep[i_dummy], &keep[conv_spec_bufs[b_idx]])?.pipe,
                    );
                    let p_gdn_replay = push_pipe(
                        &mut pipes,
                        if cfg!(target_os = "macos") && cfg.d_state == 128 {
                            delta_pipe_snap(
                                gpu,
                                &keep[conv_spec_bufs[b_idx]],
                                &keep[conv_spec_bufs[b_idx]],
                                &keep[conv_spec_bufs[b_idx]],
                                &keep[gb_spec_bufs[b_idx]],
                                &dec.keep[dec.i_ssm],
                                &keep[i_gdn_out],
                                &keep[i_bak_ssm],
                            )?
                        } else {
                            pipe_q4_gdn_chunk_opt(gpu, true, &keep[conv_spec_bufs[b_idx]], &keep[gb_spec_bufs[b_idx]], &dec.keep[dec.i_ssm], &keep[i_gdn_out], &keep[i_frame])?
                        },
                    );

                    layers.push(PfLayer::Gdn {
                        blk,
                        p_norm,
                        mm_qkv,
                        mm_gate,
                        mm_beta,
                        mm_alpha,
                        p_ab,
                        p_conv,
                        p_gdn_chunk,
                        p_gate_norm,
                        mm_out,
                        p_post_norm,
                        mm_ffn_gate,
                        mm_ffn_up,
                        p_swiglu,
                        mm_ffn_down,
                        spec: SpecGdnLayer {
                            mm_qkv_s,
                            p_ab_spec,
                            p_conv_spec,
                            p_gdn_replay,
                        },
                        spec_mm: (mm_gate_s, mm_beta_s, mm_alpha_s, mm_out_s, mm_fg_s, mm_fu_s, mm_fd_s),
                    });
                }
                BlockKind::Attn => {
                    let (ikv, ivv) = dec.kv_idx[attn_no];
                    attn_no += 1;
                    let mm_q = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.attn_q.weight"), i_x_f16, i_q_full, false, false, Some((&mut f16_keep, &mut f16_scratch)))?;
                    let mm_k = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.attn_k.weight"), i_x_f16, i_k, false, false, Some((&mut f16_keep, &mut f16_scratch)))?;
                    let mm_v = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.attn_v.weight"), i_x_f16, i_v, false, false, Some((&mut f16_keep, &mut f16_scratch)))?;

                    let qnw = upload_f32(&mut keep, gpu, &dequant_1d(g, &format!("blk.{il}.attn_q_norm.weight"))?)?;
                    let knw = upload_f32(&mut keep, gpu, &dequant_1d(g, &format!("blk.{il}.attn_k_norm.weight"))?)?;

                    let p_q_prep = push_pipe(
                        &mut pipes,
                        if cfg.hunyuan {
                            Elem::new_ext(gpu, &keep[i_q_full], &keep[i_dummy], &keep[qnw], &keep[i_dummy], &keep[i_qg], &keep[i_dummy], &keep[i_frame])?.pipe
                        } else {
                            Elem::new(gpu, &keep[i_q_full], &keep[i_dummy], &keep[qnw], &keep[i_dummy], &keep[i_qg])?.pipe
                        },
                    );
                    let p_k_prep = push_pipe(
                        &mut pipes,
                        if cfg.hunyuan {
                            Elem::new_ext(gpu, &keep[i_k], &keep[i_v], &keep[knw], &dec.keep[ikv], &dec.keep[ivv], &keep[i_dummy], &keep[i_frame])?.pipe
                        } else {
                            Elem::new(gpu, &keep[i_k], &keep[i_v], &keep[knw], &dec.keep[ikv], &dec.keep[ivv])?.pipe
                        },
                    );
                    let p_attend = push_pipe(
                        &mut pipes,
                        if cfg.hunyuan {
                            // 32 queries per group, 128-wide packed Q, no gate. Push size is
                            // `AttnPush`'s (32 B: `pos` full width + appended `meta`).
                            gpu.new_pipe(kernels::ATTN_SPV, &[
                                &keep[i_qg], &keep[i_v], &dec.keep[ikv], &dec.keep[ivv], &keep[i_mid16], &keep[i_frame],
                            ], std::mem::size_of::<AttnPush>() as u32, 256, &[(0, cfg.head_dim)])?
                        } else {
                            attn_pipe(gpu, &keep[i_qg], &keep[i_v], &dec.keep[ikv], &dec.keep[ivv], &keep[i_mid16], &keep[i_frame])?
                        },
                    );
                    let nax_env = std::env::var("LUNATIC_ATTN_NAX").ok();
                    // Quality and timing were measured on Qwen3.5-0.8B and 4B / M5 Ultra.
                    // Keep the no-env default on those shapes; other head_dim=256
                    // Qwen3.5 shapes use the same kernel but need their own rows.
                    let nax_shape = (cfg.n_embd == 1024
                        && cfg.head_count == 8
                        && cfg.head_count_kv == 2)
                        || (cfg.n_embd == 2560
                            && cfg.head_count == 16
                            && cfg.head_count_kv == 4);
                    let nax_capable = cfg!(target_os = "macos") && gpu.apple_family() >= 10;
                    let nax_default = nax_shape
                        && nax_capable
                        && gpu.device_name() == "Apple M5 Ultra";
                    let p_attend_nax = if !cfg.hunyuan
                        && cfg.head_dim == 256
                        && nax_capable
                        && nax_env.as_deref() != Some("0")
                        && (nax_default || nax_env.as_deref() == Some("1"))
                    {
                        Some(push_pipe(
                            &mut pipes,
                            kernels::attn_nax_pipe(
                                gpu,
                                &keep[i_qg],
                                &keep[i_v],
                                &dec.keep[ikv],
                                &dec.keep[ivv],
                                &keep[i_mid16],
                                &keep[i_frame],
                                &keep[i_frame],
                            )?,
                        ))
                    } else {
                        None
                    };
                    let mm_out = make_mm_opt(&mut pipes, &keep, &format!("blk.{il}.attn_output.weight"), i_mid16, i_y, true, false, Some((&mut f16_keep, &mut f16_scratch)))?;

                    let (mm_fg_s, mm_fu_s) = if let Some(gu_t) = fused_fg_tiers {
                        (gu_t, [(0usize, 32u32); 3])
                    } else {
                        (
                            make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ffn_gate.weight"), i_x_f16, i_gate, true)?.0,
                            make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ffn_up.weight"), i_x_f16, i_up, true)?.0,
                        )
                    };
                    let spec_mm = SpecAttnLayer {
                        mm_q_s: make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.attn_q.weight"), i_x_f16, i_q_full, false)?.0,
                        mm_k_s: make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.attn_k.weight"), i_x_f16, i_k, false)?.0,
                        mm_v_s: make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.attn_v.weight"), i_x_f16, i_v, false)?.0,
                        mm_out_s: make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.attn_output.weight"), i_mid16, i_y, true)?.0,
                        mm_fg_s,
                        mm_fu_s,
                        mm_fd_s: make_mm_tiers(&mut pipes, &keep, &format!("blk.{il}.ffn_down.weight"), i_mid16, i_y, true)?.0,
                    };

                    layers.push(PfLayer::Attn {
                        p_norm,
                        mm_q,
                        mm_k,
                        mm_v,
                        p_q_prep,
                        p_k_prep,
                        p_attend,
                        p_attend_nax,
                        mm_out,
                        p_post_norm,
                        mm_ffn_gate,
                        mm_ffn_up,
                        p_swiglu,
                        mm_ffn_down,
                        spec_mm,
                    });
                }
                BlockKind::Mtp => {}
            }
        }

        let p_copy_last = push_pipe(
            &mut pipes,
            Elem::new_ext(gpu, &keep[i_h], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &dec.keep[dec.i_h], &keep[i_y], &keep[i_dummy])?.pipe,
        );
        let onw = upload_f32(&mut keep, gpu, &dequant_1d(g, "output_norm.weight")?)?;
        let p_out_norm_spec = push_pipe(
            &mut pipes,
            Elem::new_ext(gpu, &keep[i_h], &keep[i_dummy], &keep[onw], &keep[i_dummy], &keep[i_x_f16], &keep[i_y], &keep[i_dummy])?.pipe,
        );
        let out_w_name = if sc.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let lm_plan = Resident::plan(sc, out_w_name)?;
        let lm_fmt = mm_fmt(lm_plan.canonical)?;
        let lm_is_nvfp4 = lm_plan.canonical == Canonical::Nvfp4;
        let lm_meta_idx = dec.matvecs.iter().position(|m| m.name == out_w_name).context("missing trunk lm_head")?;
        let (mm_lm_spec, mm_lm_rows, mm_lm_k) = make_mm_tiers(&mut pipes, &keep, out_w_name, i_x_f16, i_logits_spec, cfg!(target_os = "macos"))?;
        let p_am1_spec = push_pipe(
            &mut pipes,
            Elem::new(gpu, &keep[i_logits_spec], &keep[i_am_val_spec], &keep[i_dummy], &keep[i_dummy], &keep[i_am_idx_spec])?.pipe,
        );
        let p_am2_spec = push_pipe(
            &mut pipes,
            Elem::new(gpu, &keep[i_am_val_spec], &keep[i_am_idx_spec], &keep[i_dummy], &keep[i_dummy], &keep[i_spec_out])?.pipe,
        );

        Ok(Self {
            max_batch: bmax,
            max_spec,
            pipes,
            keep,
            f16_keep,
            layers,
            i_h,
            i_x_f16,
            i_frame,
            p_copy_last,
            p_out_norm_spec,
            mm_lm_spec,
            mm_lm_rows,
            mm_lm_k,
            lm_fmt,
            lm_is_nvfp4,
            lm_meta_idx,
            i_dummy,
            i_ones_ws,
            gdn_nax,
            p_am1_spec,
            p_am2_spec,
            i_logits_spec,
            i_spec_out,
            i_bak_ssm,
            i_bak_conv,
            wb_bak_ssm: None,
            wb_head64: None,
            ssm_bytes,
            conv_bytes,
            qkv_spec_bufs,
            conv_spec_bufs,
            gb_spec_bufs,
            taps: None,
        })
    }

    pub fn init_dflash_taps(&mut self, gpu: &Gpu, n_embd: usize, target_layers: &[usize], max_tok: usize) -> Result<()> {
        let cap = max_tok.max(self.max_batch).max(self.max_spec);
        let bytes = (cap * target_layers.len() * n_embd * 2) as u64;
        let i_taps = alloc_bytes(&mut self.keep, gpu, bytes)?;
        let p_pack = push_pipe(
            &mut self.pipes,
            Elem::new(gpu, &self.keep[self.i_h], &self.keep[0], &self.keep[0], &self.keep[0], &self.keep[i_taps])?.pipe,
        );
        self.taps = Some(PfTaps {
            target_layers: target_layers.to_vec(),
            i_taps,
            p_pack,
            max_tok: cap,
        });
        Ok(())
    }

    pub fn taps_buf(&self) -> Option<&Buf> {
        self.taps.as_ref().map(|t| &self.keep[t.i_taps])
    }

    pub fn run(&self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, tokens: &[u32], pos0: u32) -> Result<(u32, f64)> {
        self.run_inner(dec, gpu, g, tokens, pos0, false, 0, PfTail::DecodeHead)
    }

    /// Run hardware-matrix prefill trunk without evaluating the final vocabulary projection (`248K` LM head).
    pub fn run_no_head(&self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, tokens: &[u32], pos0: u32) -> Result<f64> {
        Ok(self.run_inner(dec, gpu, g, tokens, pos0, false, 0, PfTail::None)?.1)
    }

    pub(crate) fn run_translation(&self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, tokens: &[u32], pos0: u32) -> Result<(u32, f64)> {
        debug_assert!(dec.cfg.hunyuan);
        self.run_inner(dec, gpu, g, tokens, pos0, true, 0, PfTail::DecodeHead)
    }

    pub(crate) fn translation_prompt(&self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, tokens: &[u32], base: u32) -> Result<u32> {
        ensure!(dec.cfg.hunyuan && base as usize + tokens.len() <= dec.ctx as usize, "invalid translation slot");
        Ok(self.run_inner(dec, gpu, g, tokens, 0, true, base, PfTail::DecodeHead)?.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner(
        &self,
        dec: &GpuDecode,
        gpu: &Gpu,
        g: &Gguf,
        tokens: &[u32],
        pos0: u32,
        narrow: bool,
        base: u32,
        tail: PfTail<'_>,
    ) -> Result<(u32, f64)> {
        ensure!(!tokens.is_empty(), "prefill tokens must be non-empty");
        let cfg = &dec.cfg;
        let e = cfg.n_embd as usize;
        let ffn = cfg.n_ff;
        let cd = cfg.conv_dim();
        let hd = cfg.head_dim;
        let nh = cfg.head_count;
        let nkv = cfg.head_count_kv;
        let hv = cfg.dt_rank;
        let eps = cfg.rms_eps;

        let mut total_gpu = 0.0f64;
        let mut cur_pos = pos0;
        let relocated = if base != 0 { 0x2000_0000 } else { 0 };
        let mut offset = 0usize;
        let mut frame = [0u32; 9];
        frame[8] = base;
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;

        while offset < tokens.len() {
            cancel::check()?;
            let chunk_len = (tokens.len() - offset).min(self.max_batch);
            let is_last_chunk = offset + chunk_len == tokens.len();
            let n_tok = chunk_len as u32;

            let mut h_host = vec![0f32; chunk_len * e];
            for (ti, &tok) in tokens[offset..offset + chunk_len].iter().enumerate() {
                let dst = &mut h_host[ti * e..(ti + 1) * e];
                dec.emb_reader.dequant_row(tok as usize, dst)?;
            }
            gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&h_host))?;

            let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(self.layers.len() * 14 + 6);
            let mut cmds: Vec<(bool, usize, usize, u32, u32, bool)> = Vec::with_capacity(self.layers.len() * 14 + 6);

            let mut add_pf = |pi: usize, p: Vec<u8>, gx: u32, gy: u32, bar: bool| {
                let idx = pushes.len();
                pushes.push(p);
                cmds.push((false, pi, idx, gx, gy, bar));
            };
            let add_mm = |add_pf: &mut dyn FnMut(usize, Vec<u8>, u32, u32, bool), mm: &MmOp, bar: bool| {
                let pc = PcQ4Mm { m: mm.rows, n: n_tok, k: mm.k, split_k: 1, hc: 0 };
                let (pipe, bn) = mm.tile_for(n_tok);
                // A multiply that reads a 16-bit copy waits for its dequantizing dispatch whatever the caller asked for.
                let bar = match mm.copies_for(n_tok) {
                    Some(pd) => {
                        add_pf(pd, bytemuck::bytes_of(&pc).to_vec(), (mm.rows * (mm.k / 32) * 4).div_ceil(128), 1, true);
                        true
                    }
                    None => bar,
                };
                add_pf(pipe, bytemuck::bytes_of(&pc).to_vec(), mm.rows.div_ceil(mm.bm), n_tok.div_ceil(bn), bar);
            };

            for (li, layer) in self.layers.iter().enumerate() {
                let fuse_prev_add = u32::from(li > 0);
                match layer {
                    PfLayer::Gdn {
                        blk,
                        p_norm,
                        mm_qkv,
                        mm_gate,
                        mm_beta,
                        mm_alpha,
                        p_ab,
                        p_conv,
                        p_gdn_chunk,
                        p_gate_norm,
                        mm_out,
                        p_post_norm,
                        mm_ffn_gate,
                        mm_ffn_up,
                        p_swiglu,
                        mm_ffn_down,
                        ..
                    } => {
                        add_pf(*p_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, fuse_prev_add, 1, 0), n_tok, 1, true);
                        let mut tapped = false;
                        if let Some(taps) = &self.taps {
                            if offset + chunk_len <= taps.max_tok {
                                if let Some(ti) = taps.target_layers.iter().position(|&tl| tl == li) {
                                    let a1 = (taps.target_layers.len() as u32) | ((ti as u32) << 16);
                                    add_pf(taps.p_pack, elementwise::push(elementwise::PF_PACK_TAP_F16, n_tok * e as u32, 0.0, 0.0, e as u32, a1, offset as u32), (n_tok * e as u32).div_ceil(256), 1, true);
                                    tapped = true;
                                }
                            }
                        }
                        add_mm(&mut add_pf, mm_qkv, !tapped);
                        add_mm(&mut add_pf, mm_gate, false);
                        add_mm(&mut add_pf, mm_beta, false);
                        add_mm(&mut add_pf, mm_alpha, false);

                        add_pf(*p_ab, elementwise::push(elementwise::PF_GDN_AB_CONV, n_tok, 0.0, 0.0, hv, 0, 0), (n_tok * hv).div_ceil(256), 1, true);
                        add_pf(*p_conv, elementwise::push(elementwise::PF_GDN_AB_CONV, cd, 0.0, 0.0, n_tok, 2, blk * 3 * cd), cd.div_ceil(256), 1, false);

                        let gdn_pc = PcQ4GdnChunk {
                            block: *blk,
                            n_v_heads: hv,
                            n_k_heads: cfg.n_group,
                            conv_dim: cd,
                            snap_stride: if dec.gdn_f16 { 0x8000_0000 } else { 0 },
                            n_tokens: n_tok,
                        };
                        if let Some(gdn) = &self.gdn_nax {
                            let pc = gdn_pc;
                            let pcb = bytemuck::bytes_of(&pc).to_vec();
                            add_pf(gdn.solve, pcb.clone(), cfg.n_group, n_tok.div_ceil(GDN_NAX_BLOCK as u32), true);
                            add_pf(gdn.scan, pcb, hv, gdn.scan_gy, true);
                        } else {
                            add_pf(*p_gdn_chunk, bytemuck::bytes_of(&gdn_pc).to_vec(), hv, kernels::Q4_GDN_CHUNK_GY, true);
                        }
                        add_pf(*p_gate_norm, elementwise::push(elementwise::PF_GDN_GATE_F16, 0, eps, 0.0, 1, cfg.d_state, 0), n_tok * hv, 1, true);
                        add_mm(&mut add_pf, mm_out, true);

                        add_pf(*p_post_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), n_tok, 1, true);
                        add_mm(&mut add_pf, mm_ffn_gate, true);
                        let swiglu_a1 = if mm_ffn_up.rows > 0 {
                            add_mm(&mut add_pf, mm_ffn_up, false);
                            0
                        } else {
                            ffn
                        };
                        add_pf(*p_swiglu, elementwise::push(elementwise::PF_SWIGLU_F16, n_tok * ffn, 0.0, 0.0, 1, swiglu_a1, 0), (n_tok * ffn).div_ceil(256), 1, true);
                        add_mm(&mut add_pf, mm_ffn_down, true);
                    }
                    PfLayer::Attn {
                        p_norm,
                        mm_q,
                        mm_k,
                        mm_v,
                        p_q_prep,
                        p_k_prep,
                        p_attend,
                        p_attend_nax,
                        mm_out,
                        p_post_norm,
                        mm_ffn_gate,
                        mm_ffn_up,
                        p_swiglu,
                        mm_ffn_down,
                        spec_mm,
                    } => {
                        // Small translation suffixes reuse the verifier's narrow GEMMs.
                        // Decision scoring retains its batch-invariant reduction schedule.
                        let project = |mm: &MmOp, tiers: SpecTiers, bar, add: &mut dyn FnMut(usize, Vec<u8>, u32, u32, bool)| {
                            // Avoid a mostly empty 64-column tile at the first two boundaries.
                            if narrow && (n_tok <= 48 || (65..=96).contains(&n_tok)) {
                                let (tier, bn) = match n_tok {
                                    1..=4 => (0, 4),
                                    5..=8 => (1, 8),
                                    _ => (2, 16),
                                };
                                let (pi_t, bm) = tiers[tier];
                                let pc = PcQ4Mm { m: mm.rows, n: n_tok, k: mm.k, split_k: 1, hc: 0 };
                                add(pi_t, bytemuck::bytes_of(&pc).to_vec(), mm.rows.div_ceil(bm), n_tok.div_ceil(bn), bar);
                            } else {
                                add_mm(add, mm, bar);
                            }
                        };
                        add_pf(*p_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, fuse_prev_add, 1, 0), n_tok, 1, true);
                        let mut tapped = false;
                        if let Some(taps) = &self.taps {
                            if offset + chunk_len <= taps.max_tok {
                                if let Some(ti) = taps.target_layers.iter().position(|&tl| tl == li) {
                                    let a1 = (taps.target_layers.len() as u32) | ((ti as u32) << 16);
                                    add_pf(taps.p_pack, elementwise::push(elementwise::PF_PACK_TAP_F16, n_tok * e as u32, 0.0, 0.0, e as u32, a1, offset as u32), (n_tok * e as u32).div_ceil(256), 1, true);
                                    tapped = true;
                                }
                            }
                        }
                        project(mm_q, spec_mm.mm_q_s, !tapped, &mut add_pf);
                        project(mm_k, spec_mm.mm_k_s, false, &mut add_pf);
                        project(mm_v, spec_mm.mm_v_s, false, &mut add_pf);

                        add_pf(*p_q_prep, elementwise::push(elementwise::PF_ATTN_PREP_KV, hd, eps, cfg.rope_base, nh, cfg.rope_dims, cfg.q_prep_pos(cur_pos)), n_tok * nh, 1, true);
                        add_pf(*p_k_prep, elementwise::push(elementwise::PF_ATTN_PREP_KV, hd, eps, cfg.rope_base, nkv, cfg.rope_dims, cur_pos | relocated | 0x8000_0000), n_tok * nkv, 1, false);

                        let ap = AttnPush {
                            op: cfg.prefill_op(),
                            pos: cur_pos | relocated,
                            ctx: if cfg.hunyuan { n_tok } else { dec.ctx },
                            n_heads: nh,
                            n_kv: nkv,
                            hd,
                            scale: dec.scale,
                            meta: n_tok,
                        };
                        let use_nax = relocated == 0 && p_attend_nax.is_some();
                        let att_gx = if use_nax {
                            n_tok.div_ceil(32) * nh
                        } else if hd == 256 || cfg.hunyuan {
                            n_tok.div_ceil(32) * nh
                        } else {
                            n_tok * nh
                        };
                        let att_pi = if use_nax {
                            (*p_attend_nax).unwrap()
                        } else {
                            *p_attend
                        };
                        add_pf(
                            att_pi,
                            bytemuck::bytes_of(&ap).to_vec(),
                            att_gx,
                            1,
                            true,
                        );
                        project(mm_out, spec_mm.mm_out_s, true, &mut add_pf);

                        add_pf(*p_post_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), n_tok, 1, true);
                        project(mm_ffn_gate, spec_mm.mm_fg_s, true, &mut add_pf);
                        let swiglu_a1 = if mm_ffn_up.rows > 0 {
                            project(mm_ffn_up, spec_mm.mm_fu_s, false, &mut add_pf);
                            0
                        } else {
                            ffn
                        };
                        add_pf(*p_swiglu, elementwise::push(elementwise::PF_SWIGLU_F16, n_tok * ffn, 0.0, 0.0, 1, swiglu_a1, 0), (n_tok * ffn).div_ceil(256), 1, true);
                        project(mm_ffn_down, spec_mm.mm_fd_s, true, &mut add_pf);
                    }
                }
            }

            if is_last_chunk {
                match tail {
                    PfTail::DecodeHead => {
                        add_pf(self.p_copy_last, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 2, 1, n_tok - 1), 1, 1, true);
                        let n_st = dec.steps.len();
                        if let Step::Fixed(pi_on, _, g_on) = &dec.steps[n_st - 4] {
                            let idx = pushes.len();
                            pushes.push(elementwise::push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0));
                            cmds.push((true, *pi_on, idx, *g_on, 1, true));
                        }
                        for st in &dec.steps[n_st - 3..] {
                            if let Step::Fixed(pi, pb, gx) = st {
                                let idx = pushes.len();
                                pushes.push(pb.clone());
                                cmds.push((true, *pi, idx, *gx, 1, true));
                            }
                        }
                    }
                    PfTail::None => {}
                    PfTail::AllNormF16 { .. } => {
                        add_pf(self.p_out_norm_spec, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), n_tok, 1, true);
                    }
                }
            }

            let mut items: Vec<Item> = Vec::with_capacity(2 + cmds.len());
            if offset == 0 {
                if let PfTail::AllNormF16 { bak_ssm } = tail {
                    items.push(Item::Copy(&dec.keep[dec.i_ssm], 0, bak_ssm, 0, self.ssm_bytes));
                    items.push(Item::Copy(&dec.keep[dec.i_conv_state], 0, &self.keep[self.i_bak_conv], 0, self.conv_bytes));
                }
            }
            items.extend(cmds.iter().map(|&(is_dec, pi, push_i, gx, gy, bar)| {
                let pipe = if is_dec { &dec.pipes[pi] } else { &self.pipes[pi] };
                Item::Dispatch2(pipe, &pushes[push_i], gx, gy, bar)
            }));
            total_gpu += gpu.run_items(&items, 1)?;

            cur_pos += n_tok;
            offset += chunk_len;
        }

        if matches!(tail, PfTail::DecodeHead) {
            let mut am = [0u32; 1];
            gpu.read_buf(&dec.keep[dec.i_argmax], bytemuck::cast_slice_mut(&mut am))?;
            Ok((am[0], total_gpu))
        } else {
            Ok((0, total_gpu))
        }
    }

    /// Run hardware-matrix prefill on `tokens` starting at `pos0` and return `(final_logits_f32, gpu_secs)`.
    pub fn run_logits(&self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, tokens: &[u32], pos0: u32) -> Result<(Vec<f32>, f64)> {
        let (_, gpu_secs) = self.run(dec, gpu, g, tokens, pos0)?;
        let logits = dec.read_role(gpu, "logits")?;
        Ok((logits, gpu_secs))
    }

    /// Run read-only segmented hardware-matrix prefill across `segs` sharing `pos0`, returning per-segment logits.
    /// Leaves `dec.i_ssm`, `dec.i_conv_state`, and prefix KV `[0..pos0)` untouched!
    pub fn run_segmented(&self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, segs: &[&[u32]], pos0: u32) -> Result<(Vec<Vec<f32>>, f64)> {
        self.segmented_rows(dec, gpu, g, segs, pos0, &[], || dec.read_role(gpu, "logits"))
    }

    /// Pack independent Hy-MT3 prompts into the same matrix dispatches, but
    /// write their KV rows directly into the ranges reserved for decode.
    pub(crate) fn translation_prompts(
        &self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, prompts: &[&[u32]], bases: &[u32], shared: u32,
    ) -> Result<Vec<u32>> {
        ensure!(dec.cfg.hunyuan && prompts.len() == bases.len(), "invalid translation slots");
        let (ids, _) = self.segmented_rows(dec, gpu, g, prompts, shared, bases, || {
            let mut id = [0u32];
            gpu.read_buf(&dec.keep[dec.i_argmax], bytemuck::cast_slice_mut(&mut id))?;
            Ok(id[0])
        })?;
        Ok(ids)
    }

    fn segmented_rows<T>(
        &self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, segs: &[&[u32]], pos0: u32,
        bases: &[u32], read_row: impl Fn() -> Result<T>,
    ) -> Result<(Vec<T>, f64)> {
        if segs.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        anyhow::ensure!(segs.len() <= 256, "run_segmented supports <= 256 segments, got {}", segs.len());
        let sub_n: usize = segs.iter().map(|s| s.len()).sum();
        anyhow::ensure!(sub_n > 0 && sub_n <= self.max_batch, "sub_n {sub_n} out of range 1..={}", self.max_batch);

        let cfg = &dec.cfg;
        let e = cfg.n_embd as usize;
        let ffn = cfg.n_ff;
        let cd = cfg.conv_dim();
        let hd = cfg.head_dim;
        let nh = cfg.head_count;
        let nkv = cfg.head_count_kv;
        let hv = cfg.dt_rank;
        let eps = cfg.rms_eps;

        let mut h_host = vec![0f32; sub_n * e];
        let mut frame = vec![0u32; 8 + sub_n + segs.len() * 4];
        let n_segs = segs.len() as u32;
        frame[0] = pos0;
        frame[3] = (sub_n as u32) | 0x4000_0000;
        frame[5] = n_segs;
        frame[6] = (8 + sub_n) as u32;

        let mut cur_off = 0usize;
        let mut max_seg_len = 0u32;
        let mut seg_ranges: Vec<(usize, usize)> = Vec::with_capacity(segs.len());
        for (si, suf) in segs.iter().enumerate() {
            anyhow::ensure!(!suf.is_empty(), "empty suffix in run_segmented");
            // Dense translation has no recurrent start flags. Reuse the start
            // word for the physical KV base, indexed by the packed Q offset.
            frame[8 + cur_off] = if bases.is_empty() { 1 } else { bases[si] };
            for (ti, &tok) in suf.iter().enumerate() {
                let g_tok = cur_off + ti;
                let dst = &mut h_host[g_tok * e..(g_tok + 1) * e];
                dec.emb_reader.dequant_row(tok as usize, dst)?;
            }
            let stab = 8 + sub_n + si * 4;
            frame[stab] = cur_off as u32;
            frame[stab + 1] = suf.len() as u32;
            if cfg.hunyuan {
                frame[stab + 2] = bases.get(si).copied().unwrap_or(cur_off as u32);
            }
            max_seg_len = max_seg_len.max(suf.len() as u32);
            seg_ranges.push((cur_off, suf.len()));
            cur_off += suf.len();
        }

        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&h_host))?;
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;

        let n_tok = sub_n as u32;
        let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(self.layers.len() * 14 + 64);
        let mut cmds: Vec<(bool, usize, usize, u32, u32, u32, bool)> = Vec::with_capacity(self.layers.len() * 14 + 64);

        let mut add_pf = |pi: usize, p: Vec<u8>, gx: u32, gy: u32, gz: u32, bar: bool| {
            let idx = pushes.len();
            pushes.push(p);
            cmds.push((false, pi, idx, gx, gy, gz, bar));
        };
        let add_mm = |add_pf: &mut dyn FnMut(usize, Vec<u8>, u32, u32, u32, bool), mm: &MmOp, bar: bool| {
            let pc = PcQ4Mm { m: mm.rows, n: n_tok, k: mm.k, split_k: 1, hc: 0 };
            let (pipe, bn) = mm.tile_for(n_tok);
            let bar = match mm.copies_for(n_tok) {
                Some(pd) => {
                    add_pf(pd, bytemuck::bytes_of(&pc).to_vec(), (mm.rows * (mm.k / 32) * 4).div_ceil(128), 1, 1, true);
                    true
                }
                None => bar,
            };
            add_pf(pipe, bytemuck::bytes_of(&pc).to_vec(), mm.rows.div_ceil(mm.bm), n_tok.div_ceil(bn), 1, bar);
        };

        for (li, layer) in self.layers.iter().enumerate() {
            let fuse_prev_add = u32::from(li > 0);
            match layer {
                PfLayer::Gdn {
                    blk,
                    p_norm,
                    mm_qkv,
                    mm_gate,
                    mm_beta,
                    mm_alpha,
                    p_ab,
                    p_conv,
                    p_gdn_chunk,
                    p_gate_norm,
                    mm_out,
                    p_post_norm,
                    mm_ffn_gate,
                    mm_ffn_up,
                    p_swiglu,
                    mm_ffn_down,
                    ..
                } => {
                    add_pf(*p_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, fuse_prev_add, 1, 0), n_tok, 1, 1, true);
                    add_mm(&mut add_pf, mm_qkv, true);
                    add_mm(&mut add_pf, mm_gate, false);
                    add_mm(&mut add_pf, mm_beta, false);
                    add_mm(&mut add_pf, mm_alpha, false);

                    add_pf(*p_ab, elementwise::push(elementwise::PF_GDN_AB_CONV, n_tok, 0.0, 0.0, hv, 0, 0), (n_tok * hv).div_ceil(256), 1, 1, true);
                    add_pf(*p_conv, elementwise::push(elementwise::PF_GDN_AB_CONV, cd, 0.0, 0.0, n_tok, 4, blk * 3 * cd), cd.div_ceil(256), 1, 1, false);

                    let gdn_pc = PcQ4GdnChunk {
                        block: *blk,
                        n_v_heads: hv,
                        n_k_heads: cfg.n_group,
                        conv_dim: cd,
                        snap_stride: if dec.gdn_f16 { 0x8000_0000 } else { 0 },
                        n_tokens: 0,
                    };
                    add_pf(*p_gdn_chunk, bytemuck::bytes_of(&gdn_pc).to_vec(), hv, kernels::Q4_GDN_CHUNK_GY, n_segs, true);
                    add_pf(*p_gate_norm, elementwise::push(elementwise::PF_GDN_GATE_F16, 0, eps, 0.0, 1, cfg.d_state, 0), n_tok * hv, 1, 1, true);
                    add_mm(&mut add_pf, mm_out, true);

                    add_pf(*p_post_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), n_tok, 1, 1, true);
                    add_mm(&mut add_pf, mm_ffn_gate, true);
                    let swiglu_a1 = if mm_ffn_up.rows > 0 {
                        add_mm(&mut add_pf, mm_ffn_up, false);
                        0
                    } else {
                        ffn
                    };
                    add_pf(*p_swiglu, elementwise::push(elementwise::PF_SWIGLU_F16, n_tok * ffn, 0.0, 0.0, 1, swiglu_a1, 0), (n_tok * ffn).div_ceil(256), 1, 1, true);
                    add_mm(&mut add_pf, mm_ffn_down, true);
                }
                PfLayer::Attn {
                    p_norm,
                    mm_q,
                    mm_k,
                    mm_v,
                    p_q_prep,
                    p_k_prep,
                    p_attend,
                    p_attend_nax: _,
                    mm_out,
                    p_post_norm,
                    mm_ffn_gate,
                    mm_ffn_up,
                    p_swiglu,
                    mm_ffn_down,
                    ..
                } => {
                    add_pf(*p_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, fuse_prev_add, 1, 0), n_tok, 1, 1, true);
                    add_mm(&mut add_pf, mm_q, true);
                    add_mm(&mut add_pf, mm_k, false);
                    add_mm(&mut add_pf, mm_v, false);

                    for (si, &(seg_off, seg_len)) in seg_ranges.iter().enumerate() {
                        let sl = seg_len as u32;
                        let so = seg_off as u32;
                        let relocated = if bases.is_empty() { 0 } else { 0x2000_0000 };
                        add_pf(*p_q_prep, elementwise::push(elementwise::PF_ATTN_PREP_KV, hd, eps, cfg.rope_base, nh | (so << 16), cfg.rope_dims, cfg.q_prep_pos(pos0)), sl * nh, 1, 1, si == 0);
                        add_pf(*p_k_prep, elementwise::push(elementwise::PF_ATTN_PREP_KV, hd, eps, cfg.rope_base, nkv | (so << 16), cfg.rope_dims, pos0 | relocated | 0x8000_0000), sl * nkv, 1, 1, false);
                    }

                    let ap = AttnPush {
                        op: cfg.prefill_op(),
                        pos: 0xFFFF_FFFE,
                        ctx: dec.ctx,
                        n_heads: nh,
                        n_kv: nkv,
                        hd,
                        scale: dec.scale,
                        meta: 0,
                    };
                    let att_gx = if hd == 256 || cfg.hunyuan { max_seg_len.div_ceil(32) * nh } else { max_seg_len * nh };
                    add_pf(*p_attend, bytemuck::bytes_of(&ap).to_vec(), att_gx, 1, n_segs, true);
                    add_mm(&mut add_pf, mm_out, true);

                    add_pf(*p_post_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), n_tok, 1, 1, true);
                    add_mm(&mut add_pf, mm_ffn_gate, true);
                    let swiglu_a1 = if mm_ffn_up.rows > 0 {
                        add_mm(&mut add_pf, mm_ffn_up, false);
                        0
                    } else {
                        ffn
                    };
                    add_pf(*p_swiglu, elementwise::push(elementwise::PF_SWIGLU_F16, n_tok * ffn, 0.0, 0.0, 1, swiglu_a1, 0), (n_tok * ffn).div_ceil(256), 1, 1, true);
                    add_mm(&mut add_pf, mm_ffn_down, true);
                }
            }
        }

        let items: Vec<Item> = cmds
            .iter()
            .map(|&(is_dec, pi, push_i, gx, gy, gz, bar)| {
                let pipe = if is_dec { &dec.pipes[pi] } else { &self.pipes[pi] };
                Item::Dispatch3(pipe, &pushes[push_i], gx, gy, gz, bar)
            })
            .collect();
        let mut total_gpu = gpu.run_items(&items, 1)?;

        let n_st = dec.steps.len();
        let mut out_logits = Vec::with_capacity(segs.len());
        for &(seg_off, seg_len) in &seg_ranges {
            let last_tok = (seg_off + seg_len - 1) as u32;
            let mut h_pushes: Vec<Vec<u8>> = Vec::with_capacity(5);
            let mut h_meta: Vec<(bool, usize, usize, u32)> = Vec::with_capacity(5);
            h_pushes.push(elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 2, 1, last_tok));
            if let Step::Fixed(pi_on, _, g_on) = &dec.steps[n_st - 4] {
                h_pushes.push(elementwise::push(elementwise::RMS_NORM_QUANT, e as u32, eps, 0.0, 0, 0, 0));
                h_meta.push((false, self.p_copy_last, 0, 1));
                h_meta.push((true, *pi_on, 1, *g_on));
            }
            for st in &dec.steps[n_st - 3..] {
                if let Step::Fixed(pi, pb, gx) = st {
                    let idx = h_pushes.len();
                    h_pushes.push(pb.clone());
                    h_meta.push((true, *pi, idx, *gx));
                }
            }
            let h_items: Vec<Item> = h_meta
                .iter()
                .map(|&(is_dec, pi, pi_push, gx)| {
                    let pipe = if is_dec { &dec.pipes[pi] } else { &self.pipes[pi] };
                    Item::Dispatch2(pipe, &h_pushes[pi_push], gx, 1, true)
                })
                .collect();
            total_gpu += gpu.run_items(&h_items, 1)?;
            out_logits.push(read_row()?);
        }

        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&[0u32; 8]))?;
        Ok((out_logits, total_gpu))
    }

    /// Zero-copy unified-memory slice of FP16 verify logits for row `row` (`[vocab] u16`).
    /// Call immediately after `verify_batch_tree_opts(..., false)` or `verify_batch_tree(...)` on macOS UMA.
    pub fn logits_spec_f16_row(&self, row: usize, vocab: usize) -> &[u16] {
        assert!(row < self.max_spec);
        let ptr = self.keep[self.i_logits_spec].ptr as *const u16;
        assert!(!ptr.is_null(), "i_logits_spec must be host-visible on UMA");
        unsafe { std::slice::from_raw_parts(ptr.add(row * vocab), vocab) }
    }

    /// Dynamic `1 <= tokens.len() <= 16` speculative verify pass (linear chain wrapper around `verify_batch_tree`).
    pub fn verify_batch(&self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, tokens: &[u32], pos0: u32) -> Result<(Vec<u32>, f64)> {
        self.verify_batch_tree(dec, gpu, g, tokens, pos0, None)
    }

    /// Dynamic `1 <= tokens.len() <= 16` 2-branch `Weaver` tree speculative verify pass!
    /// When `branch == Some((l_main, parent_b))` (`1 <= l_main < tokens.len()`, `parent_b + 1 < l_main`):
    /// - `tokens[0..l_main]` is the primary trunk at positions `pos0 .. pos0 + l_main - 1`
    /// - `tokens[l_main..]` is an alternate top-2 branch rooted at `tokens[parent_b]` (positions `pos0 + parent_b + 1 ..`)!
    pub fn verify_batch_tree(
        &self,
        dec: &GpuDecode,
        gpu: &Gpu,
        g: &Gguf,
        tokens: &[u32],
        pos0: u32,
        branch: Option<(usize, usize)>,
    ) -> Result<(Vec<u32>, f64)> {
        self.verify_batch_tree_opts(dec, gpu, g, tokens, pos0, branch, true)
    }

    pub fn verify_batch_tree_opts(
        &self,
        dec: &GpuDecode,
        gpu: &Gpu,
        g: &Gguf,
        tokens: &[u32],
        pos0: u32,
        branch: Option<(usize, usize)>,
        want_argmax: bool,
    ) -> Result<(Vec<u32>, f64)> {
        self.run_rows(dec, gpu, g, tokens, pos0, branch, want_argmax, &[])
    }

    pub(crate) fn run_rows(
        &self, dec: &GpuDecode, gpu: &Gpu, g: &Gguf, tokens: &[u32], pos0: u32,
        branch: Option<(usize, usize)>, want_argmax: bool, slots: &[[u32; 2]],
    ) -> Result<(Vec<u32>, f64)> {
        let n = tokens.len();
        ensure!(n >= 1 && n <= self.max_spec, "verify_batch: len {n} out of 1..={}", self.max_spec);
        let independent = !slots.is_empty();
        if independent {
            ensure!(dec.cfg.hunyuan && slots.len() == n && branch.is_none(), "invalid translation rows");
            // Header stays zero (not segmented prefill). Both prep and attention
            // index the same (KV base, RoPE position) pair by compacted row.
            let mut frame = [0u32; 8 + 2 * MAX_SPEC_ROWS];
            for (pair, &[base, pos]) in frame[8..].chunks_exact_mut(2).zip(slots) {
                ensure!(pos >= pos0 && base.saturating_add(pos) < dec.ctx, "translation slot overflow");
                pair.copy_from_slice(&[base, pos]);
            }
            gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        }
        let (tree_l_main, tree_parent) = if let Some((lm, pb)) = branch {
            ensure!(cfg!(target_os = "macos") && lm >= 2 && lm < n && pb + 1 < lm, "invalid tree branch ({lm}, {pb}) for n={n}");
            (lm as u32, pb as u32)
        } else {
            (0u32, 0u32)
        };
        let cfg = &dec.cfg;
        let e = cfg.n_embd as usize;
        let ffn = cfg.n_ff;
        let cd = cfg.conv_dim();
        let hd = cfg.head_dim;
        let nh = cfg.head_count;
        let nkv = cfg.head_count_kv;
        let hv = cfg.dt_rank;
        let eps = cfg.rms_eps;
        let n_tok = n as u32;

        let mut h_host = vec![0f32; n * e];
        for (ti, &tok) in tokens.iter().enumerate() {
            let dst = &mut h_host[ti * e..(ti + 1) * e];
            dec.emb_reader.dequant_row(tok as usize, dst)?;
        }
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&h_host))?;

        let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(self.layers.len() * 14 + 6);
        let mut cmds: Vec<(usize, usize, u32, u32, bool)> = Vec::with_capacity(self.layers.len() * 14 + 6);
        let mut add_pf = |pi: usize, p: Vec<u8>, gx: u32, gy: u32, bar: bool| {
            let idx = pushes.len();
            pushes.push(p);
            cmds.push((pi, idx, gx, gy, bar));
        };
        let tier = if n <= 4 { 0usize } else if n <= 8 { 1usize } else { 2usize };
        let add_mm_pipe = |add_pf: &mut dyn FnMut(usize, Vec<u8>, u32, u32, bool), pipes_t: SpecTiers, rows: u32, k: u32, bar: bool| {
            let (pi_t, bm_t) = pipes_t[tier];
            let pc = PcQ4Mm { m: rows, n: n_tok, k, split_k: 1, hc: 0 };
            add_pf(pi_t, bytemuck::bytes_of(&pc).to_vec(), rows.div_ceil(bm_t), 1, bar);
        };

        for (li, layer) in self.layers.iter().enumerate() {
            let fuse_prev_add = u32::from(li > 0);
            match layer {
                PfLayer::Gdn {
                    blk,
                    p_norm,
                    mm_qkv,
                    mm_gate,
                    mm_beta,
                    mm_alpha,
                    p_gate_norm,
                    mm_out,
                    p_post_norm,
                    mm_ffn_gate,
                    mm_ffn_up,
                    p_swiglu,
                    mm_ffn_down,
                    spec,
                    spec_mm,
                    ..
                } => {
                    let (mm_gate_s, mm_beta_s, mm_alpha_s, mm_out_s, mm_fg_s, mm_fu_s, mm_fd_s) = *spec_mm;
                    add_pf(*p_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, fuse_prev_add, 1, 0), n_tok, 1, true);
                    let mut tapped = false;
                    if let Some(taps) = &self.taps {
                        if let Some(ti) = taps.target_layers.iter().position(|&tl| tl == li) {
                            let a1 = (taps.target_layers.len() as u32) | ((ti as u32) << 16);
                            add_pf(taps.p_pack, elementwise::push(elementwise::PF_PACK_TAP_F16, n_tok * e as u32, 0.0, 0.0, e as u32, a1, 0), (n_tok * e as u32).div_ceil(256), 1, true);
                            tapped = true;
                        }
                    }
                    add_mm_pipe(&mut add_pf, spec.mm_qkv_s, mm_qkv.rows, mm_qkv.k, !tapped);
                    add_mm_pipe(&mut add_pf, mm_gate_s, mm_gate.rows, mm_gate.k, false);
                    add_mm_pipe(&mut add_pf, mm_beta_s, mm_beta.rows, mm_beta.k, false);
                    add_mm_pipe(&mut add_pf, mm_alpha_s, mm_alpha.rows, mm_alpha.k, false);

                    let conv_a0 = n_tok | (tree_l_main << 16) | (tree_parent << 24);
                    add_pf(spec.p_ab_spec, elementwise::push(elementwise::PF_GDN_AB_CONV, n_tok, 0.0, 0.0, hv, 0, 0), (n_tok * hv).div_ceil(256), 1, true);
                    add_pf(spec.p_conv_spec, elementwise::push(elementwise::PF_GDN_AB_CONV, cd, 0.0, 0.0, conv_a0, 2, blk * 3 * cd), cd.div_ceil(256), 1, false);

                    if cfg!(target_os = "macos") && cfg.d_state == 128 {
                        let kd = cfg.key_dim();
                        let eff_nk = cfg.n_group | 0x8000_0000 | 0x4000_0000 | (n_tok << 16);
                        let st_f16_bit = if dec.gdn_f16 { 0x2000_0000 } else { 0 };
                        // `ReplaySSM` (`read_only = 0x2000_0000`): leaves `dec.i_ssm` untouched during verify (zero `snap_gdn` writes, zero `state` writes!).
                        let dp = DeltaPush {
                            block: *blk | (tree_l_main << 16) | (tree_parent << 24),
                            s_v: cfg.d_state | 0x8000_0000 | 0x4000_0000 | st_f16_bit,
                            n_k_heads: eff_nk,
                            q_base: eps.to_bits(),
                            k_base: kd,
                            v_base: (2 * kd) | 0x2000_0000,
                        };
                        add_pf(spec.p_gdn_replay, bytemuck::bytes_of(&dp).to_vec(), hv * 4, 1, true);
                    } else {
                        let gdn_pc = PcQ4GdnChunk {
                            block: *blk,
                            n_v_heads: hv,
                            n_k_heads: cfg.n_group,
                            conv_dim: cd,
                            snap_stride: 0,
                            n_tokens: n_tok,
                        };
                        add_pf(spec.p_gdn_replay, bytemuck::bytes_of(&gdn_pc).to_vec(), hv, kernels::Q4_GDN_CHUNK_GY, true);
                    }
                    add_pf(*p_gate_norm, elementwise::push(elementwise::PF_GDN_GATE_F16, 0, eps, 0.0, 1, cfg.d_state, 0), n_tok * hv, 1, true);
                    add_mm_pipe(&mut add_pf, mm_out_s, mm_out.rows, mm_out.k, true);

                    add_pf(*p_post_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), n_tok, 1, true);
                    add_mm_pipe(&mut add_pf, mm_fg_s, mm_ffn_gate.rows, mm_ffn_gate.k, true);
                    let swiglu_a1 = if mm_ffn_up.rows > 0 {
                        add_mm_pipe(&mut add_pf, mm_fu_s, mm_ffn_up.rows, mm_ffn_up.k, false);
                        0
                    } else {
                        ffn
                    };
                    add_pf(*p_swiglu, elementwise::push(elementwise::PF_SWIGLU_F16, n_tok * ffn, 0.0, 0.0, 1, swiglu_a1, 0), (n_tok * ffn).div_ceil(256), 1, true);
                    add_mm_pipe(&mut add_pf, mm_fd_s, mm_ffn_down.rows, mm_ffn_down.k, true);
                }
                PfLayer::Attn {
                    p_norm,
                    mm_q,
                    mm_k,
                    mm_v,
                    p_q_prep,
                    p_k_prep,
                    p_attend,
                    p_attend_nax: _,
                    mm_out,
                    p_post_norm,
                    mm_ffn_gate,
                    mm_ffn_up,
                    p_swiglu,
                    mm_ffn_down,
                    spec_mm,
                } => {
                    add_pf(*p_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, fuse_prev_add, 1, 0), n_tok, 1, true);
                    let mut tapped = false;
                    if let Some(taps) = &self.taps {
                        if let Some(ti) = taps.target_layers.iter().position(|&tl| tl == li) {
                            let a1 = (taps.target_layers.len() as u32) | ((ti as u32) << 16);
                            add_pf(taps.p_pack, elementwise::push(elementwise::PF_PACK_TAP_F16, n_tok * e as u32, 0.0, 0.0, e as u32, a1, 0), (n_tok * e as u32).div_ceil(256), 1, true);
                            tapped = true;
                        }
                    }
                    add_mm_pipe(&mut add_pf, spec_mm.mm_q_s, mm_q.rows, mm_q.k, !tapped);
                    add_mm_pipe(&mut add_pf, spec_mm.mm_k_s, mm_k.rows, mm_k.k, false);
                    add_mm_pipe(&mut add_pf, spec_mm.mm_v_s, mm_v.rows, mm_v.k, false);

                    let rd_tree = cfg.rope_dims | (tree_l_main << 16) | (tree_parent << 24);
                    // Bit 28 selects per-row positions rather than a contiguous token range.
                    let prep_pos = if independent { 0x1000_0000 } else { pos0 };
                    add_pf(*p_q_prep, elementwise::push(elementwise::PF_ATTN_PREP_KV, hd, eps, cfg.rope_base, nh, rd_tree, cfg.q_prep_pos(prep_pos)), n_tok * nh, 1, true);
                    add_pf(*p_k_prep, elementwise::push(elementwise::PF_ATTN_PREP_KV, hd, eps, cfg.rope_base, nkv, rd_tree, prep_pos | 0x8000_0000), n_tok * nkv, 1, false);

                    let ap = AttnPush {
                        op: if independent { 7 } else { cfg.prefill_op() },
                        pos: pos0,
                        ctx: if cfg.hunyuan { n_tok } else { dec.ctx },
                        n_heads: nh,
                        n_kv: nkv,
                        hd,
                        scale: dec.scale,
                        meta: n_tok | (tree_l_main << 16) | (tree_parent << 24),
                    };
                    let att_gx = if !independent && (hd == 256 || cfg.hunyuan) { n_tok.div_ceil(32) * nh } else { n_tok * nh };
                    add_pf(*p_attend, bytemuck::bytes_of(&ap).to_vec(), att_gx, 1, true);
                    add_mm_pipe(&mut add_pf, spec_mm.mm_out_s, mm_out.rows, mm_out.k, true);

                    add_pf(*p_post_norm, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), n_tok, 1, true);
                    add_mm_pipe(&mut add_pf, spec_mm.mm_fg_s, mm_ffn_gate.rows, mm_ffn_gate.k, true);
                    let swiglu_a1 = if mm_ffn_up.rows > 0 {
                        add_mm_pipe(&mut add_pf, spec_mm.mm_fu_s, mm_ffn_up.rows, mm_ffn_up.k, false);
                        0
                    } else {
                        ffn
                    };
                    add_pf(*p_swiglu, elementwise::push(elementwise::PF_SWIGLU_F16, n_tok * ffn, 0.0, 0.0, 1, swiglu_a1, 0), (n_tok * ffn).div_ceil(256), 1, true);
                    add_mm_pipe(&mut add_pf, spec_mm.mm_fd_s, mm_ffn_down.rows, mm_ffn_down.k, true);
                }
            }
        }

        // Batched `output_norm` -> `LM head` (`qwen4_mm`) -> optional 2-stage `PF_BATCH_ARGMAX` across all `n_tok` tokens!
        add_pf(self.p_out_norm_spec, elementwise::push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), n_tok, 1, true);
        add_mm_pipe(&mut add_pf, self.mm_lm_spec, self.mm_lm_rows, self.mm_lm_k, true);
        if want_argmax {
            let lm_f16 = u32::from(cfg!(target_os = "macos"));
            add_pf(self.p_am1_spec, elementwise::push(elementwise::PF_BATCH_ARGMAX, dec.vocab, 0.0, 0.0, 0, lm_f16, 0), n_tok * 32, 1, true);
            add_pf(self.p_am2_spec, elementwise::push(elementwise::PF_BATCH_ARGMAX, dec.vocab, 0.0, 0.0, 1, 0, 0), n_tok, 1, true);
        }

        let use_fast_delta = cfg!(target_os = "macos") && cfg.d_state == 128;
        let mut items: Vec<Item> = Vec::with_capacity(2 + cmds.len());
        if !use_fast_delta && !cfg.hunyuan {
            items.push(Item::Copy(&dec.keep[dec.i_ssm], 0, &self.keep[self.i_bak_ssm], 0, self.ssm_bytes));
        }
        if !cfg.hunyuan {
            items.push(Item::Copy(&dec.keep[dec.i_conv_state], 0, &self.keep[self.i_bak_conv], 0, self.conv_bytes));
        }
        for &(pi, push_i, gx, gy, bar) in &cmds {
            items.push(Item::Dispatch2(&self.pipes[pi], &pushes[push_i], gx, gy, bar));
        }
        let secs = gpu.run_items(&items, 1)?;

        let mut preds = vec![0u32; if want_argmax { n } else { 0 }];
        if want_argmax {
            gpu.read_buf(&self.keep[self.i_spec_out], bytemuck::cast_slice_mut(&mut preds))?;
        }
        Ok((preds, secs))
    }

    /// Restore pre-step GDN/conv state and replay `accepted` (`1..n`) tokens from cached `qkv_spec` & `gb_spec` in ~0.7 ms!
    pub fn restore_accepted(&self, dec: &GpuDecode, gpu: &Gpu, accepted: usize, total: usize) -> Result<()> {
        self.restore_accepted_tree(dec, gpu, accepted, total, 0, None)
    }

    /// Append `ReplaySSM` commit (macOS) or snapshot restore + replay dispatches into `(pushes, out_cmds)`
    /// so callers (e.g. `DFlashGpu`) can fuse `[append_restore_tree || dflash.inject] -> dflash.draft_block`
    /// into ONE single Metal 4 command buffer! Returns `true` iff a blit `Copy` was emitted with no following compute barrier (`accepted == 0`).
    pub fn append_restore_tree<'a>(
        &'a self,
        dec: &'a GpuDecode,
        pushes: &mut Vec<Vec<u8>>,
        out_cmds: &mut Vec<PfCmd<'a>>,
        accepted: usize,
        total: usize,
        pos0: u32,
        alt_hit: Option<(usize, usize, usize)>,
    ) -> bool {
        let cfg = &dec.cfg;
        let use_fast_delta = cfg!(target_os = "macos") && cfg.d_state == 128;
        if !use_fast_delta && accepted >= total && alt_hit.is_none() {
            return false;
        }
        let cd = cfg.conv_dim();
        let hv = cfg.dt_rank;
        let n_acc = accepted as u32;
        let need_conv_rewind = accepted < total || alt_hit.is_some();

        let mut emitted_blit = false;
        if let Some((l_main, parent_b, k_alt)) = alt_hit {
            let qkv_row = (cd as u64) * 2;
            let gb_row = (2 * hv as u64) * 4;
            let kv_row = (cfg.head_count_kv as u64) * (cfg.head_dim as u64) * 2;
            let tap_row = self.taps.as_ref().map(|t| (t.target_layers.len() * cfg.n_embd as usize * 2) as u64).unwrap_or(0);
            for j in 0..k_alt {
                let s = (l_main + j) as u64;
                let d = (parent_b + 1 + j) as u64;
                for ((&qi, &ci), &gi) in self.qkv_spec_bufs.iter().zip(&self.conv_spec_bufs).zip(&self.gb_spec_bufs) {
                    out_cmds.push(PfCmd::Copy(&self.keep[qi], s * qkv_row, &self.keep[qi], d * qkv_row, qkv_row));
                    out_cmds.push(PfCmd::Copy(&self.keep[ci], s * qkv_row, &self.keep[ci], d * qkv_row, qkv_row));
                    out_cmds.push(PfCmd::Copy(&self.keep[gi], s * gb_row, &self.keep[gi], d * gb_row, gb_row));
                }
                if let Some(taps) = &self.taps {
                    out_cmds.push(PfCmd::Copy(&self.keep[taps.i_taps], s * tap_row, &self.keep[taps.i_taps], d * tap_row, tap_row));
                }
                let ks = (pos0 as u64 + s) * kv_row;
                let kd_off = (pos0 as u64 + d) * kv_row;
                for &(ikv, ivv) in &dec.kv_idx {
                    out_cmds.push(PfCmd::Copy(&dec.keep[ikv], ks, &dec.keep[ikv], kd_off, kv_row));
                    out_cmds.push(PfCmd::Copy(&dec.keep[ivv], ks, &dec.keep[ivv], kd_off, kv_row));
                }
                emitted_blit = true;
            }
        }
        if !use_fast_delta {
            out_cmds.push(PfCmd::Copy(&self.keep[self.i_bak_ssm], 0, &dec.keep[dec.i_ssm], 0, self.ssm_bytes));
            emitted_blit = true;
        }
        if need_conv_rewind {
            out_cmds.push(PfCmd::Copy(&self.keep[self.i_bak_conv], 0, &dec.keep[dec.i_conv_state], 0, self.conv_bytes));
            emitted_blit = true;
        }

        if n_acc == 0 {
            return emitted_blit;
        }

        if use_fast_delta {
            // Single 1-barrier concurrent wave: `conv_spec_bufs[0..n_acc]` already holds post-conv QKV,
            // so `p_conv_spec` (`state_only = 3`) AND `p_gdn_replay` (`commit_only = 0x1000_0000`) AND `dflash.inject`
            // all run concurrently in parallel with ZERO intermediate barrier!
            let mut first = emitted_blit;
            if need_conv_rewind {
                for layer in &self.layers {
                    if let PfLayer::Gdn { blk, spec, .. } = layer {
                        let i0 = pushes.len();
                        pushes.push(elementwise::push(elementwise::PF_GDN_AB_CONV, cd, 0.0, 0.0, n_acc, 3, blk * 3 * cd));
                        out_cmds.push(PfCmd::Dispatch(&self.pipes[spec.p_conv_spec], i0, cd.div_ceil(256), 1, first));
                        first = false;
                    }
                }
            }
            let kd = cfg.key_dim();
            let eff_nk = cfg.n_group | 0x8000_0000 | 0x4000_0000 | (n_acc << 16);
            let st_f16_bit = if dec.gdn_f16 { 0x2000_0000 } else { 0 };
            for layer in &self.layers {
                if let PfLayer::Gdn { blk, spec, .. } = layer {
                    let i1 = pushes.len();
                    let dp = DeltaPush {
                        block: *blk,
                        s_v: cfg.d_state | 0x8000_0000 | 0x4000_0000 | st_f16_bit,
                        n_k_heads: eff_nk,
                        q_base: cfg.rms_eps.to_bits(),
                        k_base: kd,
                        v_base: (2 * kd) | 0x1000_0000,
                    };
                    pushes.push(bytemuck::bytes_of(&dp).to_vec());
                    out_cmds.push(PfCmd::Dispatch(&self.pipes[spec.p_gdn_replay], i1, hv * 4, 1, first));
                    first = false;
                }
            }
        } else {
            let mut first = true;
            for layer in &self.layers {
                if let PfLayer::Gdn { blk, spec, .. } = layer {
                    let i0 = pushes.len();
                    pushes.push(elementwise::push(elementwise::PF_GDN_AB_CONV, cd, 0.0, 0.0, n_acc, 2, blk * 3 * cd));
                    out_cmds.push(PfCmd::Dispatch(&self.pipes[spec.p_conv_spec], i0, cd.div_ceil(256), 1, first));
                    first = false;
                    let i1 = pushes.len();
                    let gdn_pc = PcQ4GdnChunk {
                        block: *blk,
                        n_v_heads: hv,
                        n_k_heads: cfg.n_group,
                        conv_dim: cd,
                        snap_stride: 0,
                        n_tokens: n_acc,
                    };
                    pushes.push(bytemuck::bytes_of(&gdn_pc).to_vec());
                    out_cmds.push(PfCmd::Dispatch(&self.pipes[spec.p_gdn_replay], i1, hv, kernels::Q4_GDN_CHUNK_GY, true));
                }
            }
        }
        false
    }

    pub fn restore_accepted_tree(
        &self,
        dec: &GpuDecode,
        gpu: &Gpu,
        accepted: usize,
        total: usize,
        pos0: u32,
        alt_hit: Option<(usize, usize, usize)>,
    ) -> Result<()> {
        let use_fast_delta = cfg!(target_os = "macos") && dec.cfg.d_state == 128;
        if !use_fast_delta && accepted >= total && alt_hit.is_none() {
            return Ok(());
        }
        let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(52);
        let mut pcmds: Vec<PfCmd> = Vec::with_capacity(112);
        self.append_restore_tree(dec, &mut pushes, &mut pcmds, accepted, total, pos0, alt_hit);
        let items: Vec<Item> = pcmds
            .iter()
            .map(|c| match *c {
                PfCmd::Copy(src, so, dst, doff, len) => Item::Copy(src, so, dst, doff, len),
                PfCmd::Dispatch(pipe, pi, gx, gy, bar) => Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar),
            })
            .collect();
        let _ = gpu.run_items(&items, 1)?;
        Ok(())
    }

    /// Wide (`17..=max_batch` tokens) hardware-matrix prefill burst verification trunk:
    /// snapshots GDN & conv state to GPU backup buffers, runs the 64x64 / NAX chunked prefill trunk
    /// across `tokens`, and writes post-RMSNorm FP16 activations `[tokens.len(), n_embd]` into `i_x_f16`.
    pub fn run_wide_burst_trunk(
        &mut self,
        dec: &GpuDecode,
        gpu: &Gpu,
        g: &Gguf,
        tokens: &[u32],
        pos0: u32,
    ) -> Result<f64> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.max_batch,
            "wide burst len {} out of 1..={}",
            tokens.len(),
            self.max_batch
        );
        if self.wb_bak_ssm.is_none() {
            self.wb_bak_ssm = Some(gpu.alloc(self.ssm_bytes.max(16))?);
        }
        let bak = self.wb_bak_ssm.as_ref().unwrap();
        Ok(self
            .run_inner(dec, gpu, g, tokens, pos0, false, 0, PfTail::AllNormF16 { bak_ssm: bak })?
            .1)
    }

    /// Score a `1..=64` token slice `[s_off .. s_off + slen)` of `i_x_f16` produced by `run_wide_burst_trunk`
    /// in a SINGLE `64x64` hardware-matrix LM-head pass (streaming `output.weight` once instead of 4x!).
    pub fn score_wide_burst_64(
        &mut self,
        dec: &GpuDecode,
        gpu: &Gpu,
        s_off: usize,
        slen: usize,
        want_argmax: bool,
    ) -> Result<(Vec<u32>, f64)> {
        ensure!(slen >= 1 && slen <= 64, "wide 64-slice len {slen} out of 1..=64");
        if self.wb_head64.is_none() {
            let elem_b = if cfg!(target_os = "macos") { 2u64 } else { 4u64 };
            let logits_64 = gpu.alloc(64 * (dec.vocab as u64) * elem_b)?;
            let am_val_64 = gpu.alloc(64 * 32 * 4)?;
            let am_idx_64 = gpu.alloc(64 * 32 * 4)?;
            let out_64 = gpu.alloc(64 * 4)?;
            let meta = &dec.matvecs[self.lm_meta_idx];
            let aux_in = if self.lm_is_nvfp4 { &self.keep[self.i_ones_ws] } else { &meta.keep[2] };
            let p_lm_64 = pipe_q4_mm_acc(
                gpu,
                self.lm_fmt,
                true,
                u32::from(cfg!(target_os = "macos")),
                64,
                64,
                false,
                &meta.keep[0],
                &meta.keep[1],
                &self.keep[self.i_x_f16],
                &logits_64,
                aux_in,
                &self.keep[self.i_dummy],
            )?;
            let p_am1_64 = Elem::new(gpu, &logits_64, &am_val_64, &self.keep[self.i_dummy], &self.keep[self.i_dummy], &am_idx_64)?.pipe;
            let p_am2_64 = Elem::new(gpu, &am_val_64, &am_idx_64, &self.keep[self.i_dummy], &self.keep[self.i_dummy], &out_64)?.pipe;
            self.wb_head64 = Some(WideBurstHead64 {
                p_lm_64,
                p_am1_64,
                p_am2_64,
                logits_64,
                _am_val_64: am_val_64,
                _am_idx_64: am_idx_64,
                out_64,
            });
        }
        let h64 = self.wb_head64.as_ref().unwrap();
        let row_bytes = (dec.cfg.n_embd as u64) * 2;
        let n_tok = slen as u32;
        let pc_lm = PcQ4Mm {
            m: self.mm_lm_rows,
            n: n_tok,
            k: self.mm_lm_k,
            split_k: 1,
            hc: 0,
        };
        let lm_f16 = u32::from(cfg!(target_os = "macos"));
        let p_am1 = elementwise::push(elementwise::PF_BATCH_ARGMAX, dec.vocab, 0.0, 0.0, 0, lm_f16, 0);
        let p_am2 = elementwise::push(elementwise::PF_BATCH_ARGMAX, dec.vocab, 0.0, 0.0, 1, 0, 0);

        let mut items: Vec<Item> = Vec::with_capacity(4);
        if s_off > 0 {
            ensure!(s_off >= slen, "overlapping wide 64-slice copy s_off={s_off} slen={slen}");
            items.push(Item::Copy(
                &self.keep[self.i_x_f16],
                (s_off as u64) * row_bytes,
                &self.keep[self.i_x_f16],
                0,
                (slen as u64) * row_bytes,
            ));
        }
        items.push(Item::Dispatch2(
            &h64.p_lm_64,
            bytemuck::bytes_of(&pc_lm),
            self.mm_lm_rows.div_ceil(64),
            1,
            s_off > 0,
        ));
        if want_argmax {
            items.push(Item::Dispatch2(&h64.p_am1_64, &p_am1, n_tok * 32, 1, true));
            items.push(Item::Dispatch2(&h64.p_am2_64, &p_am2, n_tok, 1, true));
        }
        let secs = gpu.run_items(&items, 1)?;
        let mut preds = vec![0u32; if want_argmax { slen } else { 0 }];
        if want_argmax {
            gpu.read_buf(&h64.out_64, bytemuck::cast_slice_mut(&mut preds))?;
        }
        Ok((preds, secs))
    }

    pub fn logits_wide64_f16_row(&self, row: usize, vocab: usize) -> &[u16] {
        assert!(row < 64);
        let h64 = self.wb_head64.as_ref().expect("wb_head64 initialized");
        let ptr = h64.logits_64.ptr as *const u16;
        assert!(!ptr.is_null(), "logits_64 must be host-visible on UMA");
        unsafe { std::slice::from_raw_parts(ptr.add(row * vocab), vocab) }
    }

    /// Commit or roll back a `run_wide_burst_trunk` round:
    /// - 100% accept (`produced >= tokens.len()`): `i_ssm`, `i_conv_state`, `KV`, and `taps` are ALREADY committed (`0` GPU work!).
    /// - Partial accept (`1 <= produced < tokens.len()`): restores `(wb_bak_ssm, i_bak_conv)` and prefills `tokens[..produced]`.
    pub fn finish_wide_burst(
        &self,
        dec: &GpuDecode,
        gpu: &Gpu,
        g: &Gguf,
        tokens: &[u32],
        produced: usize,
        pos0: u32,
    ) -> Result<f64> {
        if produced >= tokens.len() {
            return Ok(0.0);
        }
        let bak = self.wb_bak_ssm.as_ref().context("wb_bak_ssm missing")?;
        let mut secs = gpu.run_items(
            &[
                Item::Copy(bak, 0, &dec.keep[dec.i_ssm], 0, self.ssm_bytes),
                Item::Copy(&self.keep[self.i_bak_conv], 0, &dec.keep[dec.i_conv_state], 0, self.conv_bytes),
            ],
            1,
        )?;
        if produced > 0 {
            if produced <= self.max_spec {
                let _ = self.verify_batch_tree_opts(dec, gpu, g, &tokens[..produced], pos0, None, false)?;
                self.restore_accepted_tree(dec, gpu, produced, produced, pos0, None)?;
            } else {
                secs += self.run_no_head(dec, gpu, g, &tokens[..produced], pos0)?;
            }
        }
        Ok(secs)
    }
}
