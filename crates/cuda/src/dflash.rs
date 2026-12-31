//! Unified Native Zero-`cuBLAS` Dual-Arch (`sm_86` + `sm_120a`) CUDA `DFlash v1` & `DFlash 2` Drafter (`DFlashCuda`).
//!
//! Loads ANY `general.architecture = "dflash"` GGUF checkpoint (across all 23 GGUF quant formats via `.qsc` sidecar),
//! automatically detecting:
//! - **DFlash v1** (e.g. `Qwen3.5-27B-DFlash-Q4_K_M.gguf`): block-16, per-layer SWA causal + full non-causal attention,
//!   exact top-2 softmax output (`DraftBlockOut`) for chain or `Weaver` 2-branch speculative trees.
//! - **DFlash 2** (e.g. `dflash-Qwen4-35B-A3B-Q8_0.gguf`, `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2-BF16.gguf`):
//!   block-8 / block-16, 2-tap grouped dynamic causal convolutions, causal or non-causal SWA/full GQA attention,
//!   parallel top-16 extraction + single-CTA 256-rank low-rank bilinear Markov path walk over zero-VRAM pinned
//!   host-mapped BF16 codebooks (`pred_book` / `succ_book`).
//!
//! Borrows the target model's `token_embd.weight` and `output.weight` (or builds a dynamic GPU
//! shortlist LM head for 248K-vocab targets for ~4.3× faster draft LM head).

use crate::glimmer_q4k::{build_tiled_q4k, launch_q4k_m16_into, launch_q4k_m16_tiled_into, GlTiledW};
use crate::params::{AsrOpArgs, FlintElemArgs};
use crate::qsc_cuda::QscLinear;
use crate::runtime::{
    copy_dtod_async, Context, DeviceBuffer, HostMappedBuffer, Kernels, LaunchConfig, Stream,
};
use anyhow::{ensure, Context as _, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const TOPK_CHUNKS: usize = 32;
const COMMIT_CHUNK: usize = 64;

#[derive(Debug, Clone)]
pub struct DFlashGgufConfig {
    pub is_dflash2: bool,
    pub has_conv: bool,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
    pub layer_causal: Vec<bool>,
    pub layer_swa: Vec<usize>,
    pub conv_kernel: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub logit_scale: f32,
    pub vocab_size: usize,
}

impl DFlashGgufConfig {
    pub fn is_dflash_gguf(g: &Gguf) -> bool {
        g.meta.get_str("general.architecture") == Some("dflash")
    }

    pub fn from_gguf(g: &Gguf, target_vocab: usize) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").unwrap_or("");
        ensure!(arch == "dflash", "expected general.architecture=dflash, got {arch:?}");

        let is_dflash2 = g.tensors.iter().any(|t| t.name == "selector_hidden.weight");
        let has_conv = g.tensors.iter().any(|t| t.name == "blk.0.attn_conv_base");

        let req = |k: &str| -> Result<u32> {
            m.get_u32(&format!("dflash.{k}"))
                .with_context(|| format!("missing dflash.{k}"))
        };
        let n_layer = req("block_count")? as usize;
        let n_embd = req("embedding_length")? as usize;
        let n_ff = req("feed_forward_length")? as usize;
        let n_head = req("attention.head_count")? as usize;
        let n_head_kv = req("attention.head_count_kv")? as usize;
        let head_dim = m.get_u32("dflash.attention.key_length").unwrap_or(128) as usize;
        let rope_dim = m
            .get_u32("dflash.rope.dimension_count")
            .unwrap_or(head_dim as u32) as usize;
        let rope_base = m.get_f32("dflash.rope.freq_base").unwrap_or(10_000_000.0);
        let rms_eps = m
            .get_f32("dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let block_size = m
            .get_u32("dflash.block_size")
            .unwrap_or(if is_dflash2 { 8 } else { 16 }) as usize;
        let target_layers: Vec<usize> = m
            .get_u32_array("dflash.target_layers")
            .context("missing dflash.target_layers")?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        ensure!(
            !target_layers.is_empty() && block_size >= 2 && block_size <= 32,
            "invalid DFlash block_size={block_size} or empty target_layers"
        );
        ensure!(
            head_dim == 128,
            "DFlashCuda currently requires head_dim == 128 (got {head_dim})"
        );
        ensure!(
            n_embd % 32 == 0 && n_ff % 32 == 0 && n_head % n_head_kv == 0,
            "DFlashCuda invalid geometry H={n_embd} F={n_ff} nh={n_head} nkv={n_head_kv}"
        );

        let n_swa = m.get_u32("dflash.attention.sliding_window").unwrap_or(0) as usize;
        let is_swa = m
            .get_bool_array("dflash.attention.sliding_window_pattern")
            .or_else(|| m.get_bool_array("dflash.sliding_window_pattern"))
            .unwrap_or_else(|| vec![n_swa > 0; n_layer]);
        let explicit_causal = m.get_bool("dflash.attention.causal");

        let mut layer_causal = Vec::with_capacity(n_layer);
        let mut layer_swa = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let swa_l = is_swa.get(l).copied().unwrap_or(n_swa > 0);
            let win = if swa_l && n_swa > 0 { n_swa } else { 0 };
            let causal = match explicit_causal {
                Some(c) => c,
                // DFlash v1 convention (dflash35.comp / attn.metal): SWA layers are causal, full layers are non-causal.
                None => win > 0,
            };
            layer_causal.push(causal);
            layer_swa.push(win);
        }

        let conv_kernel = m.get_u32("dflash.conv_kernel_size").unwrap_or(2) as usize;
        let conv_group_size = m.get_u32("dflash.conv_group_size").unwrap_or(16) as usize;
        if has_conv {
            ensure!(
                conv_kernel > 0 && conv_kernel <= 4 && conv_group_size > 0 && n_embd % conv_group_size == 0,
                "invalid DFlash2 conv_kernel={conv_kernel} conv_group_size={conv_group_size} for H={n_embd}"
            );
        }
        let selector_rank = m.get_u32("dflash.selector_rank").unwrap_or(256) as usize;
        let selector_top_k = m.get_u32("dflash.selector_top_k").unwrap_or(16) as usize;
        let logit_scale = m.get_f32("dflash.logit_scale").unwrap_or(1.0);
        if is_dflash2 {
            ensure!(
                selector_rank == 256 && (1..=16).contains(&selector_top_k),
                "DFlash2 CUDA selector expects rank=256 and top_k in 1..=16 (got rank={selector_rank}, k={selector_top_k})"
            );
        }
        let mask_token_id = m
            .get_u32("tokenizer.ggml.mask_token_id")
            .or_else(|| m.get_u32("dflash.mask_token_id"))
            .unwrap_or(248_077)
            .min(target_vocab.saturating_sub(1) as u32);

        Ok(Self {
            is_dflash2,
            has_conv,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_base,
            rms_eps,
            block_size,
            target_layers,
            mask_token_id,
            layer_causal,
            layer_swa,
            conv_kernel,
            conv_group_size,
            selector_rank,
            selector_top_k,
            logit_scale,
            vocab_size: target_vocab,
        })
    }

    #[inline]
    pub fn dyn_dim(&self) -> usize {
        if !self.has_conv {
            0
        } else {
            2 * self.conv_kernel * (self.n_embd / self.conv_group_size)
        }
    }
}

/// Auto-discover a sibling or `MTP/` `dflash` GGUF next to `model_path` (when `explicit` is `None`).
pub fn discover_dflash_gguf(model_path: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            if let Ok(dg) = Gguf::open(p) {
                if DFlashGgufConfig::is_dflash_gguf(&dg) {
                    return Some(p.to_path_buf());
                }
            }
        }
        return None;
    }
    if std::env::var("LUNATIC_NO_DFLASH").ok().as_deref() == Some("1") {
        return None;
    }
    if let Ok(ov) = std::env::var("LUNATIC_DFLASH_PATH") {
        if !ov.is_empty() {
            let p = PathBuf::from(ov);
            if p.is_file() {
                if let Ok(dg) = Gguf::open(&p) {
                    if DFlashGgufConfig::is_dflash_gguf(&dg) {
                        return Some(p);
                    }
                }
            }
        }
    }
    let dir = model_path.parent()?;
    let mut dirs = vec![dir.to_path_buf(), dir.join("MTP")];
    if let Some(parent) = dir.parent() {
        dirs.push(parent.join("MTP"));
    }
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let mut cands: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p != model_path
                    && p.extension().and_then(|s| s.to_str()) == Some("gguf")
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| n.to_ascii_lowercase().contains("dflash"))
                        .unwrap_or(false)
            })
            .collect();
        cands.sort_by(|a, b| {
            let rank = |p: &Path| -> u8 {
                let s = p.to_string_lossy().to_ascii_lowercase();
                if s.contains("q8_0") { 0 }
                else if s.contains("q4_k") { 1 }
                else if s.contains("bf16") { 2 }
                else { 3 }
            };
            rank(a).cmp(&rank(b)).then_with(|| a.cmp(b))
        });
        for p in cands {
            if let Ok(dg) = Gguf::open(&p) {
                if DFlashGgufConfig::is_dflash_gguf(&dg) {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Output of one parallel DFlash / DFlash 2 block proposal (`B - 1` draft tokens).
#[derive(Debug, Clone)]
pub struct DFlashProposal {
    pub tokens: Vec<u32>,
    pub p1: Vec<f32>,
    pub top2: Vec<u32>,
    pub p2: Vec<f32>,
}

struct DfConvWeights {
    attn_conv_base: DeviceBuffer, // F32 [2, kern, H]
    attn_conv_proj: QscLinear,    // [dyn_dim, H]
    ffn_conv_base: DeviceBuffer,  // F32 [2, kern, H]
    ffn_conv_proj: QscLinear,     // [dyn_dim, H]
    tiled_attn_proj: Option<GlTiledW>,
    tiled_ffn_proj: Option<GlTiledW>,
}

struct DfLayer {
    attn_norm: DeviceBuffer, // F32 [H]
    ffn_norm: DeviceBuffer,  // F32 [H]
    q_norm: DeviceBuffer,    // F32 [hd]
    k_norm: DeviceBuffer,    // F32 [hd]
    w_q: QscLinear,
    w_k: QscLinear,
    w_v: QscLinear,
    w_o: QscLinear,
    w_gate: QscLinear,
    w_up: QscLinear,
    w_down: QscLinear,
    tiled_q: Option<GlTiledW>,
    tiled_k: Option<GlTiledW>,
    tiled_v: Option<GlTiledW>,
    tiled_o: Option<GlTiledW>,
    tiled_gate: Option<GlTiledW>,
    tiled_up: Option<GlTiledW>,
    tiled_down: Option<GlTiledW>,
    conv: Option<DfConvWeights>,
    k_ring: DeviceBuffer, // F16 [ring_cap, nkv, hd]
    v_ring: DeviceBuffer, // F16 [ring_cap, nkv, hd]
    ring_cap: usize,
    causal: bool,
    swa_win: usize,
}

struct DfSelector {
    w_hidden: QscLinear,         // [rank, H]
    tiled_hidden: Option<GlTiledW>,
    pred_book: HostMappedBuffer, // BF16 [vocab, rank] (0 MiB VRAM!)
    succ_book: HostMappedBuffer, // BF16 [vocab, rank] (0 MiB VRAM!)
    d_h_proj: DeviceBuffer,      // F32 [B, rank]
    d_part_vals: DeviceBuffer,   // F32 [B, 32, K]
    d_part_ids: DeviceBuffer,    // i32 [B, 32, K]
    d_top_vals: DeviceBuffer,    // F32 [B, K]
    d_top_ids: DeviceBuffer,     // i32 [B, K]
    d_out_toks: DeviceBuffer,    // i32 [B]
    d_out_p1: DeviceBuffer,      // F32 [B]
}

struct DfShortlist {
    lm: QscLinear,              // [short_cap, H] packed target LM head rows!
    tiled_lm: Option<GlTiledW>,
    d_sl_ids: DeviceBuffer,     // i32 [short_cap] -> target vocab IDs
    d_pairs: DeviceBuffer,      // u32 [2 * 512] staging for dynamic GPU gathers
    codes_row_bytes: usize,
    params_row_bytes: usize,
    static_len: usize,
    dyn_cap: usize,
    dyn_cursor: usize,
    initial_dynamic: Vec<u32>,
    d2t: Vec<u32>,
    t2d: Vec<u32>,
}

pub enum DFlashKvBuf {
    Device(DeviceBuffer),
    Host(Vec<u8>),
}

pub struct DFlashKvSnapshot {
    pub pos: usize,
    pub layers: Vec<(DFlashKvBuf, DFlashKvBuf)>,
}

/// Unified CUDA `DFlash v1` & `DFlash 2` speculative drafter.
pub struct DFlashCuda {
    pub cfg: DFlashGgufConfig,
    pub max_tap_rows: usize,
    pub draft_vocab: usize,
    /// Inverse temperature for ranking tree edges, never for target sampling.
    pub(crate) tree_inv_temp: Option<f32>,

    fc: QscLinear,
    tiled_fc: Option<GlTiledW>,
    enc_out_norm: DeviceBuffer, // F32 [H]
    out_norm: DeviceBuffer,     // F32 [H]
    d_mask_emb: DeviceBuffer,   // F32 [H]
    d_anchor_emb: DeviceBuffer, // F32 [H]
    layers: Vec<DfLayer>,
    selector: Option<DfSelector>,
    shortlist: Option<DfShortlist>,

    // Tap & commit scratch (`d_taps` is BF16 `[max_tap_rows, n_taps * H]`!)
    pub d_taps: DeviceBuffer,
    d_taps_q8: DeviceBuffer,     // [COMMIT_CHUNK, n_taps * H] i8
    d_taps_ds: DeviceBuffer,     // [COMMIT_CHUNK, n_taps * H / 16] float2
    d_ctx_f32: DeviceBuffer,     // [COMMIT_CHUNK, H] F32
    d_ctx_bf16: DeviceBuffer,    // [COMMIT_CHUNK, H] BF16
    d_ctx_q8: DeviceBuffer,      // [COMMIT_CHUNK, H] i8
    d_ctx_ds: DeviceBuffer,      // [COMMIT_CHUNK, H / 16] float2
    d_ctx_k: DeviceBuffer,       // [COMMIT_CHUNK, kv_dim] F32
    d_ctx_v: DeviceBuffer,       // [COMMIT_CHUNK, kv_dim] F32

    // Block proposal scratch (`B = cfg.block_size`, up to 16)
    d_h: DeviceBuffer,           // [B, H] F32
    d_sub: DeviceBuffer,         // [B, H] F32
    d_xn_bf16: DeviceBuffer,     // [B, max(H, q_dim)] BF16
    d_xn_q8: DeviceBuffer,       // [B, max(H, q_dim)] i8
    d_xn_ds: DeviceBuffer,       // [B, max(H, q_dim) / 16] float2
    d_conv_bf16: DeviceBuffer,   // [B, H] BF16
    d_conv_q8: DeviceBuffer,     // [B, H] i8
    d_conv_ds: DeviceBuffer,     // [B, H / 16] float2
    d_dyn: DeviceBuffer,         // [B, dyn_dim.max(16)] F32
    d_q: DeviceBuffer,           // [B, q_dim] F32
    d_k: DeviceBuffer,           // [B, kv_dim] F32
    d_v: DeviceBuffer,           // [B, kv_dim] F32
    d_kv_noise: DeviceBuffer,    // [2, B, kv_dim] F16 (k_noise | v_noise adjacent!)
    d_gate: DeviceBuffer,        // [B, n_ff] F32
    d_up: DeviceBuffer,          // [B, n_ff] F32
    d_ff_bf16: DeviceBuffer,     // [B, n_ff] BF16
    d_ff_q8: DeviceBuffer,       // [B, n_ff] i8
    d_ff_ds: DeviceBuffer,       // [B, n_ff / 16] float2
    d_logits: DeviceBuffer,      // [B, draft_vocab] F32
    // DFlash v1 top-2 softmax buffers
    d_t2_pf: DeviceBuffer,       // [B, 32, 3] F32
    d_t2_pi: DeviceBuffer,       // [B, 32, 2] i32
    d_t2_out: DeviceBuffer,      // [4 * B] u32

    // Split-K partial scratch for M<=16 Q4_K draft GEMMs
    d_gemm_partials: DeviceBuffer,
    // Device `[anchor_tok, pos0]` (`2 x u32`) + captured CUDA Graphs per `(bs, embed_ptr, is_bf16, lm_ptr)`
    d_round_args: DeviceBuffer,
    propose_warmed_mask: u32,
    propose_graphs: std::collections::HashMap<(usize, u64, bool, u64), crate::runtime::GraphExec>,
    // Track committed KV length
    pub committed_len: usize,
    // Keep sidecar alive if we built/opened it internally (optional)
    _draft_sc: Option<Sidecar>,
}

fn align256(n: usize) -> usize {
    (n.max(1) + 255) & !255
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("DFlash GGUF missing tensor {name}"))?;
    let ty = t
        .ty
        .with_context(|| format!("unsupported ggml dtype for {name}"))?;
    let can = Canonical::from_ggml(ty)
        .with_context(|| format!("unsupported canonical dtype {ty:?} for {name}"))?;
    let n_elem = t.dims.iter().product::<u64>() as usize;
    let raw = g.tensor_bytes(name)?;
    let mut out = vec![0.0f32; n_elem];
    dequant_row(can, raw, &mut out);
    Ok(out)
}

fn dequant_gguf_row_f32(g: &Gguf, name: &str, row: usize, cols: usize) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("target GGUF missing tensor {name}"))?;
    let ty = t
        .ty
        .with_context(|| format!("unsupported ggml dtype for {name}"))?;
    let can = Canonical::from_ggml(ty)
        .with_context(|| format!("unsupported canonical dtype {ty:?} for {name}"))?;
    let be = can.block_elems() as usize;
    let bb = can.block_bytes() as usize;
    let row_bytes = (cols / be) * bb;
    let raw = g.tensor_bytes(name)?;
    let start = row * row_bytes;
    ensure!(
        start + row_bytes <= raw.len(),
        "{name} row {row} out of range (len={})",
        raw.len()
    );
    let mut out = vec![0.0f32; cols];
    dequant_row(can, &raw[start..start + row_bytes], &mut out);
    Ok(out)
}

fn dequant_gguf_to_bf16_bytes(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("DFlash GGUF missing codebook {name}"))?;
    let ty = t
        .ty
        .with_context(|| format!("unsupported dtype for {name}"))?;
    let can = Canonical::from_ggml(ty)
        .with_context(|| format!("unsupported canonical dtype {ty:?} for {name}"))?;
    let raw = g.tensor_bytes(name)?;
    if can == Canonical::Bf16 {
        return Ok(raw.to_vec());
    }
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let be = can.block_elems() as usize;
    let bb = can.block_bytes() as usize;
    let row_bytes = (cols / be) * bb;
    let mut frow = vec![0.0f32; cols];
    let mut out = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        dequant_row(can, &raw[r * row_bytes..(r + 1) * row_bytes], &mut frow);
        let dst = &mut out[r * cols * 2..(r + 1) * cols * 2];
        for (i, &v) in frow.iter().enumerate() {
            let bits = half::bf16::from_f32(v).to_bits().to_le_bytes();
            dst[i * 2] = bits[0];
            dst[i * 2 + 1] = bits[1];
        }
    }
    Ok(out)
}

fn upload_f32(ctx: &Context, data: &[f32]) -> Result<DeviceBuffer> {
    let buf = DeviceBuffer::alloc(ctx, align256(data.len() * 4))?;
    buf.write(0, bytemuck::cast_slice(data))?;
    Ok(buf)
}

/// Per-tensor global scale (`weight_scale_2`) of an NVFP4 GGUF weight. The quantized tensors carry
/// it as a sibling F32 tensor named after the *stem*: `blk.0.attn_q.weight` -> `blk.0.attn_q.scale`
/// and `fc.weight` -> `fc.scale` (the convention `glimmer_dflash2::read_opt_scale` reads). Looking
/// up `{name}.scale` literally never matched, so every NVFP4 drafter weight loaded through this
/// engine was unscaled (~1e4 too large, overflowing to NaN proposals on the RTX 3090).
fn read_scalar_scale(g: &Gguf, name: &str) -> Option<f32> {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    for sn in [format!("{stem}.scale"), format!("{name}.scale")] {
        if !g.tensors.iter().any(|t| t.name == sn) {
            continue;
        }
        let b = g.tensor_bytes(&sn).ok()?;
        if b.len() >= 4 {
            return Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
    }
    None
}

/// Upload the standard row-major matrix and, when requested and memory allows, a tiled Q4_K copy
/// used for the `2 <= m <= 16` block-proposal GEMMs (verified standard fallback remains resident).
fn upload_qsc_opt(
    ctx: &Context,
    g: &Gguf,
    sc: &Sidecar,
    name: &str,
    want_tiled: bool,
) -> Result<(QscLinear, Option<GlTiledW>)> {
    let scalar_scale = read_scalar_scale(g, name);
    let w = QscLinear::upload_full(ctx, sc, name, scalar_scale, false)?;
    let tw = if want_tiled && scalar_scale.map(|s| (s - 1.0).abs() <= 1e-7).unwrap_or(true) {
        if let Some(e) = sc.tensor(name) {
            let rows = e.rows as usize;
            let cols = e.dims[0] as usize;
            if e.canonical == Canonical::Q4K && cols % 256 == 0 && cols > 0 {
                build_tiled_q4k(ctx, sc.codes(e), sc.params(e), rows, cols, true).ok()
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    Ok((w, tw))
}

fn build_shortlist(
    ctx: &Context,
    g_tgt: &Gguf,
    sc_tgt: &Sidecar,
    h: usize,
    full_vocab: usize,
    want_tiled: bool,
    tree: bool,
) -> Result<Option<DfShortlist>> {
    let glimmer = g_tgt.meta.get_str("general.architecture") == Some("muse-glimmer");
    let default_vocab = if full_vocab <= 160_000 {
        0
    } else if glimmer && tree {
        // Alternate edges need broader candidate coverage than a single chain.
        102_400
    } else if glimmer {
        65_536
    } else {
        57_344
    };
    let req_short: usize = std::env::var("LUNATIC_DFLASH_VOCAB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_vocab);
    if req_short < 4096 || req_short.saturating_add(1024) >= full_vocab {
        return Ok(None);
    }
    let lm_name = if sc_tgt.tensor("output.weight").is_some() {
        "output.weight"
    } else if sc_tgt.tensor("token_embd.weight").is_some() {
        "token_embd.weight"
    } else {
        return Ok(None);
    };
    let Some(ent) = sc_tgt.tensor(lm_name) else {
        return Ok(None);
    };
    let can = ent.canonical;
    if ent.rows as usize != full_vocab || ent.dims[0] as usize != h {
        return Ok(None);
    }
    let codes_row = (ent.codes_len / ent.rows) as usize;
    let params_row = (ent.params_len / ent.rows) as usize;
    if (codes_row & 3) != 0 || (params_row & 3) != 0 {
        return Ok(None);
    }

    let short_cap = (req_short & !127usize).min(full_vocab);
    let dyn_cap = 512usize.min(short_cap / 8);
    let static_len = short_cap - dyn_cap;
    let mut t2d = vec![u32::MAX; full_vocab];
    let mut d2t = Vec::with_capacity(short_cap);
    let mut push_tok = |tid: usize, cap: usize| -> bool {
        if tid < full_vocab && t2d[tid] == u32::MAX && d2t.len() < cap {
            t2d[tid] = d2t.len() as u32;
            d2t.push(tid as u32);
        }
        d2t.len() >= cap
    };

    // (a) Special / control tokens at vocab tail
    for tid in full_vocab.saturating_sub(512)..full_vocab {
        if push_tok(tid, static_len) { break; }
    }
    // Glimmer's chat delimiters start at BOS, well before the final 512
    // reserved rows. Keep them available from the first proposal. Bound the
    // range for custom tokenizers with a low BOS or very small shortlists.
    if glimmer {
        if let Some(bos) = g_tgt.meta.get_u32("tokenizer.ggml.bos_token_id") {
            let start = (bos as usize).max(full_vocab.saturating_sub((short_cap / 2).min(4096)));
            for tid in start..full_vocab.saturating_sub(512) {
                if push_tok(tid, static_len) { break; }
            }
        }
    }
    // (b) Lowest-rank 8,192 BPE tokens
    for tid in 0..8192.min(full_vocab) {
        if push_tok(tid, static_len) { break; }
    }
    // (c) LaTeX/code/markdown + ASCII/UTF-8 typography in BPE rank order
    if let Some(tok_strs) = g_tgt.meta.get_str_array("tokenizer.ggml.tokens") {
        let is_ascii_or_math = |s: &str| -> bool {
            s.chars().all(|ch| {
                let u = ch as u32;
                u < 128
                    || u == 0x0120
                    || u == 0x010A
                    || u == 0x0109
                    || (0x0391..=0x03C9).contains(&u)
                    || (0x2010..=0x2027).contains(&u)
                    || (0x2190..=0x22FF).contains(&u)
                    || matches!(u, 0x00D7 | 0x00F7 | 0x00B1 | 0x00B2 | 0x00B3)
            })
        };
        for (tid, s) in tok_strs.iter().enumerate() {
            if is_ascii_or_math(s)
                && (s.contains('\\')
                    || s.contains('^')
                    || s.contains("__")
                    || s.contains("**")
                    || s.contains("```"))
                && push_tok(tid, static_len)
            {
                break;
            }
        }
        for (tid, s) in tok_strs.iter().enumerate() {
            if is_ascii_or_math(s) && push_tok(tid, static_len) {
                break;
            }
        }
    }
    for tid in 0..full_vocab {
        if push_tok(tid, short_cap) {
            break;
        }
    }

    let src_codes = sc_tgt.codes(ent);
    let src_params = sc_tgt.params(ent);
    let mut short_codes = vec![0u8; short_cap * codes_row];
    let mut short_params = vec![0u8; short_cap * params_row];
    for (slot, &tid) in d2t.iter().enumerate() {
        let r = tid as usize;
        short_codes[slot * codes_row..(slot + 1) * codes_row]
            .copy_from_slice(&src_codes[r * codes_row..(r + 1) * codes_row]);
        if params_row > 0 {
            short_params[slot * params_row..(slot + 1) * params_row]
                .copy_from_slice(&src_params[r * params_row..(r + 1) * params_row]);
        }
    }
    let scalar_scale = read_scalar_scale(g_tgt, lm_name);
    let lm = QscLinear::from_host_streams(ctx, can, &short_codes, &short_params, short_cap, h, scalar_scale)?;
    let tiled_lm = if want_tiled
        && can == Canonical::Q4K
        && h % 256 == 0
        && scalar_scale.map(|s| (s - 1.0).abs() <= 1e-7).unwrap_or(true)
    {
        build_tiled_q4k(ctx, &short_codes, &short_params, short_cap, h, false).ok()
    } else {
        None
    };
    let d_sl_ids = DeviceBuffer::alloc(ctx, align256(short_cap * 4))?;
    let sl_i32: Vec<i32> = d2t.iter().map(|&x| x as i32).collect();
    d_sl_ids.write(0, bytemuck::cast_slice(&sl_i32))?;
    let d_pairs = DeviceBuffer::alloc(ctx, align256(dyn_cap.max(1) * 8))?;

    Ok(Some(DfShortlist {
        lm,
        tiled_lm,
        d_sl_ids,
        d_pairs,
        codes_row_bytes: codes_row,
        params_row_bytes: params_row,
        static_len,
        dyn_cap,
        dyn_cursor: 0,
        initial_dynamic: d2t[static_len..].to_vec(),
        d2t,
        t2d,
    }))
}

impl DFlashCuda {
    /// Open a DFlash / DFlash 2 GGUF file (auto-building/opening its `.qsc` sidecar) on the target's CUDA `ctx`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_from_path(
        ctx: &Context,
        draft_path: &Path,
        g_tgt: &Gguf,
        sc_tgt: &Sidecar,
        target_vocab: usize,
        ctx_cap: usize,
        max_tap_rows: usize,
    ) -> Result<Self> {
        Self::open_from_path_opts(ctx, draft_path, g_tgt, sc_tgt, target_vocab, ctx_cap, max_tap_rows, false, None)
    }

    /// [`Self::open_from_path`] with calibrated-tree proposal enabled (`tree_inv_temp = None` keeps the
    /// default inverse temperature; the `LUNATIC_DFLASH_TREE_*` / `LUNATIC_GLIMMER_TREE_*` knobs apply).
    pub fn open_from_path_with_tree(
        ctx: &Context,
        draft_path: &Path,
        g_tgt: &Gguf,
        sc_tgt: &Sidecar,
        target_vocab: usize,
        ctx_cap: usize,
        max_tap_rows: usize,
        tree_inv_temp: Option<f32>,
    ) -> Result<Self> {
        Self::open_from_path_opts(ctx, draft_path, g_tgt, sc_tgt, target_vocab, ctx_cap, max_tap_rows, false, tree_inv_temp)
    }

    /// Like [`Self::open_from_path`], optionally building tiled Q4_K copies of draft weights for faster
    /// `2 <= m <= 16` block-proposal GEMMs (standard copies remain for `m > 16` fallback).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_from_path_opts(
        ctx: &Context,
        draft_path: &Path,
        g_tgt: &Gguf,
        sc_tgt: &Sidecar,
        target_vocab: usize,
        ctx_cap: usize,
        max_tap_rows: usize,
        want_tiled: bool,
        tree_inv_temp: Option<f32>,
    ) -> Result<Self> {
        let g_dft = Gguf::open(draft_path)
            .with_context(|| format!("open DFlash GGUF {}", draft_path.display()))?;
        let sc_path = draft_path.with_extension("qsc");
        let sc_dft = match Sidecar::open(&sc_path) {
            Ok(s) if !s.needs_rebuild(&g_dft) && s.header().align >= 4096 => s,
            _ => {
                eprintln!("building DFlash sidecar {} (align 4096)...", sc_path.display());
                sidecar::build(&g_dft, &sc_path, 4096)?;
                Sidecar::open(&sc_path)?
            }
        };
        let mut me = Self::open_opts(
            ctx, &g_dft, &sc_dft, g_tgt, sc_tgt, target_vocab, ctx_cap, max_tap_rows, want_tiled, tree_inv_temp,
        )?;
        me._draft_sc = Some(sc_dft);
        Ok(me)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open(
        ctx: &Context,
        g_dft: &Gguf,
        sc_dft: &Sidecar,
        g_tgt: &Gguf,
        sc_tgt: &Sidecar,
        target_vocab: usize,
        ctx_cap: usize,
        max_tap_rows: usize,
    ) -> Result<Self> {
        Self::open_opts(ctx, g_dft, sc_dft, g_tgt, sc_tgt, target_vocab, ctx_cap, max_tap_rows, false, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_opts(
        ctx: &Context,
        g_dft: &Gguf,
        sc_dft: &Sidecar,
        g_tgt: &Gguf,
        sc_tgt: &Sidecar,
        target_vocab: usize,
        ctx_cap: usize,
        max_tap_rows: usize,
        want_tiled: bool,
        tree_inv_temp: Option<f32>,
    ) -> Result<Self> {
        ctx.bind()?;
        let cfg = DFlashGgufConfig::from_gguf(g_dft, target_vocab)?;
        let h = cfg.n_embd;
        let ff = cfg.n_ff;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let bs = cfg.block_size;
        let n_taps = cfg.target_layers.len();
        let taps_dim = n_taps * h;
        let max_tap_rows = max_tap_rows.max(bs).max(COMMIT_CHUNK);

        let (fc, tiled_fc) = upload_qsc_opt(ctx, g_dft, sc_dft, "fc.weight", want_tiled)?;
        ensure!(
            fc.rows == h && fc.cols == taps_dim,
            "DFlash fc.weight shape ({}, {}) != expected ({h}, {taps_dim})",
            fc.rows,
            fc.cols
        );
        let enc_out_norm = upload_f32(ctx, &dequant_gguf_f32(g_dft, "enc.output_norm.weight")?)?;
        let out_norm = upload_f32(ctx, &dequant_gguf_f32(g_dft, "output_norm.weight")?)?;

        let mask_row = dequant_gguf_row_f32(g_tgt, "token_embd.weight", cfg.mask_token_id as usize, h)?;
        let d_mask_emb = upload_f32(ctx, &mask_row)?;
        let d_anchor_emb = DeviceBuffer::alloc(ctx, align256(h * 4))?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let pfx = |s: &str| format!("blk.{l}.{s}");
            let attn_norm = upload_f32(ctx, &dequant_gguf_f32(g_dft, &pfx("attn_norm.weight"))?)?;
            let ffn_norm = upload_f32(ctx, &dequant_gguf_f32(g_dft, &pfx("ffn_norm.weight"))?)?;
            let q_norm = upload_f32(ctx, &dequant_gguf_f32(g_dft, &pfx("attn_q_norm.weight"))?)?;
            let k_norm = upload_f32(ctx, &dequant_gguf_f32(g_dft, &pfx("attn_k_norm.weight"))?)?;
            let (w_q, tiled_q) = upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("attn_q.weight"), want_tiled)?;
            let (w_k, tiled_k) = upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("attn_k.weight"), want_tiled)?;
            let (w_v, tiled_v) = upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("attn_v.weight"), want_tiled)?;
            let (w_o, tiled_o) = upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("attn_output.weight"), want_tiled)?;
            let (w_gate, tiled_gate) = upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("ffn_gate.weight"), want_tiled)?;
            let (w_up, tiled_up) = upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("ffn_up.weight"), want_tiled)?;
            let (w_down, tiled_down) = upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("ffn_down.weight"), want_tiled)?;

            let conv = if cfg.has_conv {
                let attn_conv_base = upload_f32(ctx, &dequant_gguf_f32(g_dft, &pfx("attn_conv_base"))?)?;
                let (attn_conv_proj, tiled_attn_proj) =
                    upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("attn_conv_proj.weight"), want_tiled)?;
                let ffn_conv_base = upload_f32(ctx, &dequant_gguf_f32(g_dft, &pfx("ffn_conv_base"))?)?;
                let (ffn_conv_proj, tiled_ffn_proj) =
                    upload_qsc_opt(ctx, g_dft, sc_dft, &pfx("ffn_conv_proj.weight"), want_tiled)?;
                Some(DfConvWeights {
                    attn_conv_base,
                    attn_conv_proj,
                    ffn_conv_base,
                    ffn_conv_proj,
                    tiled_attn_proj,
                    tiled_ffn_proj,
                })
            } else {
                None
            };

            let swa_win = cfg.layer_swa[l];
            let ring_cap = if swa_win > 0 { swa_win.min(ctx_cap.max(bs)) } else { ctx_cap.max(bs) };
            let kv_bytes = align256(ring_cap * kv_dim * 2);
            let k_ring = DeviceBuffer::alloc(ctx, kv_bytes)?;
            let v_ring = DeviceBuffer::alloc(ctx, kv_bytes)?;
            k_ring.zero()?;
            v_ring.zero()?;

            layers.push(DfLayer {
                attn_norm,
                ffn_norm,
                q_norm,
                k_norm,
                w_q,
                w_k,
                w_v,
                w_o,
                w_gate,
                w_up,
                w_down,
                tiled_q,
                tiled_k,
                tiled_v,
                tiled_o,
                tiled_gate,
                tiled_up,
                tiled_down,
                conv,
                k_ring,
                v_ring,
                ring_cap,
                causal: cfg.layer_causal[l],
                swa_win,
            });
        }

        let selector = if cfg.is_dflash2 {
            let (w_hidden, tiled_hidden) =
                upload_qsc_opt(ctx, g_dft, sc_dft, "selector_hidden.weight", want_tiled)?;
            let pred_bytes = dequant_gguf_to_bf16_bytes(g_dft, "selector_predecessor.weight")?;
            let succ_bytes = dequant_gguf_to_bf16_bytes(g_dft, "selector_successor.weight")?;
            let pred_book = HostMappedBuffer::from_bytes(ctx, &pred_bytes)?;
            let succ_book = HostMappedBuffer::from_bytes(ctx, &succ_bytes)?;
            let r = cfg.selector_rank;
            let k = cfg.selector_top_k;
            Some(DfSelector {
                w_hidden,
                tiled_hidden,
                pred_book,
                succ_book,
                d_h_proj: DeviceBuffer::alloc(ctx, align256(bs * r * 4))?,
                d_part_vals: DeviceBuffer::alloc(ctx, align256(bs * TOPK_CHUNKS * k * 4))?,
                d_part_ids: DeviceBuffer::alloc(ctx, align256(bs * TOPK_CHUNKS * k * 4))?,
                d_top_vals: DeviceBuffer::alloc(ctx, align256(bs * k * 4))?,
                d_top_ids: DeviceBuffer::alloc(ctx, align256(bs * k * 4))?,
                // Tree walks emit up to 16 nodes (15 edges + anchor) regardless of `block_size`.
                d_out_toks: DeviceBuffer::alloc(ctx, align256(16 * 4))?,
                d_out_p1: DeviceBuffer::alloc(ctx, align256(15 * 4))?,
            })
        } else {
            None
        };

        let tree_inv_temp = tree_inv_temp.filter(|_| cfg.is_dflash2 && cfg.block_size <= 16);
        let shortlist = build_shortlist(ctx, g_tgt, sc_tgt, h, target_vocab, want_tiled, tree_inv_temp.is_some())?;
        let draft_vocab = shortlist.as_ref().map_or(target_vocab, |s| s.lm.rows);

        let a = |bytes: usize| DeviceBuffer::alloc(ctx, align256(bytes));
        let max_q8 = h.max(q_dim);
        let dyn_dim = cfg.dyn_dim().max(16);

        let me = Self {
            cfg,
            max_tap_rows,
            draft_vocab,
            tree_inv_temp,
            fc,
            tiled_fc,
            enc_out_norm,
            out_norm,
            d_mask_emb,
            d_anchor_emb,
            layers,
            selector,
            shortlist,
            d_taps: a(max_tap_rows * taps_dim * 2)?,
            d_taps_q8: a(COMMIT_CHUNK * taps_dim)?,
            d_taps_ds: a(COMMIT_CHUNK * (taps_dim / 16) * 8)?,
            d_ctx_f32: a(COMMIT_CHUNK * h * 4)?,
            d_ctx_bf16: a(COMMIT_CHUNK * h * 2)?,
            d_ctx_q8: a(COMMIT_CHUNK * h)?,
            d_ctx_ds: a(COMMIT_CHUNK * (h / 16) * 8)?,
            d_ctx_k: a(COMMIT_CHUNK * kv_dim * 4)?,
            d_ctx_v: a(COMMIT_CHUNK * kv_dim * 4)?,
            d_h: a(bs * h * 4)?,
            d_sub: a(bs * h * 4)?,
            d_xn_bf16: a(bs * max_q8 * 2)?,
            d_xn_q8: a(bs * max_q8)?,
            d_xn_ds: a(bs * (max_q8 / 16) * 8)?,
            d_conv_bf16: a(bs * h * 2)?,
            d_conv_q8: a(bs * h)?,
            d_conv_ds: a(bs * (h / 16) * 8)?,
            d_dyn: a(bs * dyn_dim * 4)?,
            d_q: a(bs * q_dim * 4)?,
            d_k: a(bs * kv_dim * 4)?,
            d_v: a(bs * kv_dim * 4)?,
            d_kv_noise: a(2 * bs * kv_dim * 2)?,
            d_gate: a(bs * ff * 4)?,
            d_up: a(bs * ff * 4)?,
            d_ff_bf16: a(bs * ff * 2)?,
            d_ff_q8: a(bs * ff)?,
            d_ff_ds: a(bs * (ff / 16) * 8)?,
            d_logits: a(bs * draft_vocab * 4)?,
            d_t2_pf: a(bs * TOPK_CHUNKS * 3 * 4)?,
            d_t2_pi: a(bs * TOPK_CHUNKS * 2 * 4)?,
            d_t2_out: a(4 * bs * 4)?,
            d_gemm_partials: DeviceBuffer::alloc(ctx, 8 << 20)?,
            d_round_args: a(16)?,
            propose_warmed_mask: 0,
            propose_graphs: std::collections::HashMap::new(),
            committed_len: 0,
            _draft_sc: None,
        };
        eprintln!(
            "DFlashCuda loaded: {} {}L (H={}, F={}, {}H/{}KV×{}D, B={}, taps={:?}, draft_vocab={})",
            if me.cfg.is_dflash2 { "DFlash2" } else { "DFlash" },
            me.cfg.n_layer,
            me.cfg.n_embd,
            me.cfg.n_ff,
            me.cfg.n_head,
            me.cfg.n_head_kv,
            me.cfg.head_dim,
            me.cfg.block_size,
            me.cfg.target_layers,
            me.draft_vocab,
        );
        Ok(me)
    }

    pub fn reset(&mut self) {
        self.committed_len = 0;
    }

    pub fn vram_bytes(&self) -> u64 {
        let lin_b = |l: &QscLinear| (l.codes.len() + l.params.as_ref().map_or(0, DeviceBuffer::len)) as u64;
        let mut tot = lin_b(&self.fc)
            + (self.enc_out_norm.len()
                + self.out_norm.len()
                + self.d_mask_emb.len()
                + self.d_anchor_emb.len()
                + self.d_taps.len()
                + self.d_taps_q8.len()
                + self.d_taps_ds.len()
                + self.d_ctx_f32.len()
                + self.d_ctx_bf16.len()
                + self.d_ctx_q8.len()
                + self.d_ctx_ds.len()
                + self.d_ctx_k.len()
                + self.d_ctx_v.len()
                + self.d_h.len()
                + self.d_sub.len()
                + self.d_xn_bf16.len()
                + self.d_xn_q8.len()
                + self.d_xn_ds.len()
                + self.d_conv_bf16.len()
                + self.d_conv_q8.len()
                + self.d_conv_ds.len()
                + self.d_dyn.len()
                + self.d_q.len()
                + self.d_k.len()
                + self.d_v.len()
                + self.d_kv_noise.len()
                + self.d_gate.len()
                + self.d_up.len()
                + self.d_ff_bf16.len()
                + self.d_ff_q8.len()
                + self.d_ff_ds.len()
                + self.d_logits.len()
                + self.d_t2_pf.len()
                + self.d_t2_pi.len()
                + self.d_t2_out.len()) as u64;
        for ly in &self.layers {
            tot += lin_b(&ly.w_q)
                + lin_b(&ly.w_k)
                + lin_b(&ly.w_v)
                + lin_b(&ly.w_o)
                + lin_b(&ly.w_gate)
                + lin_b(&ly.w_up)
                + lin_b(&ly.w_down)
                + (ly.attn_norm.len()
                    + ly.ffn_norm.len()
                    + ly.q_norm.len()
                    + ly.k_norm.len()
                    + ly.k_ring.len()
                    + ly.v_ring.len()) as u64;
            if let Some(c) = &ly.conv {
                tot += lin_b(&c.attn_conv_proj)
                    + lin_b(&c.ffn_conv_proj)
                    + (c.attn_conv_base.len() + c.ffn_conv_base.len()) as u64;
            }
        }
        if let Some(sel) = &self.selector {
            tot += lin_b(&sel.w_hidden)
                + (sel.d_h_proj.len()
                    + sel.d_part_vals.len()
                    + sel.d_part_ids.len()
                    + sel.d_top_vals.len()
                    + sel.d_top_ids.len()
                    + sel.d_out_toks.len()
                    + sel.d_out_p1.len()) as u64;
        }
        if let Some(sl) = &self.shortlist {
            tot += lin_b(&sl.lm) + (sl.d_sl_ids.len() + sl.d_pairs.len()) as u64;
        }
        tot
    }

    /// A fresh Glimmer request must not inherit proposals from the previous
    /// request. Restore only changed rows, including after a ring wrap.
    pub(crate) fn reset_glimmer(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_lm_head: &QscLinear,
    ) -> Result<()> {
        self.reset();
        let Some(sl) = &mut self.shortlist else { return Ok(()) };
        sl.dyn_cursor = 0;
        let mut pairs = Vec::new();
        // Invalidate all displaced IDs first: an initial ID can now be in
        // a different ring slot, so restoring one slot at a time is unsafe.
        for (i, &tok) in sl.initial_dynamic.iter().enumerate() {
            let slot = sl.static_len + i;
            let old = sl.d2t[slot];
            if old != tok {
                sl.t2d[old as usize] = u32::MAX;
                pairs.extend([slot as u32, tok]);
            }
        }
        for pair in pairs.chunks_exact(2) {
            sl.d2t[pair[0] as usize] = pair[1];
            sl.t2d[pair[1] as usize] = pair[0];
        }
        Self::gather_shortlist(sl, kernels, stream, target_lm_head, &pairs)
    }

    /// Update the dynamic GPU shortlist ring for any prompt/generated tokens not yet present (zero host LM readback!).
    pub fn ensure_shortlist_tokens_async(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_lm_head: &QscLinear,
        tokens: &[u32],
    ) -> Result<()> {
        let Some(sl) = &mut self.shortlist else {
            return Ok(());
        };
        if sl.dyn_cap == 0 {
            return Ok(());
        }
        let mut pairs = Vec::<u32>::new();
        let mut seen = HashSet::<u32>::new();
        for &tok in tokens {
            let t = tok as usize;
            if t < sl.t2d.len() && sl.t2d[t] == u32::MAX && seen.insert(tok) {
                let slot = sl.static_len + sl.dyn_cursor;
                sl.dyn_cursor = (sl.dyn_cursor + 1) % sl.dyn_cap;
                let old = sl.d2t[slot] as usize;
                if old < sl.t2d.len() {
                    sl.t2d[old] = u32::MAX;
                }
                sl.d2t[slot] = tok;
                sl.t2d[t] = slot as u32;
                pairs.push(slot as u32);
                pairs.push(tok);
                if pairs.len() / 2 >= sl.dyn_cap {
                    break;
                }
            }
        }
        Self::gather_shortlist(sl, kernels, stream, target_lm_head, &pairs)
    }

    fn gather_shortlist(
        sl: &DfShortlist,
        kernels: &Kernels,
        stream: &Stream,
        target_lm_head: &QscLinear,
        pairs: &[u32],
    ) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let n_pairs = pairs.len() / 2;
        sl.d_pairs.write_async(0, bytemuck::cast_slice(pairs), stream)?;
        // One transfer for the entire ring (at most 2 KiB), even on wrap.
        sl.d_sl_ids.write_async(sl.static_len * 4, bytemuck::cast_slice(&sl.d2t[sl.static_len..]), stream)?;
        let mut ga = AsrOpArgs {
            b0: target_lm_head.codes.ptr(),
            b1: sl.lm.codes.ptr(),
            b2: target_lm_head.params.as_ref().map_or(0, DeviceBuffer::ptr),
            b3: sl.lm.params.as_ref().map_or(0, DeviceBuffer::ptr),
            b4: sl.d_pairs.ptr(),
            b5: sl.tiled_lm.as_ref().map_or(0, |t| t.codes.ptr()),
            b6: sl.tiled_lm.as_ref().map_or(0, |t| t.params.ptr()),
            a0: sl.codes_row_bytes as u32,
            a1: sl.params_row_bytes as u32,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "df_gather_shortlist_rows",
                &LaunchConfig::new([n_pairs as u32, 1, 1], [256, 1, 1], stream),
                &mut ga,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear_m(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        w: &QscLinear,
        tw: Option<&GlTiledW>,
        x_bf16: u64,
        x_q8: u64,
        x_ds: u64,
        out: u64,
        m: usize,
    ) -> Result<()> {
        if let Some(t) = tw {
            if launch_q4k_m16_tiled_into(
                kernels,
                stream,
                w,
                t,
                m,
                out,
                x_q8,
                x_ds,
                self.d_gemm_partials.ptr(),
                self.d_gemm_partials.len(),
                false,
            )? {
                return Ok(());
            }
        }
        if crate::glimmer_q4k::launch_bf16_m16_into(
            kernels,
            stream,
            w,
            m,
            out,
            x_bf16,
            self.d_gemm_partials.ptr(),
            self.d_gemm_partials.len(),
            1,
        )? {
            return Ok(());
        }
        if launch_q4k_m16_into(
            kernels,
            stream,
            w,
            m,
            out,
            x_q8,
            x_ds,
            self.d_gemm_partials.ptr(),
            self.d_gemm_partials.len(),
            false,
        )? {
            return Ok(());
        }
        w.launch_prequant(kernels, stream, x_bf16, x_q8, x_ds, out, m, 1, 0.0, 0)
    }

    /// Pack target hidden states `src [m, H]` (F32 or BF16) into `d_taps [m, n_taps * H]` at tap slot `tap_idx`.
    pub fn tap_pack_async(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        target_h_ptr: u64,
        is_bf16: bool,
        m: usize,
        tap_idx: usize,
    ) -> Result<()> {
        ensure!(m <= self.max_tap_rows, "DFlash tap_pack m={m} > max_tap_rows {}", self.max_tap_rows);
        let h = self.cfg.n_embd;
        let stride = self.cfg.target_layers.len() * h;
        let mut pa = AsrOpArgs {
            b0: target_h_ptr,
            b1: self.d_taps.ptr(),
            a0: h as u32,
            a1: stride as u32,
            a2: (tap_idx * h) as u32,
            a3: u32::from(is_bf16),
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "df_pack_tap_bf16",
                &LaunchConfig::new([(h as u32).div_ceil(256), m as u32, 1], [256, 1, 1], stream),
                &mut pa,
            )?;
        }
        Ok(())
    }

    /// Commit `count` verified rows from `d_taps[row_off .. row_off + count]` into all draft KV rings starting at `pos0`.
    pub fn commit_taps_async(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        pos0: usize,
        row_off: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(
            row_off + count <= self.max_tap_rows,
            "DFlash commit_taps {}+{} > max_tap_rows {}",
            row_off,
            count,
            self.max_tap_rows
        );
        let h = self.cfg.n_embd;
        let taps_dim = self.cfg.target_layers.len() * h;
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let norm_tpb: u32 = if h >= 4096 { 1024 } else if h >= 1024 { 512 } else { 256 };

        let mut done = 0usize;
        while done < count {
            let n = (count - done).min(COMMIT_CHUNK);
            let tap_src = self.d_taps.ptr() + ((row_off + done) * taps_dim * 2) as u64;
            let mut q8 = AsrOpArgs {
                b0: tap_src,
                b1: 0,
                b2: self.d_taps_q8.ptr(),
                b3: self.d_taps_ds.ptr(),
                a0: taps_dim as u32,
                a1: 1u32, // src is BF16!
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "df_rows_to_bf16_q8",
                    &LaunchConfig::new([n as u32, taps_dim.div_ceil(256) as u32, 1], [256, 1, 1], stream),
                    &mut q8,
                )?;
            }
            self.launch_linear_m(
                kernels,
                stream,
                &self.fc,
                self.tiled_fc.as_ref(),
                tap_src,
                self.d_taps_q8.ptr(),
                self.d_taps_ds.ptr(),
                self.d_ctx_f32.ptr(),
                n,
            )?;
            let mut norm = FlintElemArgs {
                h: self.d_ctx_f32.ptr(),
                norm_w: self.enc_out_norm.ptr(),
                out_bf16: self.d_ctx_bf16.ptr(),
                out_q8: self.d_ctx_q8.ptr(),
                out_ds: self.d_ctx_ds.ptr(),
                m: n as i32,
                dim: h as i32,
                flags: 2, // skip_add = true
                eps: self.cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "fl_res_add_rmsnorm_q8",
                    &LaunchConfig::new([n as u32, 1, 1], [norm_tpb, 1, 1], stream),
                    &mut norm,
                )?;
            }
            let cur_pos = (pos0 + done) as u32;
            for lyr in &self.layers {
                self.launch_linear_m(
                    kernels,
                    stream,
                    &lyr.w_k,
                    lyr.tiled_k.as_ref(),
                    self.d_ctx_bf16.ptr(),
                    self.d_ctx_q8.ptr(),
                    self.d_ctx_ds.ptr(),
                    self.d_ctx_k.ptr(),
                    n,
                )?;
                self.launch_linear_m(
                    kernels,
                    stream,
                    &lyr.w_v,
                    lyr.tiled_v.as_ref(),
                    self.d_ctx_bf16.ptr(),
                    self.d_ctx_q8.ptr(),
                    self.d_ctx_ds.ptr(),
                    self.d_ctx_v.ptr(),
                    n,
                )?;
                let mut kc = AsrOpArgs {
                    b0: self.d_ctx_k.ptr(),
                    b1: self.d_ctx_v.ptr(),
                    b2: lyr.k_norm.ptr(),
                    b3: lyr.k_ring.ptr(),
                    b4: lyr.v_ring.ptr(),
                    a0: (nkv as u32) | ((hd as u32) << 16),
                    a1: self.cfg.rope_dim as u32,
                    a2: cur_pos,
                    a3: lyr.ring_cap as u32,
                    f0: self.cfg.rms_eps,
                    f1: self.cfg.rope_base,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "df_kv_commit_f16",
                        &LaunchConfig::new([nkv as u32, n as u32, 1], [128, 1, 1], stream),
                        &mut kc,
                    )?;
                }
            }
            done += n;
        }
        self.committed_len = pos0 + count;
        Ok(())
    }

    /// Run one parallel DFlash / DFlash 2 proposal pass (`block_len = 2..=cfg.block_size`) anchored at `anchor_tok`
    /// at sequence position `pos0` (`ctx_len == pos0`). Returns `block_len - 1` draft tokens!
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        g_tgt: Option<&Gguf>,
        target_lm_head: &QscLinear,
        anchor_tok: u32,
        anchor_emb_gpu: Option<(u64, bool)>,
        pos0: usize,
        block_len: usize,
    ) -> Result<DFlashProposal> {
        self.propose_block_inner(
            kernels, stream, g_tgt, target_lm_head, anchor_tok, anchor_emb_gpu, pos0, block_len, None,
        )
    }

    /// Run one parallel proposal pass returning `(proposal, Some(parents))` when a DFlash-2 bilinear
    /// Markov selector is loaded (`df_selector_tree`), or `(proposal, None)` for DFlash v1 top-2.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block_tree(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        g_tgt: Option<&Gguf>,
        target_lm_head: &QscLinear,
        anchor_tok: u32,
        anchor_emb_gpu: Option<(u64, bool)>,
        pos0: usize,
        block_len: usize,
    ) -> Result<(DFlashProposal, Option<[u32; 16]>)> {
        if self.selector.is_some() {
            let mut parents = [0u32; 16];
            let prop = self.propose_block_inner(
                kernels,
                stream,
                g_tgt,
                target_lm_head,
                anchor_tok,
                anchor_emb_gpu,
                pos0,
                block_len,
                Some(&mut parents),
            )?;
            Ok((prop, Some(parents)))
        } else {
            let prop = self.propose_block_inner(
                kernels, stream, g_tgt, target_lm_head, anchor_tok, anchor_emb_gpu, pos0, block_len, None,
            )?;
            Ok((prop, None))
        }
    }

    /// CUDA-Graph-captured parallel DFlash / DFlash 2 proposal pass using a fixed device embedding
    /// table base pointer `(embed_base_ptr, is_bf16)` and 8-byte device `d_round_args` `[anchor_tok, pos0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block_table_emb(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_lm_head: &QscLinear,
        anchor_tok: u32,
        embed_table_gpu: (u64, bool),
        pos0: usize,
        block_len: usize,
    ) -> Result<DFlashProposal> {
        let bs = block_len.clamp(2, self.cfg.block_size);
        let steps = bs - 1;
        self.ensure_shortlist_tokens_async(kernels, stream, target_lm_head, &[anchor_tok])?;
        let ra = [anchor_tok, pos0 as u32];
        self.d_round_args.write_async(0, bytemuck::cast_slice(&ra), stream)?;
        let anc_flags = u32::from(embed_table_gpu.1) | 2u32;
        let lm_codes_ptr = match &self.shortlist {
            Some(sl) => sl.lm.codes.ptr(),
            None => target_lm_head.codes.ptr(),
        };
        let key = (bs, embed_table_gpu.0, embed_table_gpu.1, lm_codes_ptr);
        let use_graph = !crate::runner::env_flag("DFLASH_NO_GRAPH") && bs < 32;
        if use_graph {
            let bit = 1u32 << bs;
            let warmed = (self.propose_warmed_mask & bit) != 0;
            let ra_ptr = self.d_round_args.ptr();
            if let Some(ge) = self.propose_graphs.get(&key) {
                ge.launch(stream)?;
            } else if !warmed {
                self.launch_propose_body(
                    kernels,
                    stream,
                    target_lm_head,
                    anchor_tok,
                    embed_table_gpu.0,
                    anc_flags,
                    pos0,
                    bs,
                    0,
                    ra_ptr,
                )?;
                self.propose_warmed_mask |= bit;
            } else if let Some(ge) = crate::runner::try_capture_graph(stream, || {
                self.launch_propose_body(
                    kernels,
                    stream,
                    target_lm_head,
                    anchor_tok,
                    embed_table_gpu.0,
                    anc_flags,
                    pos0,
                    bs,
                    0,
                    ra_ptr,
                )
            })? {
                self.propose_graphs.insert(key, ge);
            }
        } else {
            self.launch_propose_body(
                kernels,
                stream,
                target_lm_head,
                anchor_tok,
                embed_table_gpu.0,
                anc_flags,
                pos0,
                bs,
                0,
                self.d_round_args.ptr(),
            )?;
        }
        self.read_proposal_host(stream, bs, steps, 0, None)
    }

    /// With `parents`, return nodes in parent-before-child order. Row zero
    /// is the anchor; the caller verifies the tree rather than using p1/p2.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_block_inner(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        g_tgt: Option<&Gguf>,
        target_lm_head: &QscLinear,
        anchor_tok: u32,
        anchor_emb_gpu: Option<(u64, bool)>,
        pos0: usize,
        block_len: usize,
        parents: Option<&mut [u32; 16]>,
    ) -> Result<DFlashProposal> {
        let bs = block_len.clamp(2, self.cfg.block_size);
        let tree_nodes = if parents.is_some() { block_len.clamp(2, 16) } else { 0 };
        ensure!(parents.is_none() || (bs <= 16 && self.selector.is_some()), "invalid tree geometry");
        let steps = bs - 1;
        let h = self.cfg.n_embd;

        // 0. Ensure anchor token is in dynamic shortlist if shortlisted
        self.ensure_shortlist_tokens_async(kernels, stream, target_lm_head, &[anchor_tok])?;

        // 1. Init `[anchor_emb, mask_emb x (bs - 1)]` in `d_h [bs, h]` F32
        let (anc_ptr, anc_is_bf16) = if let Some((ptr, is_bf16)) = anchor_emb_gpu {
            (ptr, is_bf16)
        } else {
            let g_t = g_tgt.context("DFlash propose_block requires anchor_emb_gpu or g_tgt")?;
            let row = dequant_gguf_row_f32(g_t, "token_embd.weight", anchor_tok as usize, h)?;
            self.d_anchor_emb.write_async(0, bytemuck::cast_slice(&row), stream)?;
            (self.d_anchor_emb.ptr(), false)
        };
        self.launch_propose_body(
            kernels,
            stream,
            target_lm_head,
            anchor_tok,
            anc_ptr,
            u32::from(anc_is_bf16),
            pos0,
            bs,
            tree_nodes,
            0,
        )?;
        self.read_proposal_host(stream, bs, steps, tree_nodes, parents)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_propose_body(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        target_lm_head: &QscLinear,
        anchor_tok: u32,
        anc_ptr: u64,
        anc_flags: u32,
        pos0: usize,
        bs: usize,
        tree_nodes: usize,
        round_args_ptr: u64,
    ) -> Result<()> {
        let is_tree = tree_nodes >= 2;
        let steps = bs - 1;
        let h = self.cfg.n_embd;
        let ff = self.cfg.n_ff;
        let nh = self.cfg.n_head;
        let nkv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim;
        let kv_dim = nkv * hd;
        let norm_tpb: u32 = if h >= 4096 { 1024 } else if h >= 1024 { 512 } else { 256 };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let conv_chunks = (h as u32).div_ceil(256);
        let ra_lo = round_args_ptr as u32;
        let ra_hi = (round_args_ptr >> 32) as u32;

        let mut init = AsrOpArgs {
            b0: anc_ptr,
            b1: self.d_mask_emb.ptr(),
            b2: self.d_h.ptr(),
            b3: round_args_ptr,
            a0: h as u32,
            a1: anc_flags,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "df_init_block_f32",
                &LaunchConfig::new([(h as u32).div_ceil(256), bs as u32, 1], [256, 1, 1], stream),
                &mut init,
            )?;
        }

        // Initial RMSNorm for layer 0
        let mut norm0 = FlintElemArgs {
            h: self.d_h.ptr(),
            norm_w: self.layers[0].attn_norm.ptr(),
            out_bf16: self.d_xn_bf16.ptr(),
            out_q8: self.d_xn_q8.ptr(),
            out_ds: self.d_xn_ds.ptr(),
            m: bs as i32,
            dim: h as i32,
            flags: 2,
            eps: self.cfg.rms_eps,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "fl_res_add_rmsnorm_q8",
                &LaunchConfig::new([bs as u32, 1, 1], [norm_tpb, 1, 1], stream),
                &mut norm0,
            )?;
        }

        let k_noise_ptr = self.d_kv_noise.ptr();
        let v_noise_ptr = self.d_kv_noise.ptr() + (bs * kv_dim * 2) as u64;
        let conv_meta = (self.cfg.conv_kernel as u32) | ((self.cfg.conv_group_size as u32) << 16);

        // 2. Draft layers (5 or 6 layers)
        let n_lyr = self.layers.len();
        for (l, lyr) in self.layers.iter().enumerate() {
            // 2a. Optional Attention dynamic causal conv prepare
            let (qkv_bf16, qkv_q8, qkv_ds) = if let Some(cv) = &lyr.conv {
                self.launch_linear_m(
                    kernels,
                    stream,
                    &cv.attn_conv_proj,
                    cv.tiled_attn_proj.as_ref(),
                    self.d_xn_bf16.ptr(),
                    self.d_xn_q8.ptr(),
                    self.d_xn_ds.ptr(),
                    self.d_dyn.ptr(),
                    bs,
                )?;
                let mut cp = AsrOpArgs {
                    b0: self.d_xn_bf16.ptr(),
                    b1: cv.attn_conv_base.ptr(),
                    b2: self.d_dyn.ptr(),
                    b4: self.d_conv_bf16.ptr(),
                    b5: self.d_conv_q8.ptr(),
                    b6: self.d_conv_ds.ptr(),
                    a0: h as u32,
                    a1: conv_meta,
                    a2: 0u32, // side 0 prepare
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "df_conv_op_q8",
                        &LaunchConfig::new([bs as u32, conv_chunks, 1], [256, 1, 1], stream),
                        &mut cp,
                    )?;
                }
                (self.d_conv_bf16.ptr(), self.d_conv_q8.ptr(), self.d_conv_ds.ptr())
            } else {
                (self.d_xn_bf16.ptr(), self.d_xn_q8.ptr(), self.d_xn_ds.ptr())
            };

            // 2b. Q, K, V projections + QK-norm/RoPE + Split-KV block attention -> fused Q8_1_16 + o_proj
            self.launch_linear_m(kernels, stream, &lyr.w_q, lyr.tiled_q.as_ref(), qkv_bf16, qkv_q8, qkv_ds, self.d_q.ptr(), bs)?;
            self.launch_linear_m(kernels, stream, &lyr.w_k, lyr.tiled_k.as_ref(), qkv_bf16, qkv_q8, qkv_ds, self.d_k.ptr(), bs)?;
            self.launch_linear_m(kernels, stream, &lyr.w_v, lyr.tiled_v.as_ref(), qkv_bf16, qkv_q8, qkv_ds, self.d_v.ptr(), bs)?;

            let mut qp = AsrOpArgs {
                b0: self.d_q.ptr(),
                b1: self.d_k.ptr(),
                b2: self.d_v.ptr(),
                b3: lyr.q_norm.ptr(),
                b4: lyr.k_norm.ptr(),
                b5: k_noise_ptr,
                b6: v_noise_ptr,
                a0: (nh as u32) | ((nkv as u32) << 16),
                a1: (hd as u32) | ((self.cfg.rope_dim as u32) << 16),
                a2: pos0 as u32,
                a4: ra_lo,
                a5: ra_hi,
                f0: self.cfg.rms_eps,
                f1: self.cfg.rope_base,
                ..Default::default()
            };
            let mut att = AsrOpArgs {
                b0: self.d_q.ptr(),
                b1: lyr.k_ring.ptr(),
                b2: lyr.v_ring.ptr(),
                b3: self.d_kv_noise.ptr(),
                b4: self.d_xn_bf16.ptr(),
                b5: self.d_xn_q8.ptr(),
                b6: self.d_xn_ds.ptr(),
                a0: (nh as u32) | ((nkv as u32) << 16),
                a1: pos0 as u32,
                a2: lyr.ring_cap as u32,
                a3: (bs as u32) | (u32::from(lyr.causal) << 16),
                a4: lyr.swa_win as u32,
                a5: ra_lo,
                f0: scale,
                f1: f32::from_bits(ra_hi),
            };
            unsafe {
                kernels.launch(
                    "df_attn_qk_prep_f16",
                    &LaunchConfig::new([(nh + nkv) as u32, bs as u32, 1], [128, 1, 1], stream),
                    &mut qp,
                )?;
                kernels.launch(
                    "df_attn_attend_d128_q8",
                    &LaunchConfig::new([nh as u32, bs as u32, 1], [256, 1, 1], stream),
                    &mut att,
                )?;
            }
            self.launch_linear_m(
                kernels,
                stream,
                &lyr.w_o,
                lyr.tiled_o.as_ref(),
                self.d_xn_bf16.ptr(),
                self.d_xn_q8.ptr(),
                self.d_xn_ds.ptr(),
                self.d_sub.ptr(),
                bs,
            )?;

            // 2c. Attention residual add (+ optional conv finish) + FFN RMSNorm
            if let Some(cv) = &lyr.conv {
                let mut cf = AsrOpArgs {
                    b0: self.d_sub.ptr(),
                    b1: cv.attn_conv_base.ptr(),
                    b2: self.d_dyn.ptr(),
                    b3: self.d_h.ptr(),
                    a0: h as u32,
                    a1: conv_meta,
                    a2: 1u32, // side 1 finish -> adds into d_h
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "df_conv_op_q8",
                        &LaunchConfig::new([bs as u32, conv_chunks, 1], [256, 1, 1], stream),
                        &mut cf,
                    )?;
                }
            }
            let mut fnm = FlintElemArgs {
                h: self.d_h.ptr(),
                sub_in: self.d_sub.ptr(),
                norm_w: lyr.ffn_norm.ptr(),
                out_bf16: self.d_xn_bf16.ptr(),
                out_q8: self.d_xn_q8.ptr(),
                out_ds: self.d_xn_ds.ptr(),
                m: bs as i32,
                dim: h as i32,
                flags: if lyr.conv.is_some() { 2 } else { 0 },
                eps: self.cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "fl_res_add_rmsnorm_q8",
                    &LaunchConfig::new([bs as u32, 1, 1], [norm_tpb, 1, 1], stream),
                    &mut fnm,
                )?;
            }

            // 2d. Optional MLP dynamic conv prepare
            let (ff_bf16, ff_q8, ff_ds) = if let Some(cv) = &lyr.conv {
                self.launch_linear_m(
                    kernels,
                    stream,
                    &cv.ffn_conv_proj,
                    cv.tiled_ffn_proj.as_ref(),
                    self.d_xn_bf16.ptr(),
                    self.d_xn_q8.ptr(),
                    self.d_xn_ds.ptr(),
                    self.d_dyn.ptr(),
                    bs,
                )?;
                let mut cp = AsrOpArgs {
                    b0: self.d_xn_bf16.ptr(),
                    b1: cv.ffn_conv_base.ptr(),
                    b2: self.d_dyn.ptr(),
                    b4: self.d_conv_bf16.ptr(),
                    b5: self.d_conv_q8.ptr(),
                    b6: self.d_conv_ds.ptr(),
                    a0: h as u32,
                    a1: conv_meta,
                    a2: 0u32,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "df_conv_op_q8",
                        &LaunchConfig::new([bs as u32, conv_chunks, 1], [256, 1, 1], stream),
                        &mut cp,
                    )?;
                }
                (self.d_conv_bf16.ptr(), self.d_conv_q8.ptr(), self.d_conv_ds.ptr())
            } else {
                (self.d_xn_bf16.ptr(), self.d_xn_q8.ptr(), self.d_xn_ds.ptr())
            };

            // 2e. SwiGLU FFN
            self.launch_linear_m(kernels, stream, &lyr.w_gate, lyr.tiled_gate.as_ref(), ff_bf16, ff_q8, ff_ds, self.d_gate.ptr(), bs)?;
            self.launch_linear_m(kernels, stream, &lyr.w_up, lyr.tiled_up.as_ref(), ff_bf16, ff_q8, ff_ds, self.d_up.ptr(), bs)?;
            let mut sw = AsrOpArgs {
                b0: self.d_gate.ptr(),
                b1: self.d_up.ptr(),
                b2: self.d_ff_bf16.ptr(),
                b3: self.d_ff_q8.ptr(),
                b4: self.d_ff_ds.ptr(),
                a0: ff as u32,
                ..Default::default()
            };
            let gx = ((ff / 32) as u32).div_ceil(8).min(64);
            unsafe {
                kernels.launch(
                    "df_swiglu_q8",
                    &LaunchConfig::new([gx, bs as u32, 1], [256, 1, 1], stream),
                    &mut sw,
                )?;
            }
            self.launch_linear_m(
                kernels,
                stream,
                &lyr.w_down,
                lyr.tiled_down.as_ref(),
                self.d_ff_bf16.ptr(),
                self.d_ff_q8.ptr(),
                self.d_ff_ds.ptr(),
                self.d_sub.ptr(),
                bs,
            )?;

            // 2f. MLP residual add (+ optional conv finish) + next layer norm (or final `output_norm`)
            if let Some(cv) = &lyr.conv {
                let mut cf = AsrOpArgs {
                    b0: self.d_sub.ptr(),
                    b1: cv.ffn_conv_base.ptr(),
                    b2: self.d_dyn.ptr(),
                    b3: self.d_h.ptr(),
                    a0: h as u32,
                    a1: conv_meta,
                    a2: 1u32,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "df_conv_op_q8",
                        &LaunchConfig::new([bs as u32, conv_chunks, 1], [256, 1, 1], stream),
                        &mut cf,
                    )?;
                }
            }
            let next_nw = if l + 1 < n_lyr {
                self.layers[l + 1].attn_norm.ptr()
            } else {
                self.out_norm.ptr()
            };
            let mut nxt = FlintElemArgs {
                h: self.d_h.ptr(),
                sub_in: self.d_sub.ptr(),
                norm_w: next_nw,
                out_bf16: self.d_xn_bf16.ptr(),
                out_q8: self.d_xn_q8.ptr(),
                out_ds: self.d_xn_ds.ptr(),
                m: bs as i32,
                dim: h as i32,
                flags: if lyr.conv.is_some() { 2 } else { 0 },
                eps: self.cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "fl_res_add_rmsnorm_q8",
                    &LaunchConfig::new([bs as u32, 1, 1], [norm_tpb, 1, 1], stream),
                    &mut nxt,
                )?;
            }
        }

        // 3. Slice rows `1..bs` (`steps = bs - 1` draft positions!) -> LM head (`shortlist` or full `target_lm_head`)
        let x_bf16_s = self.d_xn_bf16.ptr() + (h * 2) as u64;
        let x_q8_s = self.d_xn_q8.ptr() + h as u64;
        let x_ds_s = self.d_xn_ds.ptr() + ((h / 16) * 8) as u64;
        let (lm_ref, lm_tw, sl_ids_ptr) = match &self.shortlist {
            Some(sl) => (&sl.lm, sl.tiled_lm.as_ref(), sl.d_sl_ids.ptr()),
            None => (target_lm_head, None, 0u64),
        };
        let dv = lm_ref.rows;
        self.launch_linear_m(
            kernels,
            stream,
            lm_ref,
            lm_tw,
            x_bf16_s,
            x_q8_s,
            x_ds_s,
            self.d_logits.ptr(),
            steps,
        )?;

        // 4a. DFlash 2 path: selector_hidden -> parallel Top-16 -> single-CTA 256-rank bilinear Markov path walk!
        if let Some(sel) = &self.selector {
            let k = self.cfg.selector_top_k;
            self.launch_linear_m(
                kernels,
                stream,
                &sel.w_hidden,
                sel.tiled_hidden.as_ref(),
                x_bf16_s,
                x_q8_s,
                x_ds_s,
                sel.d_h_proj.ptr(),
                steps,
            )?;
            let mut tk1 = AsrOpArgs {
                b0: self.d_logits.ptr(),
                b1: sel.d_part_vals.ptr(),
                b2: sel.d_part_ids.ptr(),
                a0: dv as u32,
                a1: dv as u32,
                a2: k as u32,
                ..Default::default()
            };
            let mut tk2 = AsrOpArgs {
                b0: sel.d_part_vals.ptr(),
                b1: sel.d_part_ids.ptr(),
                b2: sl_ids_ptr,
                b3: sel.d_top_vals.ptr(),
                b4: sel.d_top_ids.ptr(),
                a0: (TOPK_CHUNKS * k) as u32,
                a1: k as u32,
                f0: self.cfg.logit_scale,
                ..Default::default()
            };
            let (a1, a2, a3, f0, f1) = if is_tree {
                let default_inv_temp = self.tree_inv_temp.unwrap_or(1.0);
                let inv_temp = std::env::var("LUNATIC_DFLASH_TREE_TEMP").or_else(|_| std::env::var("LUNATIC_GLIMMER_TREE_TEMP"))
                    .ok()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(default_inv_temp);
                let beta0 = std::env::var("LUNATIC_DFLASH_TREE_BETA0").or_else(|_| std::env::var("LUNATIC_GLIMMER_TREE_BETA0"))
                    .ok()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0)
                    .clamp(0.0, 10.0);
                let beta_deep = std::env::var("LUNATIC_DFLASH_TREE_BETA_DEEP").or_else(|_| std::env::var("LUNATIC_GLIMMER_TREE_BETA_DEEP"))
                    .ok()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0)
                    .clamp(0.0, 10.0);
                let gamma = std::env::var("LUNATIC_DFLASH_TREE_GAMMA").or_else(|_| std::env::var("LUNATIC_GLIMMER_TREE_GAMMA"))
                    .ok()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0)
                    .clamp(0.1, 1.0);
                let b0_bits = half::f16::from_f32(beta0).to_bits() as u32;
                let bd_bits = half::f16::from_f32(beta_deep).to_bits() as u32;
                // Low 16 bits = edges (`tree_nodes - 1` in 1..=15); bits 16..23 = max depth (`steps = bs - 1`).
                let tree_edges = (tree_nodes - 1).clamp(1, 15) as u32;
                (
                    0x8000_0000u32 | ((steps as u32) << 16) | tree_edges,
                    (k as u32) | (b0_bits << 16),
                    (self.cfg.selector_rank as u32) | (bd_bits << 16),
                    inv_temp,
                    gamma.ln(),
                )
            } else {
                (steps as u32, k as u32, self.cfg.selector_rank as u32, 1.0, 0.0)
            };
            let mut walk = AsrOpArgs {
                b0: sel.d_top_vals.ptr(),
                b1: sel.d_top_ids.ptr(),
                b2: sel.d_h_proj.ptr(),
                b3: sel.pred_book.ptr(),
                b4: sel.succ_book.ptr(),
                b5: sel.d_out_toks.ptr(),
                b6: sel.d_out_p1.ptr(),
                a0: anchor_tok,
                a1,
                a2,
                a3,
                a4: ra_lo,
                a5: ra_hi,
                f0,
                f1,
            };
            unsafe {
                kernels.launch(
                    "df_topk_stage1",
                    &LaunchConfig::new([TOPK_CHUNKS as u32, steps as u32, 1], [256, 1, 1], stream),
                    &mut tk1,
                )?;
                kernels.launch(
                    "df_topk_stage2",
                    &LaunchConfig::new([steps as u32, 1, 1], [256, 1, 1], stream),
                    &mut tk2,
                )?;
                kernels.launch(
                    if is_tree { "df_selector_tree" } else { "df_selector_walk" },
                    &LaunchConfig::new([1, 1, 1], [256, 1, 1], stream),
                    &mut walk,
                )?;
            }
            return Ok(());
        }

        // 4b. DFlash v1 path: parallel Top-2 + exact softmax `(top1, p1, top2, p2)`!
        let mut t2_1 = AsrOpArgs {
            b0: self.d_logits.ptr(),
            b1: self.d_t2_pf.ptr(),
            b2: self.d_t2_pi.ptr(),
            a0: dv as u32,
            a1: dv as u32,
            a2: steps as u32,
            ..Default::default()
        };
        let mut t2_2 = AsrOpArgs {
            b0: self.d_t2_pf.ptr(),
            b1: self.d_t2_pi.ptr(),
            b2: sl_ids_ptr,
            b3: self.d_t2_out.ptr(),
            a0: TOPK_CHUNKS as u32,
            a1: steps as u32,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "df_top2_softmax_stage1",
                &LaunchConfig::new([TOPK_CHUNKS as u32, steps as u32, 1], [256, 1, 1], stream),
                &mut t2_1,
            )?;
            kernels.launch(
                "df_top2_softmax_stage2",
                &LaunchConfig::new([steps as u32, 1, 1], [32, 1, 1], stream),
                &mut t2_2,
            )?;
        }
        Ok(())
    }

    fn read_proposal_host(
        &self,
        stream: &Stream,
        bs: usize,
        steps: usize,
        tree_nodes: usize,
        parents: Option<&mut [u32; 16]>,
    ) -> Result<DFlashProposal> {
        stream.synchronize()?;
        if let Some(sel) = &self.selector {
            let mut out_i32 = vec![0i32; steps + 1];
            let mut out_p1 = vec![0.0f32; steps];
            if let Some(parents) = parents {
                // Tree walk: `tree_nodes` (2..=16) nodes / `tree_nodes - 1` edges; `u32::MAX` marks exhaustion.
                let cap = tree_nodes.clamp(2, 16);
                let mut toks16 = [0i32; 16];
                let mut par15 = [0u32; 15];
                sel.d_out_toks.read(0, bytemuck::cast_slice_mut(&mut toks16[..cap]))?;
                sel.d_out_p1.read(0, bytemuck::cast_slice_mut(&mut par15[..cap - 1]))?;
                let n = (1..cap).find(|&i| par15[i - 1] == u32::MAX).unwrap_or(cap).max(2);
                let tokens: Vec<u32> = toks16[1..n].iter().map(|&x| x as u32).collect();
                parents[0] = 0;
                parents[1..n].copy_from_slice(&par15[..n - 1]);
                for p in parents[n..].iter_mut() {
                    *p = u32::MAX;
                }
                let n_tok = tokens.len();
                return Ok(DFlashProposal { top2: tokens.clone(), p2: vec![0.0; n_tok], tokens, p1: vec![0.0; n_tok] });
            }
            sel.d_out_toks.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
            {
                sel.d_out_p1.read(0, bytemuck::cast_slice_mut(&mut out_p1))?;
            }
            let tokens: Vec<u32> = out_i32[1..].iter().map(|&x| x as u32).collect();
            return Ok(DFlashProposal {
                top2: tokens.clone(),
                p2: vec![0.0; steps],
                tokens,
                p1: out_p1,
            });
        }
        let mut raw = vec![0u32; 4 * steps];
        self.d_t2_out.read(0, bytemuck::cast_slice_mut(&mut raw))?;
        let tokens = raw[0..steps].to_vec();
        let p1 = raw[steps..2 * steps].iter().map(|&u| f32::from_bits(u)).collect();
        let top2 = raw[2 * steps..3 * steps].to_vec();
        let p2 = raw[3 * steps..4 * steps].iter().map(|&u| f32::from_bits(u)).collect();
        Ok(DFlashProposal { tokens, p1, top2, p2 })
    }

    /// Snapshot per-layer FP16 KV rings (for multi-turn prefix caching).
    /// Uses device-to-device async copies (`~0.4 ms`) whenever `>= 512 MiB` headroom remains,
    /// avoiding ~250 ms pageable D2H stalls on unified memory (GB10) and discrete GPUs; falls
    /// back to host `Vec<u8>` on VRAM-tight cards.
    /// Serialize `[0..min(pos, ring_cap))` of every DFlash layer's K/V ring to host bytes (`serve --kv-snapshot`).
    pub fn export_kv_bytes(&self, stream: &Stream, pos: usize) -> Result<Vec<u8>> {
        let row_bytes = self.cfg.n_head_kv * self.cfg.head_dim * 2;
        let total: usize = self
            .layers
            .iter()
            .map(|lyr| pos.min(lyr.ring_cap) * row_bytes * 2)
            .sum();
        let mut out = vec![0u8; total];
        let mut off = 0usize;
        for lyr in &self.layers {
            let bytes = pos.min(lyr.ring_cap) * row_bytes;
            if bytes > 0 {
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(out[off..].as_mut_ptr(), lyr.k_ring.ptr(), bytes, stream)?;
                    crate::runtime::copy_dtoh_raw_async(
                        out[off + bytes..].as_mut_ptr(),
                        lyr.v_ring.ptr(),
                        bytes,
                        stream,
                    )?;
                }
                off += bytes * 2;
            }
        }
        stream.synchronize()?;
        Ok(out)
    }

    /// Restore serialized DFlash K/V ring bytes produced by [`Self::export_kv_bytes`].
    pub fn import_kv_bytes(&mut self, stream: &Stream, pos: usize, data: &[u8]) -> Result<()> {
        let row_bytes = self.cfg.n_head_kv * self.cfg.head_dim * 2;
        let expected: usize = self
            .layers
            .iter()
            .map(|lyr| pos.min(lyr.ring_cap) * row_bytes * 2)
            .sum();
        ensure!(
            data.len() == expected,
            "DFlash KV snapshot size mismatch ({} vs expected {expected})",
            data.len()
        );
        let mut off = 0usize;
        for lyr in &self.layers {
            let bytes = pos.min(lyr.ring_cap) * row_bytes;
            if bytes > 0 {
                unsafe {
                    crate::runtime::copy_htod_raw_async(lyr.k_ring.ptr(), data[off..].as_ptr(), bytes, stream)?;
                    crate::runtime::copy_htod_raw_async(
                        lyr.v_ring.ptr(),
                        data[off + bytes..].as_ptr(),
                        bytes,
                        stream,
                    )?;
                }
                off += bytes * 2;
            }
        }
        stream.synchronize()?;
        self.committed_len = pos;
        Ok(())
    }

    pub fn snapshot_kv(&self, stream: &Stream, pos: usize) -> Result<DFlashKvSnapshot> {
        let row_bytes = self.cfg.n_head_kv * self.cfg.head_dim * 2;
        let total_bytes: usize = self
            .layers
            .iter()
            .map(|lyr| pos.min(lyr.ring_cap) * row_bytes * 2)
            .sum();
        let ctx = stream.context();
        let avail = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let use_device = total_bytes > 0 && avail >= total_bytes.saturating_add(512usize << 20);

        let mut layers = Vec::with_capacity(self.layers.len());
        if use_device {
            for lyr in &self.layers {
                let n_rows = pos.min(lyr.ring_cap);
                let bytes = n_rows * row_bytes;
                if bytes > 0 {
                    let kb = DeviceBuffer::alloc(ctx, bytes)?;
                    let vb = DeviceBuffer::alloc(ctx, bytes)?;
                    copy_dtod_async(kb.ptr(), lyr.k_ring.ptr(), bytes, stream)?;
                    copy_dtod_async(vb.ptr(), lyr.v_ring.ptr(), bytes, stream)?;
                    layers.push((DFlashKvBuf::Device(kb), DFlashKvBuf::Device(vb)));
                } else {
                    layers.push((DFlashKvBuf::Host(Vec::new()), DFlashKvBuf::Host(Vec::new())));
                }
            }
            stream.synchronize()?;
        } else {
            stream.synchronize()?;
            for lyr in &self.layers {
                let n_rows = pos.min(lyr.ring_cap);
                let bytes = n_rows * row_bytes;
                let mut kb = vec![0u8; bytes];
                let mut vb = vec![0u8; bytes];
                if bytes > 0 {
                    lyr.k_ring.read(0, &mut kb)?;
                    lyr.v_ring.read(0, &mut vb)?;
                }
                layers.push((DFlashKvBuf::Host(kb), DFlashKvBuf::Host(vb)));
            }
        }
        Ok(DFlashKvSnapshot { pos, layers })
    }

    /// Restore per-layer FP16 KV rings from a saved prefix snapshot.
    pub fn restore_kv(&mut self, stream: &Stream, snap: &DFlashKvSnapshot) -> Result<()> {
        for (lyr, (kb, vb)) in self.layers.iter().zip(&snap.layers) {
            match (kb, vb) {
                (DFlashKvBuf::Device(kd), DFlashKvBuf::Device(vd)) => {
                    copy_dtod_async(lyr.k_ring.ptr(), kd.ptr(), kd.len(), stream)?;
                    copy_dtod_async(lyr.v_ring.ptr(), vd.ptr(), vd.len(), stream)?;
                }
                (DFlashKvBuf::Host(kh), DFlashKvBuf::Host(vh)) => {
                    if !kh.is_empty() {
                        lyr.k_ring.write_async(0, kh, stream)?;
                        lyr.v_ring.write_async(0, vh, stream)?;
                    }
                }
                _ => unreachable!("mismatched DFlashKvBuf storage"),
            }
        }
        self.committed_len = snap.pos;
        Ok(())
    }

    /// Copy `count` rows of `d_taps` from `src_row` to `dst_row` (used for branch compaction if needed).
    pub fn copy_taps_async(&self, stream: &Stream, dst_row: usize, src_row: usize, count: usize) -> Result<()> {
        let row_bytes = self.cfg.target_layers.len() * self.cfg.n_embd * 2;
        copy_dtod_async(
            self.d_taps.ptr() + (dst_row * row_bytes) as u64,
            self.d_taps.ptr() + (src_row * row_bytes) as u64,
            count * row_bytes,
            stream,
        )
    }
}

#[cfg(test)]
mod scale_tests {
    use super::read_scalar_scale;
    use gguf::Gguf;
    use anyhow::Result;
    use std::path::Path;

    fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
    fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
    fn put_str(v: &mut Vec<u8>, s: &str) { put_u64(v, s.len() as u64); v.extend_from_slice(s.as_bytes()); }

    /// Minimal GGUF v3 (no KV) holding the named F32 `[1]` tensors.
    fn write_f32_gguf(path: &Path, names: &[&str], value: f32) -> Result<()> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        put_u32(&mut hdr, 3);
        put_u64(&mut hdr, names.len() as u64);
        put_u64(&mut hdr, 0);
        // GGUF aligns every tensor's data offset to 32 bytes.
        let mut data = Vec::new();
        for n in names {
            put_str(&mut hdr, n);
            put_u32(&mut hdr, 1);
            put_u64(&mut hdr, 1);
            put_u32(&mut hdr, 0); // F32
            put_u64(&mut hdr, data.len() as u64);
            data.extend_from_slice(&value.to_le_bytes());
            data.resize(data.len().next_multiple_of(32), 0);
        }
        hdr.resize(hdr.len().next_multiple_of(32), 0); // the data section starts 32-byte aligned
        let mut all = hdr;
        all.extend_from_slice(&data);
        std::fs::write(path, all)?;
        Ok(())
    }

    #[test]
    fn nvfp4_tensor_scale_is_read_from_the_stem_named_sibling() -> Result<()> {
        let dir = tempfile::tempdir()?;
        // The NVFP4 GGUF convention (`unsloth` / `meta-models` DFlash-2 exports): `blk.0.attn_q.weight`
        // and `fc.weight` carry `blk.0.attn_q.scale` and `fc.scale`.
        let stem = dir.path().join("stem.gguf");
        write_f32_gguf(&stem, &["blk.0.attn_q.weight", "blk.0.attn_q.scale", "fc.weight", "fc.scale", "output.weight"], 2.3106e-4)?;
        let g = Gguf::open(&stem)?;
        assert_eq!(read_scalar_scale(&g, "blk.0.attn_q.weight"), Some(2.3106e-4));
        assert_eq!(read_scalar_scale(&g, "fc.weight"), Some(2.3106e-4));
        assert_eq!(read_scalar_scale(&g, "output.weight"), None, "a weight without a sibling scale has none");
        // A `{name}.scale` tensor (the name this function used to build) is still honoured when present.
        let legacy = dir.path().join("legacy.gguf");
        write_f32_gguf(&legacy, &["blk.0.attn_q.weight", "blk.0.attn_q.weight.scale"], 7.5e-5)?;
        let g = Gguf::open(&legacy)?;
        assert_eq!(read_scalar_scale(&g, "blk.0.attn_q.weight"), Some(7.5e-5));
        // Neither sibling: no scale (weights load unscaled, as K-quants expect).
        let bare = dir.path().join("bare.gguf");
        write_f32_gguf(&bare, &["blk.0.attn_k.weight"], 1.0)?;
        let g = Gguf::open(&bare)?;
        assert_eq!(read_scalar_scale(&g, "blk.0.attn_k.weight"), None);
        Ok(())
    }
}
