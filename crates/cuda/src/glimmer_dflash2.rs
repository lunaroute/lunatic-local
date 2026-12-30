//! Native zero-`cuBLAS` CUDA Non-Causal Block-16 `DFlash-2` Speculative Drafter for Meta Muse Glimmer 1.5 (`muse-glimmer`):
//!
//! - Loads `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` (or `Q4_K`/`Q8_0`/`BF16` DFlash-2 GGUF) via `.qsc`
//! - 5 non-causal (`dflash.attention.causal = false`) GQA-4 (`32Q / 8KV × hd 128`) SWA-2048 layers with 2-tap grouped (`16`-channel) dynamic causal convolutions
//! - Automatic load-time fusion of shared-`.scale` `[attn_q ; attn_k ; attn_v]`, `[attn_k ; attn_v]`, and `[ffn_gate ; ffn_up]`
//! - `49,152`-row GPU `.qsc` shortlist (`45,056` static BPE/code/ASCII prior + `4,096` dynamic `DtoD` ring from target `w_output`)
//! - Parallel 32-chunk Top-16 + 1-CTA 256-thread rank-256 bilinear Markov path walk (`selector_predecessor` + `selector_successor`)
//! - Pre-captured CUDA Graphs for `commit_taps(1..=16)` and `propose_block(8 | 16)` + contiguous `40.0 MiB` K+V ring buffer for instant `PrefixSlot` snapshots.

use crate::params::{GlimmerDf2Args, GlimmerElemArgs, QscQuantXArgs};
use crate::qsc_cuda::{pdl_cfg, stream_bytes_per_block, QscLinear};
use crate::runner::{env_flag, try_capture_graph};
use crate::runtime::{copy_dtod_async, copy_uva_async, Context, DeviceBuffer, GraphExec, Kernels, MemBuffer, Sm, Stream};
use crate::weights::upload_f32s;
use anyhow::{ensure, Context as _, Result};
use gguf::Gguf;
use half::bf16;
use quant::{dequant_row, pack_f32_to_q8_0_row, Canonical};
use sidecar::Sidecar;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

const DF2_MAX_BLOCK: usize = 16;
const DF2_MAX_TREE_NODES: usize = 64;
const DF2_TOPK_CHUNKS: usize = 32;
const DF2_DEFAULT_SHORTLIST: usize = 49_152;
const DF2_DYNAMIC_RING: usize = 4_096;
const DF2_KV_PAGE_SIZE: usize = 256;
const DF2_MAX_SLOTS: usize = 64;
const DF2_MAX_BATCH_M: usize = 512;

#[derive(Debug, Clone)]
pub struct GlimmerDFlash2Config {
    pub n_layer: usize,
    pub h: usize,
    pub inter: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub logit_scale: f32,
    pub final_logit_softcapping: f32,
    pub sliding_window: usize,
    pub causal: bool,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
}

impl GlimmerDFlash2Config {
    pub fn is_dflash2_gguf(g: &Gguf) -> bool {
        g.meta.get_str("general.architecture") == Some("dflash")
            && g.tensors.iter().any(|t| t.name == "selector_hidden.weight")
    }

    pub fn from_gguf(g: &Gguf, target_vocab: usize) -> Result<Self> {
        Self::from_gguf_with_target(g, None, target_vocab)
    }

    pub fn from_gguf_with_target(dg: &Gguf, _g_tgt: Option<&Gguf>, target_vocab: usize) -> Result<Self> {
        ensure!(
            Self::is_dflash2_gguf(dg),
            "{} is not a DFlash-2 GGUF (expected general.architecture=dflash + selector_hidden.weight)",
            dg.path.display()
        );
        let m = &dg.meta;
        let req = |k: &str| -> Result<u32> {
            m.get_u32(&format!("dflash.{k}"))
                .with_context(|| format!("missing dflash.{k}"))
        };
        let n_layer = req("block_count")? as usize;
        let h = req("embedding_length")? as usize;
        let inter = req("feed_forward_length")? as usize;
        let nh = req("attention.head_count")? as usize;
        let nkv = req("attention.head_count_kv")? as usize;
        let hd = req("attention.key_length")? as usize;
        let rope_base = m.get_f32("dflash.rope.freq_base").unwrap_or(500_000.0);
        let rms_eps = m.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let block_size = m.get_u32("dflash.block_size").unwrap_or(16) as usize;
        let conv_kernel = m.get_u32("dflash.conv_kernel_size").unwrap_or(2) as usize;
        let conv_group_size = m.get_u32("dflash.conv_group_size").unwrap_or(16) as usize;
        let selector_rank = m.get_u32("dflash.selector_rank").unwrap_or(256) as usize;
        let selector_top_k = m.get_u32("dflash.selector_top_k").unwrap_or(16) as usize;
        // `DFlash2DraftModel` (`model_type = "qwen3"`) folds its ~0.2x scale into `draft_norm` so unary
        // `lm_head(draft_norm(x))` logits match `selector_predecessor · selector_successor` without
        // inheriting `target.logit_scale` (`0.196116`) or `target.final_logit_softcapping` (`20.0`).
        let logit_scale = std::env::var("LUNATIC_DF2_LOGIT_SCALE")
            .ok()
            .and_then(|s| s.parse().ok())
            .or_else(|| m.get_f32("dflash.logit_scale"))
            .unwrap_or(1.0);
        let final_logit_softcapping = std::env::var("LUNATIC_DF2_SOFTCAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .or_else(|| m.get_f32("dflash.final_logit_softcapping"))
            .unwrap_or(0.0);
        let sliding_window = m.get_u32("dflash.attention.sliding_window").unwrap_or(2048) as usize;
        let causal = m.get_bool("dflash.attention.causal").unwrap_or(false);
        let target_layers: Vec<usize> = m
            .get_u32_array("dflash.target_layers")
            .context("missing dflash.target_layers")?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        ensure!(
            !target_layers.is_empty() && (2..=DF2_MAX_BLOCK).contains(&block_size),
            "invalid DFlash-2 block_size={block_size} or empty target_layers"
        );
        ensure!(
            conv_kernel == 2 && conv_group_size > 0 && h % conv_group_size == 0 && h % 32 == 0 && hd == 128,
            "unsupported DFlash-2 geometry: h={h} hd={hd} conv_kernel={conv_kernel} conv_group={conv_group_size}"
        );
        ensure!(
            selector_rank == 256 && (1..=16).contains(&selector_top_k),
            "unsupported DFlash-2 selector_rank={selector_rank} top_k={selector_top_k}"
        );
        let mask_token_id = m
            .get_u32("tokenizer.ggml.mask_token_id")
            .or_else(|| m.get_u32("dflash.mask_token_id"))
            .unwrap_or(201_818)
            .min(target_vocab.saturating_sub(1) as u32);

        Ok(Self {
            n_layer,
            h,
            inter,
            nh,
            nkv,
            hd,
            rope_base,
            rms_eps,
            block_size,
            conv_kernel,
            conv_group_size,
            selector_rank,
            selector_top_k,
            logit_scale,
            final_logit_softcapping,
            sliding_window,
            causal,
            target_layers,
            mask_token_id,
        })
    }

    pub fn dyn_dim(&self) -> usize {
        2 * self.conv_kernel * (self.h / self.conv_group_size)
    }
}

/// Auto-discover a sibling or `dflash/` / `MTP/` Glimmer `DFlash-2` GGUF next to `model_path`.
pub fn discover_glimmer_dflash2(model_path: &Path, explicit_draft: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit_draft {
        if p.is_file() {
            if let Ok(dg) = Gguf::open(p) {
                if GlimmerDFlash2Config::is_dflash2_gguf(&dg) {
                    return Some(p.to_path_buf());
                }
            }
        }
        return None;
    }
    if let Ok(ov) = std::env::var("LUNATIC_GLIMMER_DFLASH").or_else(|_| std::env::var("LUNATIC_QWEN4_DFLASH")) {
        if !ov.is_empty() {
            let p = PathBuf::from(ov);
            if p.is_file() {
                if let Ok(dg) = Gguf::open(&p) {
                    if GlimmerDFlash2Config::is_dflash2_gguf(&dg) {
                        return Some(p);
                    }
                }
            }
        }
    }
    let dir = model_path.parent()?;
    let mut dirs = vec![dir.to_path_buf(), dir.join("dflash"), dir.join("MTP")];
    if let Some(parent) = dir.parent() {
        dirs.push(parent.join("dflash"));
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
                        .is_some_and(|n| !n.starts_with(".lunatic-") && n.to_ascii_lowercase().contains("dflash"))
            })
            .collect();
        cands.sort();
        for c in cands {
            if let Ok(dg) = Gguf::open(&c) {
                if GlimmerDFlash2Config::is_dflash2_gguf(&dg) {
                    return Some(c);
                }
            }
        }
    }
    None
}

fn gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn read_opt_scale(g: &Gguf, weight_name: &str) -> Result<Option<f32>> {
    let Some(prefix) = weight_name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let sname = format!("{prefix}.scale");
    if let Some(t) = g.tensors.iter().find(|t| t.name == sname) {
        let bytes = g.tensor_bytes(&t.name)?;
        if bytes.len() >= 4 {
            return Ok(Some(f32::from_le_bytes(bytes[0..4].try_into().unwrap())));
        }
    }
    Ok(None)
}

fn upload_small_proj_fast(
    ctx: &Context,
    sm: Sm,
    fc_canon: Canonical,
    dg: &Gguf,
    dsc: &Sidecar,
    name: &str,
) -> Result<QscLinear> {
    let sc_opt = read_opt_scale(dg, name)?;
    let e = dsc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
    let cols = e.dims[0] as usize;
    let rows = e.rows as usize;
    let sm_count = ctx.device().sm_count().unwrap_or(82).max(1) as u32;
    let compact_bw = sm == Sm::Sm121a || (sm == Sm::Sm120a && sm_count <= 84);
    let quant_trunk = !matches!(fc_canon, Canonical::Bf16 | Canonical::F16 | Canonical::F32);
    let want_q8 = ((compact_bw && fc_canon == Canonical::Nvfp4)
        || (env_flag("LUNATIC_DF2_Q8_CONV") && quant_trunk))
        && !env_flag("LUNATIC_DF2_BF16_CONV");
    if want_q8 && matches!(e.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32) && (cols & 63) == 0 {
        let src_rb = (cols / e.canonical.block_elems() as usize) * e.canonical.block_bytes() as usize;
        let src = dsc.codes(e);
        ensure!(
            src.len() >= rows * src_rb,
            "{name}: truncated .qsc codes stream ({} < {})",
            src.len(),
            rows * src_rb
        );
        let n_b32 = cols / 32;
        let mut codes = Vec::with_capacity(rows * cols);
        let mut params = Vec::with_capacity(rows * n_b32 * 2);
        let mut frow = vec![0.0f32; cols];
        let mut qbuf = vec![0u8; n_b32 * 34];
        for r in 0..rows {
            dequant_row(e.canonical, &src[r * src_rb..(r + 1) * src_rb], &mut frow);
            pack_f32_to_q8_0_row(&frow, &mut qbuf);
            for blk in qbuf.chunks_exact(34) {
                params.extend_from_slice(&blk[0..2]);
                codes.extend_from_slice(&blk[2..34]);
            }
        }
        dsc.advise_dontneed(e);
        return QscLinear::from_host_streams(ctx, Canonical::Q8, &codes, &params, rows, cols, sc_opt);
    }
    if want_q8 && e.canonical == Canonical::Q8 && (cols & 63) == 0 {
        return QscLinear::upload_full(ctx, dsc, name, sc_opt, true);
    }
    let lin = QscLinear::upload_full(ctx, dsc, name, sc_opt, true)?;
    if matches!(lin.canonical, Canonical::Nvfp4 | Canonical::Bf16) || lin.rows > 2048 || (lin.cols & 31) != 0 {
        return Ok(lin);
    }
    let bf_bytes = gguf_2d_bf16_bytes(dg, name)?;
    QscLinear::from_host_streams(ctx, Canonical::Bf16, &bf_bytes, &[], lin.rows, lin.cols, sc_opt)
}

fn lin_needs_q8_acts(w: &QscLinear, kernels: &Kernels, m: usize) -> bool {
    if matches!(w.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
        false
    } else if w.nvfp4_rep_sm120 {
        QscLinear::nvfp4_rep_needs_q8_for(kernels, m)
    } else if m >= 128 && kernels.sm.has_nvfp4_hw() && w.mxfp8_q8_sm120.is_some() && !env_flag("LUNATIC_NO_DF2_MXFP8") {
        false
    } else {
        true
    }
}

fn gguf_2d_bf16_bytes(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    ensure!(
        t.dims.len() >= 2 && t.dims[2..].iter().all(|&d| d == 1),
        "{name}: expected 2D tensor, got {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    if canon == Canonical::Bf16 {
        return Ok(g.tensor_bytes(name)?.to_vec());
    }
    let src_rb = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let src = g.tensor_bytes(name)?;
    let mut out = vec![0u8; rows * cols * 2];
    let mut frow = vec![0.0f32; cols];
    for r in 0..rows {
        dequant_row(canon, &src[r * src_rb..(r + 1) * src_rb], &mut frow);
        for (c, &v) in frow.iter().enumerate() {
            let b = bf16::from_f32(v).to_bits().to_le_bytes();
            out[(r * cols + c) * 2] = b[0];
            out[(r * cols + c) * 2 + 1] = b[1];
        }
    }
    Ok(out)
}

enum Df2Qkv {
    Fused {
        w_qkv: QscLinear,
        w_kv_commit: QscLinear,
    },
    Split {
        w_q: QscLinear,
        w_k: QscLinear,
        w_v: QscLinear,
    },
}

enum Df2FfnGu {
    Fused(QscLinear),
    Split {
        w_gate: QscLinear,
        w_up: QscLinear,
    },
}

struct Df2Layer {
    attn_norm: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    qk_norms: DeviceBuffer,
    k_norm: DeviceBuffer,
    attn_conv_base: DeviceBuffer,
    w_attn_conv_proj: QscLinear,
    w_qkv: Df2Qkv,
    w_o: QscLinear,
    ffn_conv_base: DeviceBuffer,
    w_ffn_conv_proj: QscLinear,
    w_ffn_gu: Df2FfnGu,
    w_ffn_down: QscLinear,
    k_ring_off: u64,
    v_ring_off: u64,
}

impl Df2Layer {
    fn allocated_bytes(&self) -> usize {
        let qkv_b = match &self.w_qkv {
            Df2Qkv::Fused { w_qkv, w_kv_commit } => w_qkv.device_bytes() + w_kv_commit.device_bytes(),
            Df2Qkv::Split { w_q, w_k, w_v } => w_q.device_bytes() + w_k.device_bytes() + w_v.device_bytes(),
        };
        let gu_b = match &self.w_ffn_gu {
            Df2FfnGu::Fused(w) => w.device_bytes(),
            Df2FfnGu::Split { w_gate, w_up } => w_gate.device_bytes() + w_up.device_bytes(),
        };
        self.attn_norm.len()
            + self.ffn_norm.len()
            + self.qk_norms.len()
            + self.k_norm.len()
            + self.attn_conv_base.len()
            + self.w_attn_conv_proj.device_bytes()
            + qkv_b
            + self.w_o.device_bytes()
            + self.ffn_conv_base.len()
            + self.w_ffn_conv_proj.device_bytes()
            + gu_b
            + self.w_ffn_down.device_bytes()
    }
}

struct Df2QscShortlist {
    w_short: QscLinear,
    d_sl_ids: DeviceBuffer,
    codes_row_bytes: usize,
    params_row_bytes: usize,
    static_set: HashSet<u32>,
    dyn_map: HashMap<u32, usize>,
    dyn_ring: Vec<u32>,
    dyn_cursor: usize,
    static_len: usize,
    total_len: usize,
}

impl Df2QscShortlist {
    fn allocated_bytes(&self) -> usize {
        self.w_short.device_bytes() + self.d_sl_ids.len()
    }

    fn try_build(
        ctx: &Context,
        stream: &Stream,
        g_tgt: &Gguf,
        target_w_out: &QscLinear,
        pred_bf16: &[u8],
        succ_bf16: &[u8],
        rank: usize,
    ) -> Result<Option<Self>> {
        // On `>= 30 GiB` GPUs / UMA (including 128 GB integrated GB10 `Sm121a`), use `81,920` rows
        // (`77,824` static + `4,096` dynamic ring), else `49,152`.
        let (_, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let default_sl = if total_vram >= 30 * (1usize << 30) {
            81_920
        } else {
            DF2_DEFAULT_SHORTLIST
        };
        let req_sl: usize = std::env::var("LUNATIC_DFLASH2_VOCAB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_sl);
        let vocab = target_w_out.rows;
        if req_sl == 0 || req_sl + 1024 >= vocab || target_w_out.q6kp_lo2_off != 0 || target_w_out.q4kp_lo2_off != 0 {
            return Ok(None);
        }
        let be = target_w_out.canonical.block_elems() as usize;
        if target_w_out.cols % be != 0 {
            return Ok(None);
        }
        let (cpb, ppb) = stream_bytes_per_block(target_w_out.canonical);
        let bpr = target_w_out.cols / be;
        let codes_row_bytes = bpr * cpb;
        let params_row_bytes = bpr * ppb;

        let total_len = (req_sl & !63usize).min(vocab);
        let dyn_len = DF2_DYNAMIC_RING.min(total_len / 8);
        let static_len = total_len - dyn_len;

        let mut pinned: HashSet<u32> = HashSet::with_capacity(static_len);
        let mut full_ids: Vec<u32> = Vec::with_capacity(total_len);
        let mut push_id = |id: u32, cap: usize| {
            if (id as usize) < vocab && full_ids.len() < cap && pinned.insert(id) {
                full_ids.push(id);
            }
        };
        for id in (vocab.saturating_sub(2048) as u32)..(vocab as u32) {
            push_id(id, static_len);
        }
        for id in 0..4096u32.min(vocab as u32) {
            push_id(id, static_len);
        }

        let mut ascii_mask = vec![false; vocab];
        if let Some(tok_strs) = g_tgt.meta.get_str_array("tokenizer.ggml.tokens") {
            for (tid, s) in tok_strs.iter().enumerate().take(vocab) {
                ascii_mask[tid] = !s.is_empty()
                    && s.chars().all(|c| {
                        let u = c as u32;
                        u < 128 || u == 0x0120 || u == 0x010A || u == 0x0109 || u == 0x010D
                    });
            }
        }

        let mut scored: Vec<(f32, u32)> = Vec::with_capacity(vocab.saturating_sub(full_ids.len()));
        for v in 0..vocab {
            let vu = v as u32;
            if pinned.contains(&vu) {
                continue;
            }
            let p_row = &pred_bf16[v * rank * 2..(v + 1) * rank * 2];
            let s_row = &succ_bf16[v * rank * 2..(v + 1) * rank * 2];
            let mut ss = 0.0f32;
            for d in (0..rank).step_by(4) {
                let pv = bf16::from_le_bytes([p_row[d * 2], p_row[d * 2 + 1]]).to_f32();
                let sv = bf16::from_le_bytes([s_row[d * 2], s_row[d * 2 + 1]]).to_f32();
                ss += pv * pv + sv * sv;
            }
            let mut bonus = if v < 40_000 { 1.35f32 } else if v < 100_000 { 1.15f32 } else { 1.0f32 };
            if ascii_mask[v] {
                bonus *= 2.25;
            }
            scored.push((ss.sqrt() * bonus, vu));
        }
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, id) in &scored {
            if full_ids.len() >= total_len {
                break;
            }
            full_ids.push(id);
        }
        while full_ids.len() < total_len {
            full_ids.push(0);
        }

        let static_set: HashSet<u32> = full_ids[..static_len].iter().copied().collect();
        let dyn_ring = full_ids[static_len..].to_vec();
        let dyn_map: HashMap<u32, usize> = dyn_ring
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, static_len + i))
            .collect();

        let sl_codes = DeviceBuffer::alloc(ctx, (total_len * codes_row_bytes).max(16))?;
        let sl_params = if params_row_bytes > 0 {
            Some(DeviceBuffer::alloc(ctx, (total_len * params_row_bytes).max(16))?)
        } else {
            None
        };
        let tensor_scale = if let Some(ref ts) = target_w_out.tensor_scale {
            let mut sc_b = [0u8; 4];
            ts.read(0, &mut sc_b)?;
            let d = DeviceBuffer::alloc(ctx, 4)?;
            d.write(0, &sc_b)?;
            Some(d)
        } else {
            None
        };

        for (dst_r, &src_id) in full_ids.iter().enumerate() {
            let sr = src_id as usize;
            copy_dtod_async(
                sl_codes.ptr() + (dst_r * codes_row_bytes) as u64,
                target_w_out.codes.ptr() + (sr * codes_row_bytes) as u64,
                codes_row_bytes,
                stream,
            )?;
            if let (Some(dp), Some(sp)) = (&sl_params, &target_w_out.params) {
                copy_dtod_async(
                    dp.ptr() + (dst_r * params_row_bytes) as u64,
                    sp.ptr() + (sr * params_row_bytes) as u64,
                    params_row_bytes,
                    stream,
                )?;
            }
        }
        let d_sl_ids = DeviceBuffer::alloc(ctx, total_len * 4)?;
        let ids_i32: Vec<i32> = full_ids.iter().map(|&u| u as i32).collect();
        d_sl_ids.write_async(0, bytemuck::cast_slice(&ids_i32), stream)?;
        stream.synchronize()?;

        let w_short = QscLinear {
            codes: sl_codes,
            params: sl_params,
            tensor_scale,
            canonical: target_w_out.canonical,
            fmt: target_w_out.fmt,
            rows: total_len,
            cols: target_w_out.cols,
            q6kp_lo2_off: 0,
            q4kp_lo2_off: 0,
            nvfp4_rep_sm120: false,
            q8p_hi4: None,
            mxfp8_q8_sm120: None,
        };

        Ok(Some(Self {
            w_short,
            d_sl_ids,
            codes_row_bytes,
            params_row_bytes,
            static_set,
            dyn_map,
            dyn_ring,
            dyn_cursor: 0,
            static_len,
            total_len,
        }))
    }

    fn observe(&mut self, kernels: &Kernels, stream: &Stream, target_w_out: &QscLinear, toks: &[u32]) -> Result<()> {
        let dyn_len = self.dyn_ring.len();
        if dyn_len == 0 {
            return Ok(());
        }
        let vocab = target_w_out.rows;
        for &tok in toks {
            if (tok as usize) >= vocab || self.static_set.contains(&tok) || self.dyn_map.contains_key(&tok) {
                continue;
            }
            let slot_rel = self.dyn_cursor % dyn_len;
            self.dyn_cursor = (slot_rel + 1) % dyn_len;
            let dst_r = self.static_len + slot_rel;
            let old = self.dyn_ring[slot_rel];
            if self.dyn_map.get(&old) == Some(&dst_r) {
                self.dyn_map.remove(&old);
            }
            self.dyn_ring[slot_rel] = tok;
            self.dyn_map.insert(tok, dst_r);

            let sr = tok as usize;
            if self.w_short.nvfp4_rep_sm120 && target_w_out.nvfp4_rep_sm120 {
                self.w_short.copy_nvfp4_rep_row_from(kernels, stream, target_w_out, sr, dst_r)?;
            } else {
                copy_dtod_async(
                    self.w_short.codes.ptr() + (dst_r * self.codes_row_bytes) as u64,
                    target_w_out.codes.ptr() + (sr * self.codes_row_bytes) as u64,
                    self.codes_row_bytes,
                    stream,
                )?;
                if let (Some(dp), Some(sp)) = (&self.w_short.params, &target_w_out.params) {
                    copy_dtod_async(
                        dp.ptr() + (dst_r * self.params_row_bytes) as u64,
                        sp.ptr() + (sr * self.params_row_bytes) as u64,
                        self.params_row_bytes,
                        stream,
                    )?;
                }
            }
            let id_i32 = tok as i32;
            self.d_sl_ids.write_async(dst_r * 4, &id_i32.to_le_bytes(), stream)?;
        }
        Ok(())
    }
}

pub struct GlimmerDFlash2Cuda {
    pub cfg: GlimmerDFlash2Config,
    w_fc: QscLinear,
    enc_norm: DeviceBuffer,
    out_norm: DeviceBuffer,
    layers: Vec<Df2Layer>,
    w_sel_hidden: QscLinear,
    pred_book: MemBuffer,
    succ_book: MemBuffer,
    shortlist: Option<Df2QscShortlist>,

    // Contiguous `[2 * n_layer, win, nkv * hd]` FP16 K/V ring buffer (`40.0 MiB` on Glimmer 1.5)
    d_kv_rings: DeviceBuffer,
    kv_rings_bytes: usize,

    // Scratch buffers
    max_commit: usize,
    d_frame: DeviceBuffer,
    d_tap_q8: DeviceBuffer,
    d_tap_ds: DeviceBuffer,
    d_ctx_f32: DeviceBuffer,
    d_ctx_bf16: DeviceBuffer,
    d_ctx_q8: DeviceBuffer,
    d_ctx_ds: DeviceBuffer,
    d_ctx_kv: DeviceBuffer,
    d_ctx_v: DeviceBuffer,

    d_blk_h: DeviceBuffer,
    d_blk_xn_bf16: DeviceBuffer,
    d_blk_xn_q8: DeviceBuffer,
    d_blk_xn_ds: DeviceBuffer,
    d_blk_conv_bf16: DeviceBuffer,
    d_blk_conv_q8: DeviceBuffer,
    d_blk_conv_ds: DeviceBuffer,
    d_blk_dyn: DeviceBuffer,
    d_blk_qkv: DeviceBuffer,
    d_blk_k: DeviceBuffer,
    d_blk_v: DeviceBuffer,
    d_blk_q_out: DeviceBuffer,
    d_blk_k_noise: DeviceBuffer,
    d_blk_v_noise: DeviceBuffer,
    d_blk_attn_bf16: DeviceBuffer,
    d_blk_attn_q8: DeviceBuffer,
    d_blk_attn_ds: DeviceBuffer,
    d_blk_sub_out: DeviceBuffer,
    d_blk_ffn_gu: DeviceBuffer,
    d_blk_ffn_up: DeviceBuffer,
    d_blk_ffn_bf16: DeviceBuffer,
    d_blk_ffn_q8: DeviceBuffer,
    d_blk_ffn_ds: DeviceBuffer,

    d_mask_embed: DeviceBuffer,
    mask_embed_ready: bool,
    d_sel_h: DeviceBuffer,
    d_logits: DeviceBuffer,
    d_part_vals: DeviceBuffer,
    d_part_ids: DeviceBuffer,
    d_top_vals: DeviceBuffer,
    d_top_ids: DeviceBuffer,
    d_trans: DeviceBuffer,
    d_tree_frame: DeviceBuffer,
    d_out_block: DeviceBuffer,
    d_tree_parents: DeviceBuffer,
    d_splitk: DeviceBuffer,
    max_batch_rows: usize,
    mslot: Option<GlimmerDf2MultiSlotPool>,

    fixed_taps_ptr: u64,
    commit_warmed: [bool; DF2_MAX_BLOCK + 1],
    commit_graphs: [Option<GraphExec>; DF2_MAX_BLOCK + 1],
    viterbi_captured_mode: Option<(bool, u32, u8)>,
    propose8_warmed: bool,
    propose16_warmed: bool,
    propose16_tree_warmed: bool,
    propose32_tree_warmed: bool,
    propose64_tree_warmed: bool,
    propose8_graph: Option<GraphExec>,
    propose16_graph: Option<GraphExec>,
    propose16_tree_graph: Option<GraphExec>,
    propose32_tree_graph: Option<GraphExec>,
    propose64_tree_graph: Option<GraphExec>,
    tree16_graph_dst: Option<(u64, u64, u32, u8)>,
    tree32_graph_dst: Option<(u64, u64, u32, u8)>,
    tree64_graph_dst: Option<(u64, u64, u32, u8)>,
}

struct GlimmerDf2MultiSlotPool {
    n_slots: usize,
    max_pages_per_slot: usize,
    ring_cap: usize,
    total_pages: usize,
    page_bytes: usize,
    free_pages: Vec<i32>,
    slot_pages: Vec<Vec<i32>>,
    host_page_table: Vec<i32>,
    d_pages: DeviceBuffer,
    d_page_table: DeviceBuffer,
    d_commit_slots: DeviceBuffer,
    d_commit_pos: DeviceBuffer,
    d_gather_rows: DeviceBuffer,
    d_tap_gather_bf16: DeviceBuffer,
    d_batch_slots: DeviceBuffer,
    d_batch_pos: DeviceBuffer,
    d_batch_anchors: DeviceBuffer,
}

impl GlimmerDf2MultiSlotPool {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        ctx: &Context,
        stream: &Stream,
        cfg: &GlimmerDFlash2Config,
        n_slots: usize,
        slot_ctx_cap: usize,
        max_commit: usize,
        max_batch_rows: usize,
        eff_rem_budget: Option<usize>,
    ) -> Result<Self> {
        ensure!(
            (2..=DF2_MAX_SLOTS).contains(&n_slots),
            "GlimmerDf2MultiSlotPool requires 2..={DF2_MAX_SLOTS} slots (got {n_slots})"
        );
        let max_pages_per_slot = if cfg.sliding_window > 0 {
            cfg.sliding_window.div_ceil(DF2_KV_PAGE_SIZE) + 1
        } else {
            slot_ctx_cap.div_ceil(DF2_KV_PAGE_SIZE).max(1)
        };
        let ring_cap = max_pages_per_slot * DF2_KV_PAGE_SIZE;
        let page_bytes = cfg.n_layer * 2 * DF2_KV_PAGE_SIZE * cfg.nkv * cfg.hd * 2;
        let max_useful_pages = (n_slots * max_pages_per_slot).max(1);
        const GIB: usize = 1 << 30;
        let total_pages = if let Some(p) = std::env::var("LUNATIC_DF2_POOL_PAGES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&p| p > 0)
        {
            p
        } else if page_bytes == 0 {
            max_useful_pages
        } else {
            let budget_bytes = if let Some(rem) = eff_rem_budget {
                rem.saturating_sub(4 * GIB).min(8 * GIB)
            } else {
                let (free_now, _) = ctx.mem_info().unwrap_or((0, 0));
                free_now.saturating_sub(2 * GIB).min(8 * GIB)
            };
            let min_pages = n_slots.min(max_useful_pages).max(1);
            (budget_bytes / page_bytes).clamp(min_pages, max_useful_pages)
        };

        let d_pages = DeviceBuffer::alloc(ctx, (total_pages * page_bytes).max(64))?;
        d_pages.zero()?;
        let pt_len = n_slots * max_pages_per_slot;
        let host_page_table = vec![-1i32; pt_len];
        let d_page_table = DeviceBuffer::alloc(ctx, (pt_len * 4).max(64))?;
        d_page_table.write_async(0, bytemuck::cast_slice(&host_page_table), stream)?;
        let tap_cols = cfg.target_layers.len() * cfg.h;
        let d_commit_slots = DeviceBuffer::alloc(ctx, (max_commit * 4).max(64))?;
        let d_commit_pos = DeviceBuffer::alloc(ctx, (max_commit * 4).max(64))?;
        let d_gather_rows = DeviceBuffer::alloc(ctx, (max_commit * 4).max(64))?;
        let d_tap_gather_bf16 = DeviceBuffer::alloc(ctx, (max_batch_rows * tap_cols * 2).max(64))?;
        let d_batch_slots = DeviceBuffer::alloc(ctx, (n_slots * 4).max(64))?;
        let d_batch_pos = DeviceBuffer::alloc(ctx, (n_slots * 4).max(64))?;
        let d_batch_anchors = DeviceBuffer::alloc(ctx, (n_slots * 4).max(64))?;
        stream.synchronize()?;

        let free_pages: Vec<i32> = (0..total_pages as i32).rev().collect();
        Ok(Self {
            n_slots,
            max_pages_per_slot,
            ring_cap,
            total_pages,
            page_bytes,
            free_pages,
            slot_pages: vec![Vec::new(); n_slots],
            host_page_table,
            d_pages,
            d_page_table,
            d_commit_slots,
            d_commit_pos,
            d_gather_rows,
            d_tap_gather_bf16,
            d_batch_slots,
            d_batch_pos,
            d_batch_anchors,
        })
    }

    fn allocated_bytes(&self) -> usize {
        self.d_pages.len()
            + self.d_page_table.len()
            + self.d_commit_slots.len()
            + self.d_commit_pos.len()
            + self.d_gather_rows.len()
            + self.d_tap_gather_bf16.len()
            + self.d_batch_slots.len()
            + self.d_batch_pos.len()
            + self.d_batch_anchors.len()
    }

    fn free_slot_pages_host(&mut self, slot: usize) -> bool {
        let pages = &mut self.slot_pages[slot];
        if pages.is_empty() {
            return false;
        }
        let mp = self.max_pages_per_slot;
        let base = slot * mp;
        for (_, phys) in pages.drain(..).enumerate() {
            self.free_pages.push(phys);
        }
        for entry in &mut self.host_page_table[base..base + mp] {
            *entry = -1;
        }
        debug_assert_eq!(
            self.free_pages.len() + self.slot_pages.iter().map(Vec::len).sum::<usize>(),
            self.total_pages
        );
        true
    }
}

impl GlimmerDFlash2Cuda {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        dg: &Gguf,
        dsc: &Sidecar,
        g_tgt: &Gguf,
        ctx: &Context,
        stream: &Stream,
        target_w_out: &QscLinear,
        max_commit: usize,
        fixed_taps_ptr: u64,
        eff_free_budget: Option<usize>,
    ) -> Result<Self> {
        Self::open_with_slots(
            dg,
            dsc,
            g_tgt,
            ctx,
            stream,
            target_w_out,
            max_commit,
            fixed_taps_ptr,
            eff_free_budget,
            1,
            8192,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_slots(
        dg: &Gguf,
        dsc: &Sidecar,
        g_tgt: &Gguf,
        ctx: &Context,
        stream: &Stream,
        target_w_out: &QscLinear,
        max_commit: usize,
        fixed_taps_ptr: u64,
        eff_free_budget: Option<usize>,
        n_slots: usize,
        slot_ctx_cap: usize,
    ) -> Result<Self> {
        let vocab = target_w_out.rows;
        let cfg = GlimmerDFlash2Config::from_gguf_with_target(dg, Some(g_tgt), vocab)?;
        let h = cfg.h;
        let inter = cfg.inter;
        let nh = cfg.nh;
        let nkv = cfg.nkv;
        let hd = cfg.hd;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let n_taps = cfg.target_layers.len();
        let dyn_dim = cfg.dyn_dim();
        let win = cfg.sliding_window;
        let rank = cfg.selector_rank;

        let fc_sc = read_opt_scale(dg, "fc.weight")?;
        let w_fc = QscLinear::upload_full(ctx, dsc, "fc.weight", fc_sc, true)?;
        ensure!(w_fc.rows == h && w_fc.cols == n_taps * h, "DFlash-2 fc.weight shape [{}, {}] != [{h}, {}]", w_fc.rows, w_fc.cols, n_taps * h);
        let sm = ctx.device().sm()?;
        let fc_canon = w_fc.canonical;
        let enc_norm = upload_f32s(ctx, &gguf_f32(dg, "enc.output_norm.weight")?)?;
        let out_norm = upload_f32s(ctx, &gguf_f32(dg, "output_norm.weight")?)?;

        let layer_ring_bytes = win * kv_dim * 2; // FP16
        let kv_rings_bytes = (2 * cfg.n_layer * layer_ring_bytes).max(64);
        let d_kv_rings = DeviceBuffer::alloc(ctx, kv_rings_bytes)?;
        d_kv_rings.zero()?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let attn_norm = upload_f32s(ctx, &gguf_f32(dg, &p("attn_norm.weight"))?)?;
            let ffn_norm = upload_f32s(ctx, &gguf_f32(dg, &p("ffn_norm.weight"))?)?;
            let qn = gguf_f32(dg, &p("attn_q_norm.weight"))?;
            let kn = gguf_f32(dg, &p("attn_k_norm.weight"))?;
            let mut qkn = qn;
            qkn.extend_from_slice(&kn);
            let qk_norms = upload_f32s(ctx, &qkn)?;
            let k_norm = upload_f32s(ctx, &kn)?;
            let attn_conv_base = upload_f32s(ctx, &gguf_f32(dg, &p("attn_conv_base"))?)?;
            let acp_name = p("attn_conv_proj.weight");
            let w_attn_conv_proj = upload_small_proj_fast(ctx, sm, fc_canon, dg, dsc, &acp_name)?;
            ensure!(w_attn_conv_proj.rows == dyn_dim && w_attn_conv_proj.cols == h, "{acp_name} dims mismatch");

            let q_name = p("attn_q.weight");
            let k_name = p("attn_k.weight");
            let v_name = p("attn_v.weight");
            let o_name = p("attn_output.weight");
            let q_sc = read_opt_scale(dg, &q_name)?;
            let k_sc = read_opt_scale(dg, &k_name)?;
            let v_sc = read_opt_scale(dg, &v_name)?;
            let o_sc = read_opt_scale(dg, &o_name)?;

            let w_qkv = if q_sc == k_sc && q_sc == v_sc && !env_flag("GLIMMER_NO_MERGE") {
                let qkv_parts = [
                    (q_name.as_str(), 0usize, q_dim),
                    (k_name.as_str(), 0usize, kv_dim),
                    (v_name.as_str(), 0usize, kv_dim),
                ];
                let kv_parts = [(k_name.as_str(), 0usize, kv_dim), (v_name.as_str(), 0usize, kv_dim)];
                match (
                    QscLinear::upload_merged_rows(ctx, dsc, &qkv_parts, h, q_sc, false)?,
                    QscLinear::upload_merged_rows(ctx, dsc, &kv_parts, h, k_sc, true)?,
                ) {
                    (Some(w_qkv), Some(w_kv_commit)) => Df2Qkv::Fused { w_qkv, w_kv_commit },
                    _ => Df2Qkv::Split {
                        w_q: QscLinear::upload_full(ctx, dsc, &q_name, q_sc, true)?,
                        w_k: QscLinear::upload_full(ctx, dsc, &k_name, k_sc, true)?,
                        w_v: QscLinear::upload_full(ctx, dsc, &v_name, v_sc, true)?,
                    },
                }
            } else {
                Df2Qkv::Split {
                    w_q: QscLinear::upload_full(ctx, dsc, &q_name, q_sc, true)?,
                    w_k: QscLinear::upload_full(ctx, dsc, &k_name, k_sc, true)?,
                    w_v: QscLinear::upload_full(ctx, dsc, &v_name, v_sc, true)?,
                }
            };
            let w_o = QscLinear::upload_full(ctx, dsc, &o_name, o_sc, true)?;

            let ffn_conv_base = upload_f32s(ctx, &gguf_f32(dg, &p("ffn_conv_base"))?)?;
            let fcp_name = p("ffn_conv_proj.weight");
            let w_ffn_conv_proj = upload_small_proj_fast(ctx, sm, fc_canon, dg, dsc, &fcp_name)?;
            let fg_name = p("ffn_gate.weight");
            let fu_name = p("ffn_up.weight");
            let fd_name = p("ffn_down.weight");
            let fg_sc = read_opt_scale(dg, &fg_name)?;
            let fu_sc = read_opt_scale(dg, &fu_name)?;
            let fd_sc = read_opt_scale(dg, &fd_name)?;

            let w_ffn_gu = if fg_sc == fu_sc && !env_flag("GLIMMER_NO_MERGE") {
                let parts = [(fg_name.as_str(), 0usize, inter), (fu_name.as_str(), 0usize, inter)];
                if let Some(fused) = QscLinear::upload_merged_rows(ctx, dsc, &parts, h, fg_sc, true)? {
                    Df2FfnGu::Fused(fused)
                } else {
                    Df2FfnGu::Split {
                        w_gate: QscLinear::upload_full(ctx, dsc, &fg_name, fg_sc, true)?,
                        w_up: QscLinear::upload_full(ctx, dsc, &fu_name, fu_sc, true)?,
                    }
                }
            } else {
                Df2FfnGu::Split {
                    w_gate: QscLinear::upload_full(ctx, dsc, &fg_name, fg_sc, true)?,
                    w_up: QscLinear::upload_full(ctx, dsc, &fu_name, fu_sc, true)?,
                }
            };
            let w_ffn_down = QscLinear::upload_full(ctx, dsc, &fd_name, fd_sc, true)?;

            layers.push(Df2Layer {
                attn_norm,
                ffn_norm,
                qk_norms,
                k_norm,
                attn_conv_base,
                w_attn_conv_proj,
                w_qkv,
                w_o,
                ffn_conv_base,
                w_ffn_conv_proj,
                w_ffn_gu,
                w_ffn_down,
                k_ring_off: ((2 * l) * layer_ring_bytes) as u64,
                v_ring_off: ((2 * l + 1) * layer_ring_bytes) as u64,
            });
        }

        let w_sel_hidden = upload_small_proj_fast(ctx, sm, fc_canon, dg, dsc, "selector_hidden.weight")?;
        let pred_bytes = gguf_2d_bf16_bytes(dg, "selector_predecessor.weight")?;
        let succ_bytes = gguf_2d_bf16_bytes(dg, "selector_successor.weight")?;
        ensure!(
            pred_bytes.len() >= vocab * rank * 2 && succ_bytes.len() >= vocab * rank * 2,
            "DFlash-2 codebook rows {} < target vocab {vocab}",
            pred_bytes.len() / (rank * 2)
        );

        let shortlist = Df2QscShortlist::try_build(ctx, stream, g_tgt, target_w_out, &pred_bytes, &succ_bytes, rank)?;
        let sl_len = shortlist.as_ref().map_or(vocab, |s| s.total_len);

        let used_before_cb = w_fc.device_bytes()
            + enc_norm.len()
            + out_norm.len()
            + d_kv_rings.len()
            + w_sel_hidden.device_bytes()
            + layers.iter().map(Df2Layer::allocated_bytes).sum::<usize>()
            + shortlist.as_ref().map_or(0, Df2QscShortlist::allocated_bytes);
        let free_cb = eff_free_budget.map_or_else(
            || ctx.mem_info().map(|(f, _)| f).unwrap_or(0),
            |b| b.saturating_sub(used_before_cb),
        );
        let (pred_book, succ_book) = if free_cb > 1_200_000_000 && !env_flag("Q4_HOST_CODEBOOKS") {
            let pb = DeviceBuffer::alloc(ctx, pred_bytes.len())?;
            pb.write(0, &pred_bytes)?;
            let sb = DeviceBuffer::alloc(ctx, succ_bytes.len())?;
            sb.write(0, &succ_bytes)?;
            (MemBuffer::Device(pb), MemBuffer::Device(sb))
        } else {
            (
                MemBuffer::upload_host_mapped_or_device(ctx, &pred_bytes)?,
                MemBuffer::upload_host_mapped_or_device(ctx, &succ_bytes)?,
            )
        };

        dg.advise_dontneed();
        dsc.advise_dontneed_all();

        let bs = if n_slots >= 2 {
            (n_slots * DF2_MAX_BLOCK).min(DF2_MAX_BATCH_M).max(DF2_MAX_BLOCK)
        } else {
            DF2_MAX_BLOCK
        };
        let mc = max_commit.max(bs);
        let max_steps = if n_slots >= 2 { bs } else { bs - 1 };
        let tap_cols = n_taps * h;
        let row_cap_sk = mc.max(bs);
        let max_in_sk = tap_cols.max(inter).max(h);
        let tc_attn_bytes = bs * 6 * (nh * 128 * 4 + nh * 8);
        let splitk_bytes = (row_cap_sk.next_multiple_of(8) * max_in_sk * 2
            + row_cap_sk * h * 4 * 4
            + 4 * 1024 * 1024)
            .max(tc_attn_bytes)
            .max(16 * 1024 * 1024);

        let d_frame = DeviceBuffer::alloc(ctx, 64)?;
        let d_tap_q8 = DeviceBuffer::alloc(ctx, (mc * tap_cols).max(64))?;
        let d_tap_ds = DeviceBuffer::alloc(ctx, (mc * (tap_cols / 16) * 8).max(64))?;
        let d_ctx_f32 = DeviceBuffer::alloc(ctx, (mc * h * 4).max(64))?;
        let d_ctx_bf16 = DeviceBuffer::alloc(ctx, (mc * h * 2).max(64))?;
        let d_ctx_q8 = DeviceBuffer::alloc(ctx, (mc * h).max(64))?;
        let d_ctx_ds = DeviceBuffer::alloc(ctx, (mc * (h / 16) * 8).max(64))?;
        let d_ctx_kv = DeviceBuffer::alloc(ctx, (mc * 2 * kv_dim * 4).max(64))?;
        let d_ctx_v = DeviceBuffer::alloc(ctx, (mc * kv_dim * 4).max(64))?;

        let d_blk_h = DeviceBuffer::alloc(ctx, (bs * h * 4).max(64))?;
        let d_blk_xn_bf16 = DeviceBuffer::alloc(ctx, (bs * h * 2).max(64))?;
        let d_blk_xn_q8 = DeviceBuffer::alloc(ctx, (bs * h).max(64))?;
        let d_blk_xn_ds = DeviceBuffer::alloc(ctx, (bs * (h / 16) * 8).max(64))?;
        let d_blk_conv_bf16 = DeviceBuffer::alloc(ctx, (bs * h * 2).max(64))?;
        let d_blk_conv_q8 = DeviceBuffer::alloc(ctx, (bs * h).max(64))?;
        let d_blk_conv_ds = DeviceBuffer::alloc(ctx, (bs * (h / 16) * 8).max(64))?;
        let d_blk_dyn = DeviceBuffer::alloc(ctx, (bs * dyn_dim * 4).max(64))?;
        let d_blk_qkv = DeviceBuffer::alloc(ctx, (bs * (q_dim + 2 * kv_dim) * 4).max(64))?;
        let d_blk_k = DeviceBuffer::alloc(ctx, (bs * kv_dim * 4).max(64))?;
        let d_blk_v = DeviceBuffer::alloc(ctx, (bs * kv_dim * 4).max(64))?;
        let d_blk_q_out = DeviceBuffer::alloc(ctx, (bs * q_dim * 4).max(64))?;
        let d_blk_k_noise = DeviceBuffer::alloc(ctx, (bs * kv_dim * 2).max(64))?;
        let d_blk_v_noise = DeviceBuffer::alloc(ctx, (bs * kv_dim * 2).max(64))?;
        let d_blk_attn_bf16 = DeviceBuffer::alloc(ctx, (bs * q_dim * 2).max(64))?;
        let d_blk_attn_q8 = DeviceBuffer::alloc(ctx, (bs * q_dim).max(64))?;
        let d_blk_attn_ds = DeviceBuffer::alloc(ctx, (bs * (q_dim / 16) * 8).max(64))?;
        let d_blk_sub_out = DeviceBuffer::alloc(ctx, (bs * h * 4).max(64))?;
        let d_blk_ffn_gu = DeviceBuffer::alloc(ctx, (bs * 2 * inter * 4).max(64))?;
        let d_blk_ffn_up = DeviceBuffer::alloc(ctx, (bs * inter * 4).max(64))?;
        let d_blk_ffn_bf16 = DeviceBuffer::alloc(ctx, (bs * inter * 2).max(64))?;
        let d_blk_ffn_q8 = DeviceBuffer::alloc(ctx, (bs * inter).max(64))?;
        let d_blk_ffn_ds = DeviceBuffer::alloc(ctx, (bs * (inter / 16) * 8).max(64))?;

        let d_mask_embed = DeviceBuffer::alloc(ctx, (h * 2).max(16))?;
        let d_sel_h = DeviceBuffer::alloc(ctx, (max_steps * rank * 4).max(64))?;
        let d_logits = DeviceBuffer::alloc(ctx, (max_steps * sl_len * 4).max(64))?;
        let d_part_vals = DeviceBuffer::alloc(ctx, (max_steps * DF2_TOPK_CHUNKS * 16 * 4).max(64))?;
        let d_part_ids = DeviceBuffer::alloc(ctx, (max_steps * DF2_TOPK_CHUNKS * 16 * 4).max(64))?;
        let d_top_vals = DeviceBuffer::alloc(ctx, (max_steps * 16 * 4).max(64))?;
        let d_top_ids = DeviceBuffer::alloc(ctx, (max_steps * 16 * 4).max(64))?;
        let d_trans = DeviceBuffer::alloc(ctx, (n_slots.max(1) * 16 * 1024).max(16 * 1024))?;
        let d_tree_frame = DeviceBuffer::alloc(ctx, 1024)?;
        let tree_out_rows = (bs * 2).max(DF2_MAX_TREE_NODES);
        let d_out_block = DeviceBuffer::alloc(ctx, tree_out_rows * 4)?;
        let d_tree_parents = DeviceBuffer::alloc(ctx, tree_out_rows * 4)?;
        let d_splitk = DeviceBuffer::alloc(ctx, splitk_bytes)?;

        let mslot = if n_slots >= 2 {
            let base_used = w_fc.device_bytes()
                + enc_norm.len()
                + out_norm.len()
                + layers.iter().map(Df2Layer::allocated_bytes).sum::<usize>()
                + w_sel_hidden.device_bytes()
                + pred_book.len()
                + succ_book.len()
                + shortlist.as_ref().map_or(0, Df2QscShortlist::allocated_bytes)
                + d_kv_rings.len()
                + d_logits.len()
                + d_splitk.len();
            let rem = eff_free_budget.map(|b| b.saturating_sub(base_used));
            Some(GlimmerDf2MultiSlotPool::allocate(
                ctx,
                stream,
                &cfg,
                n_slots,
                slot_ctx_cap,
                mc,
                bs,
                rem,
            )?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            w_fc,
            enc_norm,
            out_norm,
            layers,
            w_sel_hidden,
            pred_book,
            succ_book,
            shortlist,
            d_kv_rings,
            kv_rings_bytes,
            max_commit: mc,
            d_frame,
            d_tap_q8,
            d_tap_ds,
            d_ctx_f32,
            d_ctx_bf16,
            d_ctx_q8,
            d_ctx_ds,
            d_ctx_kv,
            d_ctx_v,
            d_blk_h,
            d_blk_xn_bf16,
            d_blk_xn_q8,
            d_blk_xn_ds,
            d_blk_conv_bf16,
            d_blk_conv_q8,
            d_blk_conv_ds,
            d_blk_dyn,
            d_blk_qkv,
            d_blk_k,
            d_blk_v,
            d_blk_q_out,
            d_blk_k_noise,
            d_blk_v_noise,
            d_blk_attn_bf16,
            d_blk_attn_q8,
            d_blk_attn_ds,
            d_blk_sub_out,
            d_blk_ffn_gu,
            d_blk_ffn_up,
            d_blk_ffn_bf16,
            d_blk_ffn_q8,
            d_blk_ffn_ds,
            d_mask_embed,
            mask_embed_ready: false,
            d_sel_h,
            d_logits,
            d_part_vals,
            d_part_ids,
            d_top_vals,
            d_top_ids,
            d_trans,
            d_tree_frame,
            d_out_block,
            d_tree_parents,
            d_splitk,
            max_batch_rows: bs,
            mslot,

            fixed_taps_ptr,
            commit_warmed: [false; DF2_MAX_BLOCK + 1],
            commit_graphs: std::array::from_fn(|_| None),
            viterbi_captured_mode: None,
            propose8_warmed: false,
            propose16_warmed: false,
            propose16_tree_warmed: false,
            propose32_tree_warmed: false,
            propose64_tree_warmed: false,
            propose8_graph: None,
            propose16_graph: None,
            propose16_tree_graph: None,
            propose32_tree_graph: None,
            propose64_tree_graph: None,
            tree16_graph_dst: None,
            tree32_graph_dst: None,
            tree64_graph_dst: None,
        })
    }

    pub fn kv_rings_bytes(&self) -> usize {
        self.kv_rings_bytes
    }

    pub fn shortlist_len(&self) -> Option<usize> {
        self.shortlist.as_ref().map(|s| s.total_len)
    }

    pub fn conv_proj_canonical(&self) -> Canonical {
        self.layers
            .first()
            .map_or(self.w_sel_hidden.canonical, |l| l.w_attn_conv_proj.canonical)
    }

    fn allow_w4a4_head(kernels: &Kernels) -> bool {
        // Keep `W4A4` shortlist head on `Sm121a` (LPDDR5x); discrete `Sm120a` GDDR7 sees only 0.02 ms
        // difference vs `W4A16` while `W4A16` preserves higher draft acceptance (+14.6% on 2x RTX 5070 Ti).
        (kernels.sm == Sm::Sm121a || env_flag("LUNATIC_DF2_HEAD_W4A4")) && !env_flag("LUNATIC_DF2_HEAD_W4A16")
    }

    fn propose_mode_flags(kernels: &Kernels) -> u8 {
        u8::from(Self::allow_w4a4_head(kernels))
            | (u8::from(env_flag("LUNATIC_NO_FUSED_NVFP4_QUANT")) << 1)
    }

    pub fn allocated_bytes(&self) -> usize {
        self.w_fc.device_bytes()
            + self.enc_norm.len()
            + self.out_norm.len()
            + self.layers.iter().map(Df2Layer::allocated_bytes).sum::<usize>()
            + self.w_sel_hidden.device_bytes()
            + self.pred_book.len()
            + self.succ_book.len()
            + self.shortlist.as_ref().map_or(0, Df2QscShortlist::allocated_bytes)
            + self.d_kv_rings.len()
            + self.d_frame.len()
            + self.d_tap_q8.len()
            + self.d_tap_ds.len()
            + self.d_ctx_f32.len()
            + self.d_ctx_bf16.len()
            + self.d_ctx_q8.len()
            + self.d_ctx_ds.len()
            + self.d_ctx_kv.len()
            + self.d_ctx_v.len()
            + self.d_blk_h.len()
            + self.d_blk_xn_bf16.len()
            + self.d_blk_xn_q8.len()
            + self.d_blk_xn_ds.len()
            + self.d_blk_conv_bf16.len()
            + self.d_blk_conv_q8.len()
            + self.d_blk_conv_ds.len()
            + self.d_blk_dyn.len()
            + self.d_blk_qkv.len()
            + self.d_blk_k.len()
            + self.d_blk_v.len()
            + self.d_blk_q_out.len()
            + self.d_blk_k_noise.len()
            + self.d_blk_v_noise.len()
            + self.d_blk_attn_bf16.len()
            + self.d_blk_attn_q8.len()
            + self.d_blk_attn_ds.len()
            + self.d_blk_sub_out.len()
            + self.d_blk_ffn_gu.len()
            + self.d_blk_ffn_up.len()
            + self.d_blk_ffn_bf16.len()
            + self.d_blk_ffn_q8.len()
            + self.d_blk_ffn_ds.len()
            + self.d_mask_embed.len()
            + self.d_sel_h.len()
            + self.d_logits.len()
            + self.d_part_vals.len()
            + self.d_part_ids.len()
            + self.d_top_vals.len()
            + self.d_top_ids.len()
            + self.d_trans.len()
            + self.d_tree_frame.len()
            + self.d_out_block.len()
            + self.d_tree_parents.len()
            + self.d_splitk.len()
            + self.mslot.as_ref().map_or(0, GlimmerDf2MultiSlotPool::allocated_bytes)
    }

    pub fn has_mslot_pool(&self) -> bool {
        self.mslot.is_some()
    }

    pub fn max_batch_rows(&self) -> usize {
        self.max_batch_rows
    }

    pub fn max_tree_batch_rows(&self) -> usize {
        self.d_out_block.len() / 4
    }

    pub fn free_mslot_kv_pages(&self) -> Option<(usize, usize)> {
        self.mslot.as_ref().map(|m| (m.free_pages.len(), m.total_pages))
    }

    pub fn reset_seq_slot(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        let Some(ref mut ms) = self.mslot else {
            ensure!(slot == 0, "DFlash-2 slot {slot} >= num_slots 1");
            return self.reset(stream);
        };
        ensure!(slot < ms.n_slots, "DFlash-2 slot {slot} >= num_slots {}", ms.n_slots);
        if ms.free_slot_pages_host(slot) {
            let mp = ms.max_pages_per_slot;
            let slice = &ms.host_page_table[slot * mp..(slot + 1) * mp];
            ms.d_page_table
                .write_async(slot * mp * 4, bytemuck::cast_slice(slice), stream)?;
        }
        Ok(())
    }

    pub fn clone_seq_slot(&mut self, dst_slot: usize, src_slot: usize, stream: &Stream) -> Result<()> {
        let Some(ref mut ms) = self.mslot else {
            return Ok(());
        };
        ensure!(
            dst_slot < ms.n_slots && src_slot < ms.n_slots,
            "clone_seq_slot invalid slots dst={dst_slot} src={src_slot} n_slots={}",
            ms.n_slots
        );
        if dst_slot == src_slot {
            return Ok(());
        }
        ms.free_slot_pages_host(dst_slot);
        let mp = ms.max_pages_per_slot;
        let src_lps: Vec<(usize, i32)> = (0..mp)
            .filter_map(|lp| {
                let p = ms.host_page_table[src_slot * mp + lp];
                (p >= 0).then_some((lp, p))
            })
            .collect();
        ensure!(
            src_lps.len() <= ms.free_pages.len(),
            "GlimmerDFlash2 draft KV page pool exhausted on clone_seq_slot: need {}, free={}/{}",
            src_lps.len(),
            ms.free_pages.len(),
            ms.total_pages
        );
        let dst_base = dst_slot * mp;
        for (lp, src_phys) in src_lps {
            let dst_phys = ms.free_pages.pop().expect("prechecked free_pages");
            ms.slot_pages[dst_slot].push(dst_phys);
            ms.host_page_table[dst_base + lp] = dst_phys;
            if ms.page_bytes > 0 {
                copy_dtod_async(
                    ms.d_pages.ptr() + (dst_phys as usize * ms.page_bytes) as u64,
                    ms.d_pages.ptr() + (src_phys as usize * ms.page_bytes) as u64,
                    ms.page_bytes,
                    stream,
                )?;
            }
        }
        let slice = &ms.host_page_table[dst_base..dst_base + mp];
        ms.d_page_table
            .write_async(dst_base * 4, bytemuck::cast_slice(slice), stream)?;
        Ok(())
    }

    pub fn needed_mslot_pages_for_windows(
        &self,
        slot_ids: &[usize],
        positions: &[usize],
        w: usize,
    ) -> usize {
        if w == 0 {
            return 0;
        }
        let Some(ref ms) = self.mslot else {
            return 0;
        };
        let mp = ms.max_pages_per_slot;
        if mp == 0 {
            return 0;
        }
        let ring_cap = ms.ring_cap;
        let mut seen_slot = [false; DF2_MAX_SLOTS];
        let mut dup_seen: Vec<(usize, usize)> = Vec::new();
        let mut has_dup_slot = false;
        for &sl in slot_ids.iter().take(positions.len()) {
            if sl < ms.n_slots {
                if seen_slot[sl] {
                    has_dup_slot = true;
                    break;
                }
                seen_slot[sl] = true;
            }
        }
        let mut needed = 0usize;
        for (&sl, &pos) in slot_ids.iter().zip(positions.iter()) {
            if sl >= ms.n_slots {
                continue;
            }
            let base = sl * mp;
            let first_page = pos >> 8;
            let last_page = pos.saturating_add(w - 1) >> 8;
            let span = (last_page - first_page + 1).min(if ring_cap > 0 { mp } else { usize::MAX });
            for k in 0..span {
                let p = (first_page + k) << 8;
                let lp = if ring_cap > 0 { (p % ring_cap) >> 8 } else { p >> 8 };
                if lp < mp && ms.host_page_table[base + lp] < 0 {
                    if has_dup_slot {
                        if !dup_seen.contains(&(sl, lp)) {
                            dup_seen.push((sl, lp));
                            needed += 1;
                        }
                    } else {
                        needed += 1;
                    }
                }
            }
        }
        needed
    }

    pub fn ensure_mslot_pages_for_rows(
        &mut self,
        row_slots: &[usize],
        row_positions: &[usize],
        stream: &Stream,
    ) -> Result<()> {
        ensure!(
            row_slots.len() == row_positions.len(),
            "DFlash-2 ensure_mslot_pages_for_rows length mismatch"
        );
        let Some(ref mut ms) = self.mslot else {
            anyhow::bail!("GlimmerDFlash2Cuda multi-slot pool not initialized");
        };
        let mp = ms.max_pages_per_slot;
        let ring_cap = ms.ring_cap;
        let mut want_lps: Vec<Vec<usize>> = vec![Vec::new(); ms.n_slots];
        for (&sl, &pos) in row_slots.iter().zip(row_positions.iter()) {
            ensure!(sl < ms.n_slots, "DFlash-2 slot {sl} >= n_slots {}", ms.n_slots);
            let lp = if ring_cap > 0 { (pos % ring_cap) >> 8 } else { pos >> 8 };
            if ms.host_page_table[sl * mp + lp] < 0 && !want_lps[sl].contains(&lp) {
                want_lps[sl].push(lp);
            }
        }
        let total_add: usize = want_lps.iter().map(Vec::len).sum();
        if total_add == 0 {
            return Ok(());
        }
        ensure!(
            total_add <= ms.free_pages.len(),
            "GlimmerDFlash2 draft KV page pool exhausted: need {total_add}, free={}/{}",
            ms.free_pages.len(),
            ms.total_pages
        );
        for (sl, lps) in want_lps.into_iter().enumerate() {
            if lps.is_empty() {
                continue;
            }
            let base = sl * mp;
            for lp in lps {
                let phys = ms.free_pages.pop().expect("prechecked free_pages");
                ms.slot_pages[sl].push(phys);
                ms.host_page_table[base + lp] = phys;
            }
            let slice = &ms.host_page_table[base..base + mp];
            ms.d_page_table
                .write_async(base * 4, bytemuck::cast_slice(slice), stream)?;
        }
        debug_assert_eq!(
            ms.free_pages.len() + ms.slot_pages.iter().map(Vec::len).sum::<usize>(),
            ms.total_pages
        );
        Ok(())
    }

    pub fn kv_rings_ptr(&self) -> u64 {
        self.d_kv_rings.ptr()
    }

    pub fn reset(&mut self, stream: &Stream) -> Result<()> {
        self.d_kv_rings.zero_async(stream)?;
        Ok(())
    }

    pub fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        self.w_fc.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        self.w_sel_hidden.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        self.w_sel_hidden.enable_mxfp8_q8_sm120(ctx, kernels, stream)?;
        if let Some(ref mut sl) = self.shortlist {
            sl.w_short.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        for lw in &mut self.layers {
            lw.w_attn_conv_proj.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            lw.w_attn_conv_proj.enable_mxfp8_q8_sm120(ctx, kernels, stream)?;
            match &mut lw.w_qkv {
                Df2Qkv::Fused { w_qkv, w_kv_commit } => {
                    w_qkv.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_kv_commit.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
                Df2Qkv::Split { w_q, w_k, w_v } => {
                    w_q.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_k.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_v.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
            }
            lw.w_o.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            lw.w_ffn_conv_proj.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            lw.w_ffn_conv_proj.enable_mxfp8_q8_sm120(ctx, kernels, stream)?;
            match &mut lw.w_ffn_gu {
                Df2FfnGu::Fused(w) => {
                    w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
                Df2FfnGu::Split { w_gate, w_up } => {
                    w_gate.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
            }
            lw.w_ffn_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        Ok(())
    }

    pub fn observe_tokens(&mut self, kernels: &Kernels, stream: &Stream, target_w_out: &QscLinear, toks: &[u32]) -> Result<()> {
        if let Some(ref mut sl) = self.shortlist {
            sl.observe(kernels, stream, target_w_out, toks)?;
        }
        Ok(())
    }

    fn launch_commit_body(&self, kernels: &Kernels, stream: &Stream, taps_bf16_ptr: u64, count: usize) -> Result<()> {
        let h = self.cfg.h;
        let nkv = self.cfg.nkv;
        let win = self.cfg.sliding_window;
        let tap_cols = self.cfg.target_layers.len() * h;
        let use_pdl = false;

        let need_q8 = !self.w_fc.nvfp4_rep_sm120
            || QscLinear::nvfp4_rep_needs_q8_for(kernels, count);
        if need_q8 {
            let mut qa = QscQuantXArgs {
                x_bf16: taps_bf16_ptr,
                x_q8: self.d_tap_q8.ptr(),
                x_ds: self.d_tap_ds.ptr(),
                rows: count as i32,
                cols: tap_cols as i32,
            };
            unsafe {
                kernels.launch(
                    "qsc_quant_x_q8_1_16",
                    &pdl_cfg([count as u32, 1, 1], [128, 1, 1], stream, use_pdl),
                    &mut qa,
                )?;
            }
        }

        let sk_scratch = Some((self.d_splitk.ptr(), self.d_splitk.len()));
        self.w_fc.launch_prequant_w4a4(
            kernels,
            stream,
            taps_bf16_ptr,
            if need_q8 { self.d_tap_q8.ptr() } else { 0 },
            if need_q8 { self.d_tap_ds.ptr() } else { 0 },
            self.d_ctx_f32.ptr(),
            count,
            1,
            0.0,
            0,
            true,
            sk_scratch,
        )?;

        let ctx_q8 = if need_q8 { self.d_ctx_q8.ptr() } else { 0 };
        let ctx_ds = if need_q8 { self.d_ctx_ds.ptr() } else { 0 };
        let mut na = GlimmerDf2Args {
            p0: self.d_ctx_f32.ptr(),
            p1: self.enc_norm.ptr(),
            p2: self.d_ctx_bf16.ptr(),
            p3: ctx_q8,
            p4: ctx_ds,
            i0: count as i32,
            i1: h as i32,
            f0: self.cfg.rms_eps,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "gl_df2_rmsnorm_q8",
                &pdl_cfg([count as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                &mut na,
            )?;
        }

        let rings_base = self.d_kv_rings.ptr();
        for lw in &self.layers {
            let fused_kv = match &lw.w_qkv {
                Df2Qkv::Fused { w_kv_commit, .. } => {
                    w_kv_commit.launch_prequant_w4a4(
                        kernels, stream, self.d_ctx_bf16.ptr(),
                        ctx_q8, ctx_ds,
                        self.d_ctx_kv.ptr(), count, 1, 0.0, 0, false, sk_scratch,
                    )?;
                    true
                }
                Df2Qkv::Split { w_k, w_v, .. } => {
                    w_k.launch_prequant_w4a4(
                        kernels, stream, self.d_ctx_bf16.ptr(),
                        ctx_q8, ctx_ds,
                        self.d_ctx_kv.ptr(), count, 1, 0.0, 0, false, sk_scratch,
                    )?;
                    w_v.launch_prequant_w4a4(
                        kernels, stream, self.d_ctx_bf16.ptr(),
                        ctx_q8, ctx_ds,
                        self.d_ctx_v.ptr(), count, 1, 0.0, 0, false, sk_scratch,
                    )?;
                    false
                }
            };

            let mut ca = GlimmerDf2Args {
                p0: self.d_ctx_kv.ptr(),
                p1: if fused_kv { 0 } else { self.d_ctx_v.ptr() },
                p2: lw.k_norm.ptr(),
                p3: rings_base + lw.k_ring_off,
                p4: rings_base + lw.v_ring_off,
                p5: self.d_frame.ptr(),
                i0: count as i32,
                i1: nkv as i32,
                i2: win as i32,
                i3: i32::from(fused_kv),
                f0: self.cfg.rms_eps,
                f1: self.cfg.rope_base,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_kv_commit",
                    &pdl_cfg([nkv as u32, count as u32, 1], [128, 1, 1], stream, use_pdl),
                    &mut ca,
                )?;
            }
        }
        Ok(())
    }

    pub fn commit_taps(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        taps_bf16_ptr: u64,
        count: usize,
        start_pos: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let tap_row_bytes = (self.cfg.target_layers.len() * self.cfg.h * 2) as u64;
        let mut cur = 0usize;
        while cur < count {
            let take = (count - cur).min(self.max_commit);
            let sub_ptr = taps_bf16_ptr + (cur as u64) * tap_row_bytes;
            let frame = [(start_pos + cur) as u32, 0u32, 0u32, 0u32];
            self.d_frame.write_async(0, bytemuck::cast_slice(&frame), stream)?;

            let can_graph = !env_flag("INK_NO_GRAPH") && take <= DF2_MAX_BLOCK && sub_ptr == self.fixed_taps_ptr;
            if can_graph {
                if let Some(exec) = &self.commit_graphs[take] {
                    exec.launch(stream)?;
                } else if !self.commit_warmed[take] {
                    self.launch_commit_body(kernels, stream, sub_ptr, take)?;
                    self.commit_warmed[take] = true;
                } else {
                    self.commit_graphs[take] = try_capture_graph(stream, || {
                        self.launch_commit_body(kernels, stream, sub_ptr, take)
                    })?;
                    if let Some(exec) = &self.commit_graphs[take] {
                        exec.launch(stream)?;
                    } else {
                        self.launch_commit_body(kernels, stream, sub_ptr, take)?;
                    }
                }
            } else {
                self.launch_commit_body(kernels, stream, sub_ptr, take)?;
            }
            cur += take;
        }
        Ok(())
    }

    fn launch_propose_body(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        block_m: usize,
        tree_nodes: Option<usize>,
    ) -> Result<()> {
        let h = self.cfg.h;
        let inter = self.cfg.inter;
        let nh = self.cfg.nh;
        let nkv = self.cfg.nkv;
        let hd = self.cfg.hd;
        let steps = block_m - 1;
        let gsz = self.cfg.conv_group_size as i32;
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let rings_base = self.d_kv_rings.ptr();
        let lm_is_rep = match &self.shortlist {
            Some(sl) => sl.w_short.nvfp4_rep_sm120,
            None => target_w_out.nvfp4_rep_sm120,
        };
        let need_q8 = !self.w_fc.nvfp4_rep_sm120
            || !lm_is_rep
            || QscLinear::nvfp4_rep_needs_q8_for(kernels, block_m);
        let conv_needs_q8 = lin_needs_q8_acts(&self.w_sel_hidden, kernels, steps)
            || self.layers.iter().any(|lw| {
                lin_needs_q8_acts(&lw.w_attn_conv_proj, kernels, block_m)
                    || lin_needs_q8_acts(&lw.w_ffn_conv_proj, kernels, block_m)
            });
        let xn_needs_q8 = need_q8 || conv_needs_q8;
        let xn_q8 = if xn_needs_q8 { self.d_blk_xn_q8.ptr() } else { 0 };
        let xn_ds = if xn_needs_q8 { self.d_blk_xn_ds.ptr() } else { 0 };
        let conv_q8 = if need_q8 { self.d_blk_conv_q8.ptr() } else { 0 };
        let conv_ds = if need_q8 { self.d_blk_conv_ds.ptr() } else { 0 };
        let attn_q8 = if need_q8 { self.d_blk_attn_q8.ptr() } else { 0 };
        let attn_ds = if need_q8 { self.d_blk_attn_ds.ptr() } else { 0 };
        let ffn_q8 = if need_q8 { self.d_blk_ffn_q8.ptr() } else { 0 };
        let ffn_ds = if need_q8 { self.d_blk_ffn_ds.ptr() } else { 0 };

        let use_pdl = false;
        // 1. Initialize block [0..block_m) + blk.0.attn_norm
        let mut ia = GlimmerDf2Args {
            p0: self.d_frame.ptr(),
            p1: target_embed.ptr(),
            p2: self.d_blk_h.ptr(),
            p3: self.layers[0].attn_norm.ptr(),
            p4: self.d_blk_xn_bf16.ptr(),
            p5: xn_q8,
            p6: xn_ds,
            i0: block_m as i32,
            i1: h as i32,
            i2: self.cfg.mask_token_id as i32,
            p7: self.d_mask_embed.ptr(),
            f0: self.cfg.rms_eps,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "gl_df2_init_block",
                &pdl_cfg([block_m as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                &mut ia,
            )?;
        }

        let sk_scratch = Some((self.d_splitk.ptr(), self.d_splitk.len()));
        let conv0_grid = [(h as u32).div_ceil(256), (block_m as u32).max(2), 1];
        let conv1_threads: u32 = if h >= 2048 && (h % 512 == 0) { 512 } else { 256 };
        let n_layer = self.layers.len();
        for (il, lw) in self.layers.iter().enumerate() {
            // 2a. Attention dynamic conv projection + side-0 2-tap conv -> conv_bf16/q8/ds
            lw.w_attn_conv_proj.launch_df2_q8_splitk(
                kernels,
                stream,
                self.d_blk_xn_bf16.ptr(),
                xn_q8,
                xn_ds,
                self.d_blk_dyn.ptr(),
                block_m,
                sk_scratch,
            )?;
            let mut c0 = GlimmerDf2Args {
                p0: self.d_blk_xn_bf16.ptr(),
                p1: self.d_blk_dyn.ptr(),
                p2: lw.attn_conv_base.ptr(),
                p5: self.d_blk_conv_bf16.ptr(),
                p6: conv_q8,
                p7: conv_ds,
                i0: block_m as i32,
                i1: h as i32,
                i2: 0,
                i3: gsz,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_dyn_conv2_q8",
                    &pdl_cfg(conv0_grid, [256, 1, 1], stream, use_pdl),
                    &mut c0,
                )?;
            }

            // 2b. Q/K/V projections + Q/K norm + RoPE + Non-causal Ring+Block attention -> attn_bf16/q8/ds
            let fused_qkv = match &lw.w_qkv {
                Df2Qkv::Fused { w_qkv, .. } => {
                    w_qkv.launch_prequant_w4a4(
                        kernels, stream, self.d_blk_conv_bf16.ptr(),
                        conv_q8, conv_ds,
                        self.d_blk_qkv.ptr(), block_m, 1, 0.0, 0, false, sk_scratch,
                    )?;
                    true
                }
                Df2Qkv::Split { w_q, w_k, w_v } => {
                    w_q.launch_prequant_w4a4(
                        kernels, stream, self.d_blk_conv_bf16.ptr(),
                        conv_q8, conv_ds,
                        self.d_blk_qkv.ptr(), block_m, 1, 0.0, 0, false, sk_scratch,
                    )?;
                    w_k.launch_prequant_w4a4(
                        kernels, stream, self.d_blk_conv_bf16.ptr(),
                        conv_q8, conv_ds,
                        self.d_blk_k.ptr(), block_m, 1, 0.0, 0, false, sk_scratch,
                    )?;
                    w_v.launch_prequant_w4a4(
                        kernels, stream, self.d_blk_conv_bf16.ptr(),
                        conv_q8, conv_ds,
                        self.d_blk_v.ptr(), block_m, 1, 0.0, 0, false, sk_scratch,
                    )?;
                    false
                }
            };

            let mut qp = GlimmerDf2Args {
                p0: self.d_blk_qkv.ptr(),
                p1: if fused_qkv { 0 } else { self.d_blk_k.ptr() },
                p2: if fused_qkv { 0 } else { self.d_blk_v.ptr() },
                p3: lw.qk_norms.ptr(),
                p4: self.d_blk_q_out.ptr(),
                p5: self.d_blk_k_noise.ptr(),
                p6: self.d_blk_v_noise.ptr(),
                p7: self.d_frame.ptr(),
                i0: block_m as i32,
                i1: nh as i32,
                i2: nkv as i32,
                i3: i32::from(fused_qkv),
                f0: self.cfg.rms_eps,
                f1: self.cfg.rope_base,
                ..Default::default()
            };
            let mut att = GlimmerDf2Args {
                p0: self.d_blk_q_out.ptr(),
                p1: rings_base + lw.k_ring_off,
                p2: rings_base + lw.v_ring_off,
                p3: self.d_blk_k_noise.ptr(),
                p4: self.d_blk_v_noise.ptr(),
                p5: self.d_blk_attn_bf16.ptr(),
                p6: attn_q8,
                p7: attn_ds,
                p8: self.d_frame.ptr(),
                i0: block_m as i32,
                i1: nh as i32,
                i2: nkv as i32,
                i3: self.cfg.sliding_window as i32,
                i4: i32::from(self.cfg.causal),
                f0: kq_scale,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_qkv_prep",
                    &pdl_cfg([(nh + nkv) as u32, block_m as u32, 1], [128, 1, 1], stream, use_pdl),
                    &mut qp,
                )?;
                let group = nh / nkv.max(1);
                let use_tc_attn = block_m * group <= 128 && hd == 128 && !env_flag("LUNATIC_NO_DF2_TC_ATTN");
                if use_tc_attn {
                    let df2_sk = if kernels.sm_count >= 128 {
                        ((kernels.sm_count as usize) / nkv.max(1)).clamp(20, 24)
                    } else {
                        ((kernels.sm_count as usize * 2) / nkv.max(1)).clamp(6, 24)
                    };
                    let part_o_ptr = self.d_splitk.ptr();
                    let part_o_bytes = (block_m * df2_sk * nh * 128 * 4) as u64;
                    let part_ml_ptr = part_o_ptr + part_o_bytes;
                    let mut tc_part = GlimmerDf2Args {
                        p0: self.d_blk_q_out.ptr(),
                        p1: rings_base + lw.k_ring_off,
                        p2: rings_base + lw.v_ring_off,
                        p3: self.d_blk_k_noise.ptr(),
                        p4: self.d_blk_v_noise.ptr(),
                        p5: part_o_ptr,
                        p6: part_ml_ptr,
                        p8: self.d_frame.ptr(),
                        i0: block_m as i32,
                        i1: nh as i32,
                        i2: nkv as i32,
                        i3: self.cfg.sliding_window as i32,
                        i4: i32::from(self.cfg.causal),
                        i5: df2_sk as i32,
                        f0: kq_scale,
                        ..Default::default()
                    };
                    let mut tc_red = GlimmerDf2Args {
                        p0: part_o_ptr,
                        p1: part_ml_ptr,
                        p5: self.d_blk_attn_bf16.ptr(),
                        p6: attn_q8,
                        p7: attn_ds,
                        p8: self.d_frame.ptr(),
                        i0: block_m as i32,
                        i1: nh as i32,
                        i3: self.cfg.sliding_window as i32,
                        i5: df2_sk as i32,
                        ..Default::default()
                    };
                    kernels.launch(
                        "gl_df2_attn_tc_part",
                        &pdl_cfg([1, nkv as u32, df2_sk as u32], [256, 1, 1], stream, use_pdl),
                        &mut tc_part,
                    )?;
                    kernels.launch(
                        "gl_df2_attn_reduce",
                        &pdl_cfg([nh as u32, block_m as u32, 1], [128, 1, 1], stream, use_pdl),
                        &mut tc_red,
                    )?;
                } else {
                    kernels.launch(
                        "gl_df2_attn_prep_noncausal",
                        &pdl_cfg([nkv as u32, block_m as u32, 1], [128, 1, 1], stream, use_pdl),
                        &mut att,
                    )?;
                }
            }

            // 2c. Attention output + side-1 dynamic conv + residual add + ffn_norm
            lw.w_o.launch_prequant_w4a4(
                kernels, stream, self.d_blk_attn_bf16.ptr(),
                attn_q8, attn_ds,
                self.d_blk_sub_out.ptr(), block_m, 1, 0.0, 0, false, sk_scratch,
            )?;
            let mut c1 = GlimmerDf2Args {
                p0: self.d_blk_sub_out.ptr(),
                p1: self.d_blk_dyn.ptr(),
                p2: lw.attn_conv_base.ptr(),
                p3: self.d_blk_h.ptr(),
                p4: lw.ffn_norm.ptr(),
                p5: self.d_blk_xn_bf16.ptr(),
                p6: xn_q8,
                p7: xn_ds,
                i0: block_m as i32,
                i1: h as i32,
                i2: 1,
                i3: gsz,
                f0: self.cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_dyn_conv2_q8",
                    &pdl_cfg([block_m as u32, 1, 1], [conv1_threads, 1, 1], stream, use_pdl),
                    &mut c1,
                )?;
            }

            // 3a. FFN dynamic conv projection + side-0 2-tap conv -> prequant NVFP4 (or conv_bf16/q8/ds)
            lw.w_ffn_conv_proj.launch_df2_q8_splitk(
                kernels,
                stream,
                self.d_blk_xn_bf16.ptr(),
                xn_q8,
                xn_ds,
                self.d_blk_dyn.ptr(),
                block_m,
                sk_scratch,
            )?;
            let prequant_gu = if !need_q8 {
                match &lw.w_ffn_gu {
                    Df2FfnGu::Fused(w) => w.nvfp4_w4a4_prequant_layout(kernels, block_m, sk_scratch),
                    Df2FfnGu::Split { w_gate, w_up } => w_gate
                        .nvfp4_w4a4_prequant_layout(kernels, block_m, sk_scratch)
                        .filter(|&l| w_up.nvfp4_w4a4_prequant_layout(kernels, block_m, sk_scratch) == Some(l)),
                }
            } else {
                None
            };
            if let Some((x_fp4_ptr, x_sf_ptr)) = prequant_gu {
                let m_pad8 = (block_m + 7) & !7;
                let n_b64_h = h / 64;
                let q_threads = if n_b64_h <= 128 {
                    128u32
                } else if n_b64_h <= 256 {
                    256u32
                } else {
                    320u32
                };
                let mut fc0_fp4 = GlimmerDf2Args {
                    p0: self.d_blk_xn_bf16.ptr(),
                    p1: self.d_blk_dyn.ptr(),
                    p2: lw.ffn_conv_base.ptr(),
                    p6: x_fp4_ptr,
                    p7: x_sf_ptr,
                    i0: block_m as i32,
                    i1: h as i32,
                    i2: 0,
                    i3: gsz,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "gl_df2_dyn_conv2_nvfp4_sm120",
                        &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                        &mut fc0_fp4,
                    )?;
                }
            } else {
                let mut fc0 = GlimmerDf2Args {
                    p0: self.d_blk_xn_bf16.ptr(),
                    p1: self.d_blk_dyn.ptr(),
                    p2: lw.ffn_conv_base.ptr(),
                    p5: self.d_blk_conv_bf16.ptr(),
                    p6: conv_q8,
                    p7: conv_ds,
                    i0: block_m as i32,
                    i1: h as i32,
                    i2: 0,
                    i3: gsz,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "gl_df2_dyn_conv2_q8",
                        &pdl_cfg(conv0_grid, [256, 1, 1], stream, use_pdl),
                        &mut fc0,
                    )?;
                }
            }

            // 3b. FFN Gate/Up + SwiGLU + Down
            let prequant_down = if !need_q8 {
                lw.w_ffn_down.nvfp4_w4a4_prequant_layout(kernels, block_m, sk_scratch)
            } else {
                None
            };
            let fused_gu_swiglu = prequant_down.is_some()
                && matches!(&lw.w_ffn_gu, Df2FfnGu::Fused(w)
                    if w.can_fused_gu_swiglu_bf16_sm121a(kernels, block_m, inter, sk_scratch));
            let gu_mode = if fused_gu_swiglu { 3 } else { 1 };
            let gu_x_bf16 = if prequant_gu.is_some() {
                u64::MAX
            } else {
                self.d_blk_conv_bf16.ptr()
            };
            let fused_gu = match &lw.w_ffn_gu {
                Df2FfnGu::Fused(w) => {
                    w.launch_prequant_w4a4(
                        kernels, stream, gu_x_bf16,
                        conv_q8, conv_ds,
                        self.d_blk_ffn_gu.ptr(), block_m, gu_mode, 0.0, 0, true, sk_scratch,
                    )?;
                    true
                }
                Df2FfnGu::Split { w_gate, w_up } => {
                    w_gate.launch_prequant_w4a4(
                        kernels, stream, gu_x_bf16,
                        conv_q8, conv_ds,
                        self.d_blk_ffn_gu.ptr(), block_m, 1, 0.0, 0, true, sk_scratch,
                    )?;
                    w_up.launch_prequant_w4a4(
                        kernels, stream, gu_x_bf16,
                        conv_q8, conv_ds,
                        self.d_blk_ffn_up.ptr(), block_m, 1, 0.0, 0, true, sk_scratch,
                    )?;
                    false
                }
            };
            if let Some((x_fp4_ptr, x_sf_ptr)) = prequant_down {
                let m_pad8 = (block_m + 7) & !7;
                let n_b64_ff = inter / 64;
                let q_threads = if n_b64_ff <= 128 {
                    128u32
                } else if n_b64_ff <= 256 {
                    256u32
                } else {
                    320u32
                };
                if fused_gu_swiglu {
                    let mut qa = QscQuantXArgs {
                        x_bf16: self.d_blk_ffn_gu.ptr(),
                        x_q8: x_fp4_ptr,
                        x_ds: x_sf_ptr,
                        rows: block_m as i32,
                        cols: inter as i32,
                    };
                    unsafe {
                        kernels.launch(
                            "qsc_quant_x_nvfp4_sm120",
                            &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                            &mut qa,
                        )?;
                    }
                } else {
                    let mut sw_fp4 = GlimmerElemArgs {
                        sub_in: self.d_blk_ffn_gu.ptr(),
                        post_norm_w: if fused_gu { 0 } else { self.d_blk_ffn_up.ptr() },
                        out_q8: x_fp4_ptr,
                        out_ds: x_sf_ptr,
                        m: block_m as i32,
                        dim: inter as i32,
                        tap_or_flags: i32::from(fused_gu),
                        ..Default::default()
                    };
                    unsafe {
                        kernels.launch(
                            "gl_swiglu_quant_nvfp4_sm120",
                            &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                            &mut sw_fp4,
                        )?;
                    }
                }
            } else {
                let mut sw = GlimmerElemArgs {
                    sub_in: self.d_blk_ffn_gu.ptr(),
                    post_norm_w: if fused_gu { 0 } else { self.d_blk_ffn_up.ptr() },
                    out_bf16: self.d_blk_ffn_bf16.ptr(),
                    out_q8: ffn_q8,
                    out_ds: ffn_ds,
                    m: block_m as i32,
                    dim: inter as i32,
                    tap_or_flags: i32::from(fused_gu),
                    ..Default::default()
                };
                let sw_gx = if !need_q8 && (inter & 3) == 0 && inter > 256 {
                    (inter as u32).div_ceil(1024)
                } else {
                    (inter as u32).div_ceil(256)
                };
                unsafe {
                    kernels.launch(
                        "gl_swiglu_q8",
                        &pdl_cfg([sw_gx, block_m as u32, 1], [256, 1, 1], stream, use_pdl),
                        &mut sw,
                    )?;
                }
            }
            let down_x_bf16 = if prequant_down.is_some() { u64::MAX } else { self.d_blk_ffn_bf16.ptr() };
            lw.w_ffn_down.launch_prequant_w4a4(
                kernels, stream, down_x_bf16,
                ffn_q8, ffn_ds,
                self.d_blk_sub_out.ptr(), block_m, 1, 0.0, 0, true, sk_scratch,
            )?;

            // 3c. Side-1 dynamic conv + residual add + next pre-norm (blk.{il+1}.attn_norm or output_norm)
            let next_norm = if il + 1 < n_layer {
                self.layers[il + 1].attn_norm.ptr()
            } else {
                self.out_norm.ptr()
            };
            let mut fc1 = GlimmerDf2Args {
                p0: self.d_blk_sub_out.ptr(),
                p1: self.d_blk_dyn.ptr(),
                p2: lw.ffn_conv_base.ptr(),
                p3: self.d_blk_h.ptr(),
                p4: next_norm,
                p5: self.d_blk_xn_bf16.ptr(),
                p6: xn_q8,
                p7: xn_ds,
                i0: block_m as i32,
                i1: h as i32,
                i2: 1,
                i3: gsz,
                f0: self.cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_dyn_conv2_q8",
                    &pdl_cfg([block_m as u32, 1, 1], [conv1_threads, 1, 1], stream, use_pdl),
                    &mut fc1,
                )?;
            }
        }

        // 4. Proposal rows `1..block_m` (`steps = block_m - 1`): shortlist/full LM head + selector_hidden + Top-16 + Markov walk!
        let bf_row1 = self.d_blk_xn_bf16.ptr() + (h * 2) as u64;
        let lm_q8_row1 = if need_q8 { self.d_blk_xn_q8.ptr() + h as u64 } else { 0 };
        let lm_ds_row1 = if need_q8 { self.d_blk_xn_ds.ptr() + ((h / 16) * 8) as u64 } else { 0 };
        let sel_q8_row1 = if xn_needs_q8 { self.d_blk_xn_q8.ptr() + h as u64 } else { 0 };
        let sel_ds_row1 = if xn_needs_q8 { self.d_blk_xn_ds.ptr() + ((h / 16) * 8) as u64 } else { 0 };

        let (lm_head, sl_ids_ptr, sl_len) = match &self.shortlist {
            Some(sl) => (&sl.w_short, sl.d_sl_ids.ptr(), sl.total_len),
            None => (target_w_out, 0u64, target_w_out.rows),
        };
        let allow_w4a4_head = Self::allow_w4a4_head(kernels);
        lm_head.launch_prequant_w4a4(
            kernels,
            stream,
            bf_row1,
            lm_q8_row1,
            lm_ds_row1,
            self.d_logits.ptr(),
            steps,
            1,
            0.0,
            0,
            allow_w4a4_head,
            sk_scratch,
        )?;
        self.w_sel_hidden.launch_df2_q8_splitk(
            kernels,
            stream,
            bf_row1,
            sel_q8_row1,
            sel_ds_row1,
            self.d_sel_h.ptr(),
            steps,
            sk_scratch,
        )?;

        let n_chunks = DF2_TOPK_CHUNKS.min(sl_len.div_ceil(32).max(1));
        let top_k = self.cfg.selector_top_k as i32;
        let mut t1 = GlimmerDf2Args {
            p0: self.d_logits.ptr(),
            p1: sl_ids_ptr,
            p2: self.d_part_vals.ptr(),
            p3: self.d_part_ids.ptr(),
            i0: steps as i32,
            i1: sl_len as i32,
            i2: n_chunks as i32,
            i3: top_k,
            f0: self.cfg.logit_scale,
            f1: self.cfg.final_logit_softcapping,
            ..Default::default()
        };
        let mut t2 = GlimmerDf2Args {
            p0: self.d_part_vals.ptr(),
            p1: self.d_part_ids.ptr(),
            p2: self.d_top_vals.ptr(),
            p3: self.d_top_ids.ptr(),
            i0: steps as i32,
            i2: n_chunks as i32,
            i3: top_k,
            ..Default::default()
        };
        let default_tree_temp = if self.cfg.logit_scale < 0.5 {
            2.0
        } else if matches!(kernels.sm, Sm::Sm121a) {
            0.65
        } else {
            0.5
        };
        let tree_temp: f32 = std::env::var("LUNATIC_GLIMMER_TREE_TEMP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_tree_temp);
        let use_viterbi = std::env::var("LUNATIC_GLIMMER_VITERBI")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let viterbi_gamma: f32 = std::env::var("LUNATIC_GLIMMER_VITERBI_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.20f32)
            .clamp(0.0, 1.0);
        let tree_n = tree_nodes.filter(|&tn| matches!(tn, 16 | 32 | 48 | 64) && block_m == 16 && self.cfg.block_size == 16);
        let mut trans_args = GlimmerDf2Args {
            p0: self.d_frame.ptr(),
            p1: self.d_sel_h.ptr(),
            p2: self.pred_book.ptr(),
            p3: self.succ_book.ptr(),
            p5: self.d_top_ids.ptr(),
            p8: self.d_trans.ptr(),
            i0: steps as i32,
            i1: self.cfg.selector_rank as i32,
            i2: top_k,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "gl_df2_topk16_stage1",
                &pdl_cfg([n_chunks as u32, steps as u32, 1], [256, 1, 1], stream, use_pdl),
                &mut t1,
            )?;
            kernels.launch(
                "gl_df2_topk16_stage2",
                &pdl_cfg([steps as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                &mut t2,
            )?;
            if let Some(tn) = tree_n {
                kernels.launch(
                    "gl_df2_transitions",
                    &pdl_cfg([16, steps as u32, 1], [256, 1, 1], stream, use_pdl),
                    &mut trans_args,
                )?;
                let mut stree = GlimmerDf2Args {
                    p0: self.d_frame.ptr(),
                    p4: self.d_top_vals.ptr(),
                    p5: self.d_top_ids.ptr(),
                    p6: self.d_out_block.ptr(),
                    p7: self.d_tree_parents.ptr(),
                    p8: self.d_tree_frame.ptr(),
                    p9: self.d_trans.ptr(),
                    i0: steps as i32,
                    i2: top_k,
                    i3: tn as i32,
                    f0: tree_temp,
                    ..Default::default()
                };
                kernels.launch(
                    "gl_df2_selector_tree",
                    &pdl_cfg([1, 1, 1], [256, 1, 1], stream, use_pdl),
                    &mut stree,
                )?;
            } else if use_viterbi {
                kernels.launch(
                    "gl_df2_transitions",
                    &pdl_cfg([16, steps as u32, 1], [256, 1, 1], stream, use_pdl),
                    &mut trans_args,
                )?;
                let mut svit = GlimmerDf2Args {
                    p0: self.d_frame.ptr(),
                    p4: self.d_top_vals.ptr(),
                    p5: self.d_top_ids.ptr(),
                    p6: self.d_out_block.ptr(),
                    p8: self.d_trans.ptr(),
                    i0: steps as i32,
                    i2: top_k,
                    f0: viterbi_gamma,
                    ..Default::default()
                };
                kernels.launch(
                    "gl_df2_selector_viterbi",
                    &pdl_cfg([1, 1, 1], [256, 1, 1], stream, use_pdl),
                    &mut svit,
                )?;
            } else {
                let mut swalk = GlimmerDf2Args {
                    p0: self.d_frame.ptr(),
                    p1: self.d_sel_h.ptr(),
                    p2: self.pred_book.ptr(),
                    p3: self.succ_book.ptr(),
                    p4: self.d_top_vals.ptr(),
                    p5: self.d_top_ids.ptr(),
                    p6: self.d_out_block.ptr(),
                    i0: steps as i32,
                    i1: self.cfg.selector_rank as i32,
                    i2: top_k,
                    f0: 1.0,
                    ..Default::default()
                };
                kernels.launch(
                    "gl_df2_selector_walk",
                    &pdl_cfg([1, 1, 1], [256, 1, 1], stream, use_pdl),
                    &mut swalk,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueue `propose_block` onto `stream` without host synchronization, returning `(want, d_out_block_ptr)`.
    pub fn enqueue_propose_block(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        anchor: u32,
        pos: usize,
        n_draft: usize,
    ) -> Result<(usize, u64)> {
        let max_nd = (self.cfg.block_size - 1).min(DF2_MAX_BLOCK - 1);
        let eff_nd = n_draft.clamp(1, max_nd);
        let block_m = if self.cfg.block_size == 16 && eff_nd > 7 {
            16
        } else if eff_nd == 7 && !self.cfg.causal && !env_flag("GLIMMER_DF2_FORCE_8") {
            16
        } else if eff_nd == 7 {
            8
        } else {
            self.cfg.block_size.min(eff_nd + 1).max(2)
        };

        let use_viterbi = std::env::var("LUNATIC_GLIMMER_VITERBI")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let viterbi_gamma: f32 = std::env::var("LUNATIC_GLIMMER_VITERBI_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.20f32)
            .clamp(0.0, 1.0);
        let vit_key = (use_viterbi, viterbi_gamma.to_bits(), Self::propose_mode_flags(kernels));
        if self.viterbi_captured_mode != Some(vit_key) {
            self.viterbi_captured_mode = Some(vit_key);
            self.propose8_warmed = false;
            self.propose16_warmed = false;
            self.propose8_graph = None;
            self.propose16_graph = None;
        }

        if !self.mask_embed_ready {
            let row_bytes = self.cfg.h * 2;
            let src = target_embed.ptr() + (self.cfg.mask_token_id as usize * self.cfg.h * 2) as u64;
            copy_uva_async(self.d_mask_embed.ptr(), src, row_bytes, stream)?;
            self.mask_embed_ready = true;
        }
        let frame = [pos as u32, anchor, pos as u32, 0u32, 0u32, 0u32, 0u32, 0u32];
        self.d_frame.write_async(0, bytemuck::cast_slice(&frame), stream)?;

        let use_graph = !env_flag("INK_NO_GRAPH") && matches!(block_m, 8 | 16);
        if use_graph && block_m == 16 {
            if let Some(exec) = &self.propose16_graph {
                exec.launch(stream)?;
            } else if !self.propose16_warmed {
                self.launch_propose_body(kernels, stream, target_embed, target_w_out, 16, None)?;
                self.propose16_warmed = true;
            } else {
                self.propose16_graph = try_capture_graph(stream, || {
                    self.launch_propose_body(kernels, stream, target_embed, target_w_out, 16, None)
                })?;
                if let Some(exec) = &self.propose16_graph {
                    exec.launch(stream)?;
                } else {
                    self.launch_propose_body(kernels, stream, target_embed, target_w_out, 16, None)?;
                }
            }
        } else if use_graph && block_m == 8 {
            if let Some(exec) = &self.propose8_graph {
                exec.launch(stream)?;
            } else if !self.propose8_warmed {
                self.launch_propose_body(kernels, stream, target_embed, target_w_out, 8, None)?;
                self.propose8_warmed = true;
            } else {
                self.propose8_graph = try_capture_graph(stream, || {
                    self.launch_propose_body(kernels, stream, target_embed, target_w_out, 8, None)
                })?;
                if let Some(exec) = &self.propose8_graph {
                    exec.launch(stream)?;
                } else {
                    self.launch_propose_body(kernels, stream, target_embed, target_w_out, 8, None)?;
                }
            }
        } else {
            self.launch_propose_body(kernels, stream, target_embed, target_w_out, block_m, None)?;
        }
        Ok((1 + eff_nd, self.d_out_block.ptr()))
    }

    pub fn read_proposed_block(&self, want: usize, out_block: &mut Vec<u32>) -> Result<()> {
        out_block.resize(want, 0);
        self.d_out_block.read(0, bytemuck::cast_slice_mut(&mut out_block[..want]))
    }

    pub fn propose_block(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        anchor: u32,
        pos: usize,
        n_draft: usize,
        out_block: &mut Vec<u32>,
    ) -> Result<()> {
        let (want, _) = self.enqueue_propose_block(kernels, stream, target_embed, target_w_out, anchor, pos, n_draft)?;
        stream.synchronize()?;
        self.read_proposed_block(want, out_block)
    }

    fn launch_propose_tree_and_copy(
        &self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        tree_nodes: usize,
        dst_tokens_ptr: u64,
        dst_frame_ptr: u64,
    ) -> Result<()> {
        self.launch_propose_body(kernels, stream, target_embed, target_w_out, 16, Some(tree_nodes))?;
        if dst_tokens_ptr != 0 {
            copy_dtod_async(dst_tokens_ptr, self.d_out_block.ptr(), tree_nodes * 4, stream)?;
        }
        if dst_frame_ptr != 0 {
            let frame_bytes = if tree_nodes > 32 {
                (4 + 2 * tree_nodes) * 4
            } else {
                (3 + tree_nodes) * 4
            };
            copy_dtod_async(dst_frame_ptr, self.d_tree_frame.ptr(), frame_bytes, stream)?;
        }
        Ok(())
    }

    fn tree_calibration_params() -> (f32, f32, f32) {
        let beta0 = std::env::var("LUNATIC_GLIMMER_TREE_BETA0")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(1.0)
            .clamp(0.0, 10.0);
        let beta_deep = std::env::var("LUNATIC_GLIMMER_TREE_BETA_DEEP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(1.0)
            .clamp(0.0, 10.0);
        let gamma = std::env::var("LUNATIC_GLIMMER_TREE_GAMMA")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(1.0)
            .clamp(0.1, 1.0);
        (beta0, beta_deep, gamma.ln())
    }

    /// Enqueue a zero-sync `16`-, `32`-, `48`-, or `64`-node best-first DFlash-2 tree proposal directly into
    /// target `dst_tokens_ptr` (`[tree_nodes] u32`) and `dst_frame_ptr` (`frame[2] == 1` or `2`).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_propose_tree_block(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        anchor: u32,
        cur_pos: usize,
        tree_nodes: usize,
        dst_tokens_ptr: u64,
        dst_frame_ptr: u64,
    ) -> Result<usize> {
        self.enqueue_propose_tree_block_with_temp(
            kernels,
            stream,
            target_embed,
            target_w_out,
            anchor,
            cur_pos,
            tree_nodes,
            dst_tokens_ptr,
            dst_frame_ptr,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_propose_tree_block_with_temp(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        anchor: u32,
        cur_pos: usize,
        tree_nodes: usize,
        dst_tokens_ptr: u64,
        dst_frame_ptr: u64,
        tree_temp_override: Option<f32>,
    ) -> Result<usize> {
        ensure!(
            matches!(tree_nodes, 16 | 32 | 48 | 64),
            "unsupported Glimmer DFlash-2 tree_nodes={tree_nodes} (expected 16, 32, 48, or 64)"
        );
        ensure!(self.cfg.block_size == 16, "DFlash-2 tree requires block_size=16");
        if !self.mask_embed_ready {
            let row_bytes = self.cfg.h * 2;
            let src = target_embed.ptr() + (self.cfg.mask_token_id as usize * self.cfg.h * 2) as u64;
            copy_uva_async(self.d_mask_embed.ptr(), src, row_bytes, stream)?;
            self.mask_embed_ready = true;
        }
        let default_tree_temp = if self.cfg.logit_scale < 0.5 {
            2.0
        } else if let Some(ov) = tree_temp_override {
            ov
        } else if matches!(kernels.sm, Sm::Sm121a) {
            0.65
        } else {
            0.5
        };
        let tree_temp: f32 = std::env::var("LUNATIC_GLIMMER_TREE_TEMP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_tree_temp);
        let (beta0, beta_deep, log_gamma) = Self::tree_calibration_params();
        let frame = [
            cur_pos as u32,
            anchor,
            cur_pos as u32,
            tree_temp.to_bits(),
            beta0.to_bits(),
            beta_deep.to_bits(),
            log_gamma.to_bits(),
            0x5452_4545u32,
        ];
        self.d_frame.write_async(0, bytemuck::cast_slice(&frame), stream)?;

        let dst_key = (
            dst_tokens_ptr,
            dst_frame_ptr,
            0u32,
            Self::propose_mode_flags(kernels),
        );
        let use_graph = !env_flag("INK_NO_GRAPH");
        if use_graph && tree_nodes == 16 {
            if self.tree16_graph_dst != Some(dst_key) {
                self.tree16_graph_dst = Some(dst_key);
                self.propose16_tree_warmed = false;
                self.propose16_tree_graph = None;
            }
            if let Some(exec) = &self.propose16_tree_graph {
                exec.launch(stream)?;
            } else if !self.propose16_tree_warmed {
                self.launch_propose_tree_and_copy(
                    kernels, stream, target_embed, target_w_out, 16, dst_tokens_ptr, dst_frame_ptr,
                )?;
                self.propose16_tree_warmed = true;
            } else {
                self.propose16_tree_graph = try_capture_graph(stream, || {
                    self.launch_propose_tree_and_copy(
                        kernels, stream, target_embed, target_w_out, 16, dst_tokens_ptr, dst_frame_ptr,
                    )
                })?;
                if let Some(exec) = &self.propose16_tree_graph {
                    exec.launch(stream)?;
                } else {
                    self.launch_propose_tree_and_copy(
                        kernels, stream, target_embed, target_w_out, 16, dst_tokens_ptr, dst_frame_ptr,
                    )?;
                }
            }
        } else if use_graph && tree_nodes == 32 {
            if self.tree32_graph_dst != Some(dst_key) {
                self.tree32_graph_dst = Some(dst_key);
                self.propose32_tree_warmed = false;
                self.propose32_tree_graph = None;
            }
            if let Some(exec) = &self.propose32_tree_graph {
                exec.launch(stream)?;
            } else if !self.propose32_tree_warmed {
                self.launch_propose_tree_and_copy(
                    kernels, stream, target_embed, target_w_out, 32, dst_tokens_ptr, dst_frame_ptr,
                )?;
                self.propose32_tree_warmed = true;
            } else {
                self.propose32_tree_graph = try_capture_graph(stream, || {
                    self.launch_propose_tree_and_copy(
                        kernels, stream, target_embed, target_w_out, 32, dst_tokens_ptr, dst_frame_ptr,
                    )
                })?;
                if let Some(exec) = &self.propose32_tree_graph {
                    exec.launch(stream)?;
                } else {
                    self.launch_propose_tree_and_copy(
                        kernels, stream, target_embed, target_w_out, 32, dst_tokens_ptr, dst_frame_ptr,
                    )?;
                }
            }
        } else if use_graph && tree_nodes == 64 {
            if self.tree64_graph_dst != Some(dst_key) {
                self.tree64_graph_dst = Some(dst_key);
                self.propose64_tree_warmed = false;
                self.propose64_tree_graph = None;
            }
            if let Some(exec) = &self.propose64_tree_graph {
                exec.launch(stream)?;
            } else if !self.propose64_tree_warmed {
                self.launch_propose_tree_and_copy(
                    kernels, stream, target_embed, target_w_out, 64, dst_tokens_ptr, dst_frame_ptr,
                )?;
                self.propose64_tree_warmed = true;
            } else {
                self.propose64_tree_graph = try_capture_graph(stream, || {
                    self.launch_propose_tree_and_copy(
                        kernels, stream, target_embed, target_w_out, 64, dst_tokens_ptr, dst_frame_ptr,
                    )
                })?;
                if let Some(exec) = &self.propose64_tree_graph {
                    exec.launch(stream)?;
                } else {
                    self.launch_propose_tree_and_copy(
                        kernels, stream, target_embed, target_w_out, 64, dst_tokens_ptr, dst_frame_ptr,
                    )?;
                }
            }
        } else {
            self.launch_propose_tree_and_copy(
                kernels, stream, target_embed, target_w_out, tree_nodes, dst_tokens_ptr, dst_frame_ptr,
            )?;
        }
        Ok(tree_nodes)
    }

    pub fn read_proposed_tree(
        &self,
        tree_nodes: usize,
        out_block: &mut Vec<u32>,
        out_parents: &mut [u32],
    ) -> Result<()> {
        ensure!(
            (1..=DF2_MAX_TREE_NODES).contains(&tree_nodes),
            "invalid tree_nodes={tree_nodes}"
        );
        ensure!(
            out_parents.len() >= tree_nodes,
            "out_parents len {} < tree_nodes {tree_nodes}",
            out_parents.len()
        );
        out_block.resize(tree_nodes, 0);
        self.d_out_block.read(0, bytemuck::cast_slice_mut(&mut out_block[..tree_nodes]))?;
        out_parents.fill(0);
        self.d_tree_parents.read(0, bytemuck::cast_slice_mut(&mut out_parents[..tree_nodes]))?;
        Ok(())
    }

    /// Synchronously propose a `16`..`64`-node DFlash-2 tree (`out_block[0] = anchor`,
    /// `out_parents[0] = 0`, `out_parents[i] = parent(i)` for `1..tree_nodes`).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_block(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        anchor: u32,
        pos: usize,
        tree_nodes: usize,
        out_block: &mut Vec<u32>,
        out_parents: &mut [u32],
    ) -> Result<usize> {
        let want = self.enqueue_propose_tree_block(
            kernels,
            stream,
            target_embed,
            target_w_out,
            anchor,
            pos,
            tree_nodes,
            0,
            0,
        )?;
        stream.synchronize()?;
        self.read_proposed_tree(want, out_block, out_parents)?;
        Ok(want)
    }

    /// Commit `row_slots.len()` target tap rows into the multi-slot paged `DFlash-2` KV pool in one
    /// batched `w_fc` + `enc_norm` + 5-layer `w_kv_commit` wave per `max_commit` chunk.
    /// When `gather_src_rows` is `Some(src_rows)`, gathers sparse accepted tap rows from `taps_bf16_ptr`
    /// on GPU first (`gl_df2_gather_bf16_rows`).
    pub fn commit_taps_paged_rows(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        taps_bf16_ptr: u64,
        row_slots: &[usize],
        row_positions: &[usize],
        gather_src_rows: Option<&[i32]>,
    ) -> Result<()> {
        let count = row_slots.len();
        if count == 0 {
            return Ok(());
        }
        ensure!(
            row_positions.len() == count && gather_src_rows.is_none_or(|g| g.len() == count),
            "commit_taps_paged_rows length mismatch"
        );
        self.ensure_mslot_pages_for_rows(row_slots, row_positions, stream)?;

        let h = self.cfg.h;
        let nkv = self.cfg.nkv;
        let n_layer = self.cfg.n_layer;
        let tap_cols = self.cfg.target_layers.len() * h;
        let tap_row_bytes = (tap_cols * 2) as u64;
        let use_pdl = false;
        let sk_scratch = Some((self.d_splitk.ptr(), self.d_splitk.len()));

        let ms = self.mslot.as_ref().context("DFlash-2 multi-slot pool not initialized")?;
        let pages_ptr = ms.d_pages.ptr();
        let pt_ptr = ms.d_page_table.ptr();
        let ring_cap = ms.ring_cap as i32;
        let mp_slot = ms.max_pages_per_slot as i32;
        let gather_cap = ms.d_tap_gather_bf16.len() / (tap_cols * 2).max(1);
        let chunk_cap = if gather_src_rows.is_some() {
            self.max_commit.min(gather_cap.max(1))
        } else {
            self.max_commit
        };

        let mut cur = 0usize;
        while cur < count {
            let take = (count - cur).min(chunk_cap);
            let sl_i32: Vec<i32> = row_slots[cur..cur + take].iter().map(|&s| s as i32).collect();
            let pos_u32: Vec<u32> = row_positions[cur..cur + take].iter().map(|&p| p as u32).collect();
            let ms = self.mslot.as_ref().expect("mslot");
            ms.d_commit_slots
                .write_async(0, bytemuck::cast_slice(&sl_i32), stream)?;
            ms.d_commit_pos
                .write_async(0, bytemuck::cast_slice(&pos_u32), stream)?;

            let chunk_taps_ptr = if let Some(src_rows) = gather_src_rows {
                let sub_src = &src_rows[cur..cur + take];
                let contiguous = sub_src
                    .windows(2)
                    .all(|w| w[1] == w[0] + 1)
                    && sub_src.first().is_some_and(|&r0| r0 >= 0);
                if contiguous {
                    taps_bf16_ptr + (sub_src[0] as u64) * tap_row_bytes
                } else {
                    ms.d_gather_rows
                        .write_async(0, bytemuck::cast_slice(sub_src), stream)?;
                    let mut ga = GlimmerDf2Args {
                        p0: taps_bf16_ptr,
                        p1: ms.d_gather_rows.ptr(),
                        p2: ms.d_tap_gather_bf16.ptr(),
                        i0: take as i32,
                        i1: tap_cols as i32,
                        ..Default::default()
                    };
                    unsafe {
                        kernels.launch(
                            "gl_df2_gather_bf16_rows",
                            &pdl_cfg([take as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                            &mut ga,
                        )?;
                    }
                    ms.d_tap_gather_bf16.ptr()
                }
            } else {
                taps_bf16_ptr + (cur as u64) * tap_row_bytes
            };

            let need_q8 = !self.w_fc.nvfp4_rep_sm120 || QscLinear::nvfp4_rep_needs_q8_for(kernels, take);
            if need_q8 {
                let mut qa = QscQuantXArgs {
                    x_bf16: chunk_taps_ptr,
                    x_q8: self.d_tap_q8.ptr(),
                    x_ds: self.d_tap_ds.ptr(),
                    rows: take as i32,
                    cols: tap_cols as i32,
                };
                unsafe {
                    kernels.launch(
                        "qsc_quant_x_q8_1_16",
                        &pdl_cfg([take as u32, 1, 1], [128, 1, 1], stream, use_pdl),
                        &mut qa,
                    )?;
                }
            }

            self.w_fc.launch_prequant_w4a4(
                kernels,
                stream,
                chunk_taps_ptr,
                if need_q8 { self.d_tap_q8.ptr() } else { 0 },
                if need_q8 { self.d_tap_ds.ptr() } else { 0 },
                self.d_ctx_f32.ptr(),
                take,
                1,
                0.0,
                0,
                true,
                sk_scratch,
            )?;

            let ctx_q8 = if need_q8 { self.d_ctx_q8.ptr() } else { 0 };
            let ctx_ds = if need_q8 { self.d_ctx_ds.ptr() } else { 0 };
            let mut na = GlimmerDf2Args {
                p0: self.d_ctx_f32.ptr(),
                p1: self.enc_norm.ptr(),
                p2: self.d_ctx_bf16.ptr(),
                p3: ctx_q8,
                p4: ctx_ds,
                i0: take as i32,
                i1: h as i32,
                f0: self.cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_rmsnorm_q8",
                    &pdl_cfg([take as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                    &mut na,
                )?;
            }

            let allow_w4a4_kv_commit = kernels.is_compact_blackwell()
                && take >= 128
                && !need_q8
                && !env_flag("LUNATIC_NO_W4A4_DF2_KV_COMMIT");
            let prequant_kv_commit = if allow_w4a4_kv_commit {
                self.layers.first().and_then(|lw| match &lw.w_qkv {
                    Df2Qkv::Fused { w_kv_commit, .. } => w_kv_commit.nvfp4_w4a4_prequant_layout(kernels, take, sk_scratch),
                    Df2Qkv::Split { w_k, w_v, .. } => w_k
                        .nvfp4_w4a4_prequant_layout(kernels, take, sk_scratch)
                        .filter(|&l| w_v.nvfp4_w4a4_prequant_layout(kernels, take, sk_scratch) == Some(l)),
                })
            } else {
                None
            };
            if let Some((x_fp4_ptr, x_sf_ptr)) = prequant_kv_commit {
                let m_pad8 = (take + 7) & !7;
                let n_b64_h = h / 64;
                let q_threads = if n_b64_h <= 64 { 64u32 } else if n_b64_h <= 128 { 128u32 } else { 256u32 };
                let mut qa_ctx = QscQuantXArgs {
                    x_bf16: self.d_ctx_bf16.ptr(),
                    x_q8: x_fp4_ptr,
                    x_ds: x_sf_ptr,
                    rows: take as i32,
                    cols: h as i32,
                };
                unsafe {
                    kernels.launch(
                        "qsc_quant_x_nvfp4_sm120",
                        &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                        &mut qa_ctx,
                    )?;
                }
            }
            let ctx_x_bf16 = if prequant_kv_commit.is_some() {
                u64::MAX
            } else {
                self.d_ctx_bf16.ptr()
            };
            let w4a4_kv_commit = prequant_kv_commit.is_some();

            for (il, lw) in self.layers.iter().enumerate() {
                let fused_kv = match &lw.w_qkv {
                    Df2Qkv::Fused { w_kv_commit, .. } => {
                        w_kv_commit.launch_prequant_w4a4(
                            kernels,
                            stream,
                            ctx_x_bf16,
                            ctx_q8,
                            ctx_ds,
                            self.d_ctx_kv.ptr(),
                            take,
                            1,
                            0.0,
                            0,
                            w4a4_kv_commit,
                            sk_scratch,
                        )?;
                        true
                    }
                    Df2Qkv::Split { w_k, w_v, .. } => {
                        w_k.launch_prequant_w4a4(
                            kernels,
                            stream,
                            ctx_x_bf16,
                            ctx_q8,
                            ctx_ds,
                            self.d_ctx_kv.ptr(),
                            take,
                            1,
                            0.0,
                            0,
                            w4a4_kv_commit,
                            sk_scratch,
                        )?;
                        w_v.launch_prequant_w4a4(
                            kernels,
                            stream,
                            ctx_x_bf16,
                            ctx_q8,
                            ctx_ds,
                            self.d_ctx_v.ptr(),
                            take,
                            1,
                            0.0,
                            0,
                            w4a4_kv_commit,
                            sk_scratch,
                        )?;
                        false
                    }
                };

                let i3_flags = i32::from(fused_kv) | ((il as i32) << 8) | ((n_layer as i32) << 16);
                let mut ca = GlimmerDf2Args {
                    p0: self.d_ctx_kv.ptr(),
                    p1: if fused_kv { 0 } else { self.d_ctx_v.ptr() },
                    p2: lw.k_norm.ptr(),
                    p3: pages_ptr,
                    p4: pt_ptr,
                    p5: ms.d_commit_slots.ptr(),
                    p6: ms.d_commit_pos.ptr(),
                    i0: take as i32,
                    i1: nkv as i32,
                    i2: ring_cap,
                    i3: i3_flags,
                    i4: mp_slot,
                    f0: self.cfg.rms_eps,
                    f1: self.cfg.rope_base,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "gl_df2_kv_commit_paged_batched",
                        &pdl_cfg([nkv as u32, take as u32, 1], [128, 1, 1], stream, use_pdl),
                        &mut ca,
                    )?;
                }
            }

            cur += take;
        }
        Ok(())
    }

    /// Enqueue a single-wave `[B * W]` multi-slot paged `DFlash-2` proposal + parallel `16x16` Viterbi DP
    /// onto `stream` without host synchronization, returning `d_out_block.ptr()` (`[B * W]` `u32` candidate tokens).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_propose_viterbi_batch(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        slot_ids: &[usize],
        anchors: &[u32],
        positions: &[usize],
        block_w: usize,
    ) -> Result<u64> {
        self.enqueue_propose_batch_inner(
            kernels,
            stream,
            target_embed,
            target_w_out,
            slot_ids,
            anchors,
            positions,
            block_w,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_propose_tree_batch(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        slot_ids: &[usize],
        anchors: &[u32],
        positions: &[usize],
        draft_w: usize,
        tree_w: usize,
        dst_tree_masks_ptr: u64,
    ) -> Result<u64> {
        ensure!(
            dst_tree_masks_ptr != 0 && (2..=32).contains(&tree_w),
            "enqueue_propose_tree_batch invalid tree_w={tree_w} or null dst_tree_masks_ptr"
        );
        let tree_total = slot_ids.len().saturating_mul(tree_w);
        ensure!(
            tree_total <= self.max_tree_batch_rows(),
            "enqueue_propose_tree_batch tree_total={tree_total} > max_tree_batch_rows={}",
            self.max_tree_batch_rows()
        );
        let max_dw = self.cfg.block_size.min(DF2_MAX_BLOCK);
        let eff_draft_w = draft_w.clamp(2, max_dw);
        self.enqueue_propose_batch_inner(
            kernels,
            stream,
            target_embed,
            target_w_out,
            slot_ids,
            anchors,
            positions,
            eff_draft_w,
            Some((dst_tree_masks_ptr, tree_w)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_propose_batch_inner(
        &mut self,
        kernels: &Kernels,
        stream: &Stream,
        target_embed: &MemBuffer,
        target_w_out: &QscLinear,
        slot_ids: &[usize],
        anchors: &[u32],
        positions: &[usize],
        block_w: usize,
        dst_tree_masks: Option<(u64, usize)>,
    ) -> Result<u64> {
        let b = slot_ids.len();
        ensure!(
            b >= 1 && anchors.len() == b && positions.len() == b,
            "enqueue_propose_viterbi_batch invalid lengths: b={b} anchors={} pos={}",
            anchors.len(),
            positions.len()
        );
        ensure!(
            (2..=self.cfg.block_size.min(DF2_MAX_BLOCK)).contains(&block_w),
            "enqueue_propose_viterbi_batch invalid block_w={block_w} (cfg.block_size={})",
            self.cfg.block_size
        );
        let total_m = b * block_w;
        ensure!(
            total_m <= self.max_batch_rows,
            "enqueue_propose_viterbi_batch total_m={total_m} > max_batch_rows={}",
            self.max_batch_rows
        );

        if !self.mask_embed_ready {
            let row_bytes = self.cfg.h * 2;
            let src = target_embed.ptr() + (self.cfg.mask_token_id as usize * self.cfg.h * 2) as u64;
            copy_uva_async(self.d_mask_embed.ptr(), src, row_bytes, stream)?;
            self.mask_embed_ready = true;
        }

        let (pages_ptr, pt_ptr, batch_slots_ptr, batch_pos_ptr, batch_anc_ptr, mp_slot) = {
            let ms = self
                .mslot
                .as_ref()
                .context("enqueue_propose_viterbi_batch requires multi-slot DFlash-2 pool")?;
            for &sl in slot_ids {
                ensure!(sl < ms.n_slots, "DFlash-2 slot {sl} >= n_slots {}", ms.n_slots);
            }
            let sl_i32: Vec<i32> = slot_ids.iter().map(|&s| s as i32).collect();
            let pos_u32: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
            ms.d_batch_slots
                .write_async(0, bytemuck::cast_slice(&sl_i32), stream)?;
            ms.d_batch_pos
                .write_async(0, bytemuck::cast_slice(&pos_u32), stream)?;
            ms.d_batch_anchors
                .write_async(0, bytemuck::cast_slice(anchors), stream)?;
            (
                ms.d_pages.ptr(),
                ms.d_page_table.ptr(),
                ms.d_batch_slots.ptr(),
                ms.d_batch_pos.ptr(),
                ms.d_batch_anchors.ptr(),
                ms.max_pages_per_slot,
            )
        };

        let h = self.cfg.h;
        let inter = self.cfg.inter;
        let nh = self.cfg.nh;
        let nkv = self.cfg.nkv;
        let hd = self.cfg.hd;
        let steps = block_w - 1;
        let gsz = self.cfg.conv_group_size as i32;
        let kq_scale = 1.0f32 / (hd as f32).sqrt();

        let lm_is_rep = match &self.shortlist {
            Some(sl) => sl.w_short.nvfp4_rep_sm120,
            None => target_w_out.nvfp4_rep_sm120,
        };
        let need_q8 = !self.w_fc.nvfp4_rep_sm120
            || !lm_is_rep
            || QscLinear::nvfp4_rep_needs_q8_for(kernels, total_m);
        let conv_needs_q8 = lin_needs_q8_acts(&self.w_sel_hidden, kernels, total_m)
            || self.layers.iter().any(|lw| {
                lin_needs_q8_acts(&lw.w_attn_conv_proj, kernels, total_m)
                    || lin_needs_q8_acts(&lw.w_ffn_conv_proj, kernels, total_m)
            });
        let xn_needs_q8 = need_q8 || conv_needs_q8;
        let xn_q8 = if xn_needs_q8 { self.d_blk_xn_q8.ptr() } else { 0 };
        let xn_ds = if xn_needs_q8 { self.d_blk_xn_ds.ptr() } else { 0 };
        let conv_q8 = if need_q8 { self.d_blk_conv_q8.ptr() } else { 0 };
        let conv_ds = if need_q8 { self.d_blk_conv_ds.ptr() } else { 0 };
        let attn_q8 = if need_q8 { self.d_blk_attn_q8.ptr() } else { 0 };
        let attn_ds = if need_q8 { self.d_blk_attn_ds.ptr() } else { 0 };
        let ffn_q8 = if need_q8 { self.d_blk_ffn_q8.ptr() } else { 0 };
        let ffn_ds = if need_q8 { self.d_blk_ffn_ds.ptr() } else { 0 };

        let use_pdl = false;
        let mut ia = GlimmerDf2Args {
            p0: batch_anc_ptr,
            p1: target_embed.ptr(),
            p2: self.d_blk_h.ptr(),
            p3: self.layers[0].attn_norm.ptr(),
            p4: self.d_blk_xn_bf16.ptr(),
            p5: xn_q8,
            p6: xn_ds,
            p7: self.d_mask_embed.ptr(),
            i0: total_m as i32,
            i1: h as i32,
            i2: block_w as i32,
            f0: self.cfg.rms_eps,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "gl_df2_init_block_batched",
                &pdl_cfg([total_m as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                &mut ia,
            )?;
        }

        let sk_scratch = Some((self.d_splitk.ptr(), self.d_splitk.len()));
        let conv0_grid = [(h as u32).div_ceil(256), (total_m as u32).max(2), 1];
        let conv1_threads: u32 = if h > 4096 && (h % 512 == 0) { 512 } else { 256 };
        let n_layer = self.layers.len();

        let allow_w4a4_df2_attn = kernels.is_compact_blackwell()
            && total_m >= 128
            && !env_flag("LUNATIC_NO_W4A4_DF2_ATTN");

        for (il, lw) in self.layers.iter().enumerate() {
            lw.w_attn_conv_proj.launch_df2_q8_splitk(
                kernels,
                stream,
                self.d_blk_xn_bf16.ptr(),
                xn_q8,
                xn_ds,
                self.d_blk_dyn.ptr(),
                total_m,
                sk_scratch,
            )?;
            let prequant_qkv = if allow_w4a4_df2_attn && !need_q8 {
                match &lw.w_qkv {
                    Df2Qkv::Fused { w_qkv, .. } => w_qkv.nvfp4_w4a4_prequant_layout(kernels, total_m, sk_scratch),
                    Df2Qkv::Split { w_q, w_k, w_v } => w_q
                        .nvfp4_w4a4_prequant_layout(kernels, total_m, sk_scratch)
                        .filter(|&l| {
                            w_k.nvfp4_w4a4_prequant_layout(kernels, total_m, sk_scratch) == Some(l)
                                && w_v.nvfp4_w4a4_prequant_layout(kernels, total_m, sk_scratch) == Some(l)
                        }),
                }
            } else {
                None
            };
            if let Some((x_fp4_ptr, x_sf_ptr)) = prequant_qkv {
                let m_pad8 = (total_m + 7) & !7;
                let n_b64_h = h / 64;
                let q_threads = if n_b64_h <= 128 {
                    128u32
                } else if n_b64_h <= 256 {
                    256u32
                } else {
                    320u32
                };
                let mut c0_fp4 = GlimmerDf2Args {
                    p0: self.d_blk_xn_bf16.ptr(),
                    p1: self.d_blk_dyn.ptr(),
                    p2: lw.attn_conv_base.ptr(),
                    p6: x_fp4_ptr,
                    p7: x_sf_ptr,
                    i0: total_m as i32,
                    i1: h as i32,
                    i2: 0,
                    i3: gsz,
                    i4: block_w as i32,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "gl_df2_dyn_conv2_nvfp4_sm120",
                        &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                        &mut c0_fp4,
                    )?;
                }
            } else {
                let mut c0 = GlimmerDf2Args {
                    p0: self.d_blk_xn_bf16.ptr(),
                    p1: self.d_blk_dyn.ptr(),
                    p2: lw.attn_conv_base.ptr(),
                    p5: self.d_blk_conv_bf16.ptr(),
                    p6: conv_q8,
                    p7: conv_ds,
                    i0: total_m as i32,
                    i1: h as i32,
                    i2: 0,
                    i3: gsz,
                    i4: block_w as i32,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "gl_df2_dyn_conv2_q8",
                        &pdl_cfg(conv0_grid, [256, 1, 1], stream, use_pdl),
                        &mut c0,
                    )?;
                }
            }

            let qkv_x_bf16 = if prequant_qkv.is_some() {
                u64::MAX
            } else {
                self.d_blk_conv_bf16.ptr()
            };
            let fused_qkv = match &lw.w_qkv {
                Df2Qkv::Fused { w_qkv, .. } => {
                    w_qkv.launch_prequant_w4a4(
                        kernels,
                        stream,
                        qkv_x_bf16,
                        conv_q8,
                        conv_ds,
                        self.d_blk_qkv.ptr(),
                        total_m,
                        1,
                        0.0,
                        0,
                        allow_w4a4_df2_attn,
                        sk_scratch,
                    )?;
                    true
                }
                Df2Qkv::Split { w_q, w_k, w_v } => {
                    w_q.launch_prequant_w4a4(
                        kernels,
                        stream,
                        qkv_x_bf16,
                        conv_q8,
                        conv_ds,
                        self.d_blk_qkv.ptr(),
                        total_m,
                        1,
                        0.0,
                        0,
                        allow_w4a4_df2_attn,
                        sk_scratch,
                    )?;
                    w_k.launch_prequant_w4a4(
                        kernels,
                        stream,
                        qkv_x_bf16,
                        conv_q8,
                        conv_ds,
                        self.d_blk_k.ptr(),
                        total_m,
                        1,
                        0.0,
                        0,
                        allow_w4a4_df2_attn,
                        sk_scratch,
                    )?;
                    w_v.launch_prequant_w4a4(
                        kernels,
                        stream,
                        qkv_x_bf16,
                        conv_q8,
                        conv_ds,
                        self.d_blk_v.ptr(),
                        total_m,
                        1,
                        0.0,
                        0,
                        allow_w4a4_df2_attn,
                        sk_scratch,
                    )?;
                    false
                }
            };

            let mut qp = GlimmerDf2Args {
                p0: self.d_blk_qkv.ptr(),
                p1: if fused_qkv { 0 } else { self.d_blk_k.ptr() },
                p2: if fused_qkv { 0 } else { self.d_blk_v.ptr() },
                p3: lw.qk_norms.ptr(),
                p4: self.d_blk_q_out.ptr(),
                p5: self.d_blk_k_noise.ptr(),
                p6: self.d_blk_v_noise.ptr(),
                p7: batch_pos_ptr,
                i0: total_m as i32,
                i1: nh as i32,
                i2: nkv as i32,
                i3: i32::from(fused_qkv),
                i4: block_w as i32,
                f0: self.cfg.rms_eps,
                f1: self.cfg.rope_base,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_qkv_prep_batched",
                    &pdl_cfg([(nh + nkv) as u32, total_m as u32, 1], [128, 1, 1], stream, use_pdl),
                    &mut qp,
                )?;

                let group = nh / nkv.max(1);
                let row_part_bytes = nh * 128 * 4 + nh * 8;
                let max_tc_sk = self.d_splitk.len() / (total_m * row_part_bytes).max(1);
                let use_tc_attn = block_w * group <= 128
                    && hd == 128
                    && max_tc_sk >= 1
                    && !env_flag("LUNATIC_NO_DF2_TC_ATTN");
                if use_tc_attn {
                    let target_ctas = (kernels.sm_count as usize * 3).max(96);
                    let df2_sk = target_ctas
                        .div_ceil((b * nkv).max(1))
                        .clamp(1, 24)
                        .min(max_tc_sk);
                    let part_o_ptr = self.d_splitk.ptr();
                    let part_o_bytes = (total_m * df2_sk * nh * 128 * 4) as u64;
                    let part_ml_ptr = part_o_ptr + part_o_bytes;
                    let i4_pack = i32::from(self.cfg.causal)
                        | ((il as i32) << 8)
                        | ((n_layer as i32) << 16)
                        | ((b as i32) << 24);
                    let i5_pack = (df2_sk as i32) | ((mp_slot as i32) << 16);
                    let mut tc_part = GlimmerDf2Args {
                        p0: self.d_blk_q_out.ptr(),
                        p1: pages_ptr,
                        p2: pt_ptr,
                        p3: self.d_blk_k_noise.ptr(),
                        p4: self.d_blk_v_noise.ptr(),
                        p5: part_o_ptr,
                        p6: part_ml_ptr,
                        p7: batch_slots_ptr,
                        p8: batch_pos_ptr,
                        i0: block_w as i32,
                        i1: nh as i32,
                        i2: nkv as i32,
                        i3: self.cfg.sliding_window as i32,
                        i4: i4_pack,
                        i5: i5_pack,
                        f0: kq_scale,
                        ..Default::default()
                    };
                    let mut tc_red = GlimmerDf2Args {
                        p0: part_o_ptr,
                        p1: part_ml_ptr,
                        p5: self.d_blk_attn_bf16.ptr(),
                        p6: attn_q8,
                        p7: attn_ds,
                        p8: batch_pos_ptr,
                        i0: total_m as i32,
                        i1: nh as i32,
                        i2: block_w as i32,
                        i3: self.cfg.sliding_window as i32,
                        i5: df2_sk as i32,
                        ..Default::default()
                    };
                    kernels.launch(
                        "gl_df2_attn_paged_tc_part",
                        &pdl_cfg([b as u32, nkv as u32, df2_sk as u32], [256, 1, 1], stream, use_pdl),
                        &mut tc_part,
                    )?;
                    kernels.launch(
                        "gl_df2_attn_paged_reduce",
                        &pdl_cfg([nh as u32, total_m as u32, 1], [128, 1, 1], stream, use_pdl),
                        &mut tc_red,
                    )?;
                } else {
                    let i4_pack = i32::from(self.cfg.causal)
                        | ((il as i32) << 8)
                        | ((n_layer as i32) << 16);
                    let i5_pack = (block_w as i32) | ((mp_slot as i32) << 16);
                    let mut att = GlimmerDf2Args {
                        p0: self.d_blk_q_out.ptr(),
                        p1: pages_ptr,
                        p2: pt_ptr,
                        p3: self.d_blk_k_noise.ptr(),
                        p4: self.d_blk_v_noise.ptr(),
                        p5: self.d_blk_attn_bf16.ptr(),
                        p6: attn_q8,
                        p7: attn_ds,
                        p8: batch_pos_ptr,
                        p9: batch_slots_ptr,
                        i0: total_m as i32,
                        i1: nh as i32,
                        i2: nkv as i32,
                        i3: self.cfg.sliding_window as i32,
                        i4: i4_pack,
                        i5: i5_pack,
                        f0: kq_scale,
                        ..Default::default()
                    };
                    kernels.launch(
                        "gl_df2_attn_paged_noncausal",
                        &pdl_cfg([nkv as u32, total_m as u32, 1], [128, 1, 1], stream, use_pdl),
                        &mut att,
                    )?;
                }
            }

            let bf16_wo = allow_w4a4_df2_attn
                && lw.w_o.nvfp4_rep_sm120
                && !need_q8
                && env_flag("LUNATIC_DF2_BF16_SUB");
            lw.w_o.launch_prequant_w4a4(
                kernels,
                stream,
                self.d_blk_attn_bf16.ptr(),
                attn_q8,
                attn_ds,
                self.d_blk_sub_out.ptr(),
                total_m,
                if bf16_wo { 0 } else { 1 },
                0.0,
                0,
                allow_w4a4_df2_attn,
                sk_scratch,
            )?;
            let mut c1 = GlimmerDf2Args {
                p0: self.d_blk_sub_out.ptr(),
                p1: self.d_blk_dyn.ptr(),
                p2: lw.attn_conv_base.ptr(),
                p3: self.d_blk_h.ptr(),
                p4: lw.ffn_norm.ptr(),
                p5: self.d_blk_xn_bf16.ptr(),
                p6: xn_q8,
                p7: xn_ds,
                i0: total_m as i32,
                i1: h as i32,
                i2: if bf16_wo { 1 | 2 } else { 1 },
                i3: gsz,
                i4: block_w as i32,
                f0: self.cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_dyn_conv2_q8",
                    &pdl_cfg([total_m as u32, 1, 1], [conv1_threads, 1, 1], stream, use_pdl),
                    &mut c1,
                )?;
            }

            lw.w_ffn_conv_proj.launch_df2_q8_splitk(
                kernels,
                stream,
                self.d_blk_xn_bf16.ptr(),
                xn_q8,
                xn_ds,
                self.d_blk_dyn.ptr(),
                total_m,
                sk_scratch,
            )?;
            let prequant_gu = if !need_q8 {
                match &lw.w_ffn_gu {
                    Df2FfnGu::Fused(w) => w.nvfp4_w4a4_prequant_layout(kernels, total_m, sk_scratch),
                    Df2FfnGu::Split { w_gate, w_up } => w_gate
                        .nvfp4_w4a4_prequant_layout(kernels, total_m, sk_scratch)
                        .filter(|&l| w_up.nvfp4_w4a4_prequant_layout(kernels, total_m, sk_scratch) == Some(l)),
                }
            } else {
                None
            };
            if let Some((x_fp4_ptr, x_sf_ptr)) = prequant_gu {
                let m_pad8 = (total_m + 7) & !7;
                let n_b64_h = h / 64;
                let q_threads = if n_b64_h <= 128 {
                    128u32
                } else if n_b64_h <= 256 {
                    256u32
                } else {
                    320u32
                };
                let mut fc0_fp4 = GlimmerDf2Args {
                    p0: self.d_blk_xn_bf16.ptr(),
                    p1: self.d_blk_dyn.ptr(),
                    p2: lw.ffn_conv_base.ptr(),
                    p6: x_fp4_ptr,
                    p7: x_sf_ptr,
                    i0: total_m as i32,
                    i1: h as i32,
                    i2: 0,
                    i3: gsz,
                    i4: block_w as i32,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "gl_df2_dyn_conv2_nvfp4_sm120",
                        &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                        &mut fc0_fp4,
                    )?;
                }
            } else {
                let mut fc0 = GlimmerDf2Args {
                    p0: self.d_blk_xn_bf16.ptr(),
                    p1: self.d_blk_dyn.ptr(),
                    p2: lw.ffn_conv_base.ptr(),
                    p5: self.d_blk_conv_bf16.ptr(),
                    p6: conv_q8,
                    p7: conv_ds,
                    i0: total_m as i32,
                    i1: h as i32,
                    i2: 0,
                    i3: gsz,
                    i4: block_w as i32,
                    ..Default::default()
                };
                unsafe {
                    kernels.launch(
                        "gl_df2_dyn_conv2_q8",
                        &pdl_cfg(conv0_grid, [256, 1, 1], stream, use_pdl),
                        &mut fc0,
                    )?;
                }
            }

            let gu_x_bf16 = if prequant_gu.is_some() {
                u64::MAX
            } else {
                self.d_blk_conv_bf16.ptr()
            };
            let prequant_down = if !need_q8 {
                lw.w_ffn_down.nvfp4_w4a4_prequant_layout(kernels, total_m, sk_scratch)
            } else {
                None
            };
            let fused_gu_swiglu = prequant_down.is_some()
                && matches!(&lw.w_ffn_gu, Df2FfnGu::Fused(w)
                    if w.can_fused_gu_swiglu_bf16_sm121a(kernels, total_m, inter, sk_scratch));
            let fused_gu_nvfp4 = false;
            let gu_mode = if fused_gu_swiglu { 3 } else { 1 };
            let fused_gu = match &lw.w_ffn_gu {
                Df2FfnGu::Fused(w) => {
                    w.launch_prequant_w4a4(
                        kernels,
                        stream,
                        gu_x_bf16,
                        conv_q8,
                        conv_ds,
                        self.d_blk_ffn_gu.ptr(),
                        total_m,
                        gu_mode,
                        0.0,
                        0,
                        true,
                        sk_scratch,
                    )?;
                    true
                }
                Df2FfnGu::Split { w_gate, w_up } => {
                    w_gate.launch_prequant_w4a4(
                        kernels,
                        stream,
                        gu_x_bf16,
                        conv_q8,
                        conv_ds,
                        self.d_blk_ffn_gu.ptr(),
                        total_m,
                        1,
                        0.0,
                        0,
                        true,
                        sk_scratch,
                    )?;
                    w_up.launch_prequant_w4a4(
                        kernels,
                        stream,
                        gu_x_bf16,
                        conv_q8,
                        conv_ds,
                        self.d_blk_ffn_up.ptr(),
                        total_m,
                        1,
                        0.0,
                        0,
                        true,
                        sk_scratch,
                    )?;
                    false
                }
            };
            if let Some((x_fp4_ptr, x_sf_ptr)) = prequant_down {
                let m_pad8 = (total_m + 7) & !7;
                let n_b64_ff = inter / 64;
                let q_threads = if n_b64_ff <= 128 {
                    128u32
                } else if n_b64_ff <= 256 {
                    256u32
                } else {
                    320u32
                };
                if fused_gu_nvfp4 {
                    // `w_ffn_gu` (`mode = 7`) already quantized `SwiGLU` directly into `d_blk_ffn_gu`!
                } else if fused_gu_swiglu {
                    let mut qa = QscQuantXArgs {
                        x_bf16: self.d_blk_ffn_gu.ptr(),
                        x_q8: x_fp4_ptr,
                        x_ds: x_sf_ptr,
                        rows: total_m as i32,
                        cols: inter as i32,
                    };
                    unsafe {
                        kernels.launch(
                            "qsc_quant_x_nvfp4_sm120",
                            &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                            &mut qa,
                        )?;
                    }
                } else {
                    let mut sw_fp4 = GlimmerElemArgs {
                        sub_in: self.d_blk_ffn_gu.ptr(),
                        post_norm_w: if fused_gu { 0 } else { self.d_blk_ffn_up.ptr() },
                        out_q8: x_fp4_ptr,
                        out_ds: x_sf_ptr,
                        m: total_m as i32,
                        dim: inter as i32,
                        tap_or_flags: i32::from(fused_gu),
                        ..Default::default()
                    };
                    unsafe {
                        kernels.launch(
                            "gl_swiglu_quant_nvfp4_sm120",
                            &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], stream, use_pdl),
                            &mut sw_fp4,
                        )?;
                    }
                }
            } else {
                let mut sw = GlimmerElemArgs {
                    sub_in: self.d_blk_ffn_gu.ptr(),
                    post_norm_w: if fused_gu { 0 } else { self.d_blk_ffn_up.ptr() },
                    out_bf16: self.d_blk_ffn_bf16.ptr(),
                    out_q8: ffn_q8,
                    out_ds: ffn_ds,
                    m: total_m as i32,
                    dim: inter as i32,
                    tap_or_flags: i32::from(fused_gu),
                    ..Default::default()
                };
                let sw_gx = if !need_q8 && (inter & 3) == 0 && inter > 256 {
                    (inter as u32).div_ceil(1024)
                } else {
                    (inter as u32).div_ceil(256)
                };
                unsafe {
                    kernels.launch(
                        "gl_swiglu_q8",
                        &pdl_cfg([sw_gx, total_m as u32, 1], [256, 1, 1], stream, use_pdl),
                        &mut sw,
                    )?;
                }
            }
            let down_x_bf16 = if prequant_down.is_some() {
                u64::MAX
            } else {
                self.d_blk_ffn_bf16.ptr()
            };
            let down_sk = if fused_gu_nvfp4 {
                Some((self.d_blk_ffn_gu.ptr(), self.d_blk_ffn_gu.len()))
            } else {
                sk_scratch
            };
            let bf16_down = allow_w4a4_df2_attn
                && lw.w_ffn_down.nvfp4_rep_sm120
                && !need_q8
                && env_flag("LUNATIC_DF2_BF16_SUB");
            lw.w_ffn_down.launch_prequant_w4a4(
                kernels,
                stream,
                down_x_bf16,
                ffn_q8,
                ffn_ds,
                self.d_blk_sub_out.ptr(),
                total_m,
                if bf16_down { 0 } else { 1 },
                0.0,
                0,
                true,
                down_sk,
            )?;

            let next_norm = if il + 1 < n_layer {
                self.layers[il + 1].attn_norm.ptr()
            } else {
                self.out_norm.ptr()
            };
            let mut fc1 = GlimmerDf2Args {
                p0: self.d_blk_sub_out.ptr(),
                p1: self.d_blk_dyn.ptr(),
                p2: lw.ffn_conv_base.ptr(),
                p3: self.d_blk_h.ptr(),
                p4: next_norm,
                p5: self.d_blk_xn_bf16.ptr(),
                p6: xn_q8,
                p7: xn_ds,
                i0: total_m as i32,
                i1: h as i32,
                i2: if bf16_down { 1 | 2 } else { 1 },
                i3: gsz,
                i4: block_w as i32,
                f0: self.cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_df2_dyn_conv2_q8",
                    &pdl_cfg([total_m as u32, 1, 1], [conv1_threads, 1, 1], stream, use_pdl),
                    &mut fc1,
                )?;
            }
        }

        // Project all `[B * W]` rows in one aligned GEMM wave; Top-16 & Viterbi index `bi * block_w + 1 + step`.
        let (lm_head, sl_ids_ptr, sl_len) = match &self.shortlist {
            Some(sl) => (&sl.w_short, sl.d_sl_ids.ptr(), sl.total_len),
            None => (target_w_out, 0u64, target_w_out.rows),
        };
        let allow_w4a4_head = Self::allow_w4a4_head(kernels);
        let bf16_head = total_m >= 128
            && allow_w4a4_head
            && lm_is_rep
            && !need_q8
            && (sl_len & 3) == 0
            && env_flag("LUNATIC_DF2_BF16_HEAD");
        lm_head.launch_prequant_w4a4(
            kernels,
            stream,
            self.d_blk_xn_bf16.ptr(),
            if need_q8 { self.d_blk_xn_q8.ptr() } else { 0 },
            if need_q8 { self.d_blk_xn_ds.ptr() } else { 0 },
            self.d_logits.ptr(),
            total_m,
            if bf16_head { 0 } else { 1 },
            0.0,
            0,
            allow_w4a4_head,
            sk_scratch,
        )?;
        self.w_sel_hidden.launch_df2_q8_splitk(
            kernels,
            stream,
            self.d_blk_xn_bf16.ptr(),
            xn_q8,
            xn_ds,
            self.d_sel_h.ptr(),
            total_m,
            sk_scratch,
        )?;

        let chunk_cap = if bf16_head {
            16
        } else if total_m >= 128 && !env_flag("LUNATIC_DF2_TOPK_CHUNKS32") {
            4
        } else {
            DF2_TOPK_CHUNKS
        };
        let n_chunks = chunk_cap.min(sl_len.div_ceil(32).max(1));
        let top_k = self.cfg.selector_top_k as i32;
        let total_steps = b * steps;
        let mut t1 = GlimmerDf2Args {
            p0: self.d_logits.ptr(),
            p1: sl_ids_ptr,
            p2: self.d_part_vals.ptr(),
            p3: self.d_part_ids.ptr(),
            i0: steps as i32,
            i1: sl_len as i32,
            i2: n_chunks as i32,
            i3: top_k,
            i4: (block_w as i32) | if bf16_head { 0x10000 } else { 0 },
            f0: self.cfg.logit_scale,
            f1: self.cfg.final_logit_softcapping,
            ..Default::default()
        };
        let mut t2 = GlimmerDf2Args {
            p0: self.d_part_vals.ptr(),
            p1: self.d_part_ids.ptr(),
            p2: self.d_top_vals.ptr(),
            p3: self.d_top_ids.ptr(),
            i0: total_steps as i32,
            i2: n_chunks as i32,
            i3: top_k,
            ..Default::default()
        };
        let use_viterbi = std::env::var("LUNATIC_GLIMMER_VITERBI")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let viterbi_gamma: f32 = std::env::var("LUNATIC_GLIMMER_VITERBI_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.20f32)
            .clamp(0.0, 1.0);

        unsafe {
            kernels.launch(
                "gl_df2_topk16_stage1",
                &pdl_cfg([n_chunks as u32, steps as u32, b as u32], [256, 1, 1], stream, use_pdl),
                &mut t1,
            )?;
            kernels.launch(
                "gl_df2_topk16_stage2",
                &pdl_cfg([total_steps as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                &mut t2,
            )?;
            if let Some((masks_ptr, tree_nodes)) = dst_tree_masks {
                let default_tree_temp = if self.cfg.logit_scale < 0.5 {
                    2.0
                } else if matches!(kernels.sm, Sm::Sm121a) {
                    0.65
                } else {
                    0.5
                };
                let tree_temp: f32 = std::env::var("LUNATIC_GLIMMER_TREE_TEMP")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(default_tree_temp);
                let (beta0, beta_deep, log_gamma) = Self::tree_calibration_params();
                let mut trans_args = GlimmerDf2Args {
                    p0: batch_anc_ptr,
                    p1: self.d_sel_h.ptr(),
                    p2: self.pred_book.ptr(),
                    p3: self.succ_book.ptr(),
                    p5: self.d_top_ids.ptr(),
                    p8: self.d_trans.ptr(),
                    i0: steps as i32,
                    i1: self.cfg.selector_rank as i32,
                    i2: top_k,
                    i3: block_w as i32,
                    i4: 1,
                    f0: beta0,
                    f1: beta_deep,
                    ..Default::default()
                };
                kernels.launch(
                    "gl_df2_transitions",
                    &pdl_cfg([16, steps as u32, b as u32], [256, 1, 1], stream, use_pdl),
                    &mut trans_args,
                )?;
                let mut stree = GlimmerDf2Args {
                    p0: batch_anc_ptr,
                    p4: self.d_top_vals.ptr(),
                    p5: self.d_top_ids.ptr(),
                    p6: self.d_out_block.ptr(),
                    p7: self.d_tree_parents.ptr(),
                    p8: masks_ptr,
                    p9: self.d_trans.ptr(),
                    i0: steps as i32,
                    i2: top_k,
                    i3: tree_nodes as i32,
                    f0: tree_temp,
                    f1: log_gamma,
                    ..Default::default()
                };
                kernels.launch(
                    "gl_df2_selector_tree_batched",
                    &pdl_cfg([b as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                    &mut stree,
                )?;
            } else if use_viterbi {
                let mut trans_args = GlimmerDf2Args {
                    p0: batch_anc_ptr,
                    p1: self.d_sel_h.ptr(),
                    p2: self.pred_book.ptr(),
                    p3: self.succ_book.ptr(),
                    p5: self.d_top_ids.ptr(),
                    p8: self.d_trans.ptr(),
                    i0: steps as i32,
                    i1: self.cfg.selector_rank as i32,
                    i2: top_k,
                    i3: block_w as i32,
                    ..Default::default()
                };
                kernels.launch(
                    "gl_df2_transitions",
                    &pdl_cfg([16, steps as u32, b as u32], [256, 1, 1], stream, use_pdl),
                    &mut trans_args,
                )?;
                let mut svit = GlimmerDf2Args {
                    p0: batch_anc_ptr,
                    p4: self.d_top_vals.ptr(),
                    p5: self.d_top_ids.ptr(),
                    p6: self.d_out_block.ptr(),
                    p8: self.d_trans.ptr(),
                    i0: steps as i32,
                    i2: top_k,
                    i3: block_w as i32,
                    f0: viterbi_gamma,
                    ..Default::default()
                };
                kernels.launch(
                    "gl_df2_selector_viterbi",
                    &pdl_cfg([b as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                    &mut svit,
                )?;
            } else {
                let mut swalk = GlimmerDf2Args {
                    p0: batch_anc_ptr,
                    p1: self.d_sel_h.ptr(),
                    p2: self.pred_book.ptr(),
                    p3: self.succ_book.ptr(),
                    p4: self.d_top_vals.ptr(),
                    p5: self.d_top_ids.ptr(),
                    p6: self.d_out_block.ptr(),
                    i0: steps as i32,
                    i1: self.cfg.selector_rank as i32,
                    i2: top_k,
                    i3: block_w as i32,
                    f0: 1.0,
                    ..Default::default()
                };
                kernels.launch(
                    "gl_df2_selector_walk",
                    &pdl_cfg([b as u32, 1, 1], [256, 1, 1], stream, use_pdl),
                    &mut swalk,
                )?;
            }
        }
        Ok(self.d_out_block.ptr())
    }

    pub fn read_proposed_batch_flat(&self, total_m: usize, out_flat: &mut Vec<u32>) -> Result<()> {
        ensure!(
            (1..=self.max_batch_rows).contains(&total_m),
            "read_proposed_batch_flat total_m={total_m} out of 1..={}",
            self.max_batch_rows
        );
        out_flat.resize(total_m, 0);
        self.d_out_block
            .read(0, bytemuck::cast_slice_mut(&mut out_flat[..total_m]))?;
        Ok(())
    }

    pub fn read_proposed_tree_batch(
        &self,
        total_m: usize,
        out_cand: &mut Vec<u32>,
        out_parents: &mut Vec<u32>,
    ) -> Result<()> {
        let cap = self.max_tree_batch_rows();
        ensure!(
            (1..=cap).contains(&total_m),
            "read_proposed_tree_batch total_m={total_m} out of 1..={cap}"
        );
        out_cand.resize(total_m, 0);
        out_parents.resize(total_m, 0);
        self.d_out_block
            .read(0, bytemuck::cast_slice_mut(&mut out_cand[..total_m]))?;
        self.d_tree_parents
            .read(0, bytemuck::cast_slice_mut(&mut out_parents[..total_m]))?;
        Ok(())
    }
}
