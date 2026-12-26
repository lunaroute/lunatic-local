//! Native Metal 4 / Vulkan `DFlash 2` Block-8 Speculative Drafter for Qwen 4 (`qwen4exp`).
//!
//! Supports `unsloth/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-*.gguf` (`general.architecture = "dflash"`
//! with `selector_hidden.weight` / `selector_predecessor.weight` / `selector_successor.weight`):
//! - 5 causal GQA-8 sliding-window (`SWA-2048`) layers with 2-tap grouped dynamic causal convolutions
//! - Taps target `attn_hc` mixed hidden states at `dflash.target_layers` (`[20, 24, 28, 32, 36]`)
//! - Lossless `49,152`-row `lm_head` shortlist (`45,056` static BPE/LaTeX/code prior + `4,096` dynamic UMA ring)
//! - Single pre-recorded Metal 4 `RecordedCmd` for `propose_block8` + low-rank bilinear Markov path walk
//!   (`0 MB` GPU wired codebook overhead; `< 15 us` CPU NEON decode of only the `1 + 16` candidate rows/step).

use anyhow::{ensure, Context, Result};
use gguf::Gguf;
use kernels::inkling::{pipe_kq_contig_m_spec_rows, PcQ8};
use kernels::qwen4::*;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::path::{Path, PathBuf};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

#[derive(Debug, Clone)]
pub struct Qwen4DFlash2Config {
    pub n_layer: usize,
    pub h: usize,
    pub inter: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub logit_scale: f32,
    pub sliding_window: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
}

impl Qwen4DFlash2Config {
    pub fn is_dflash2_gguf(g: &Gguf) -> bool {
        g.meta.get_str("general.architecture") == Some("dflash")
            && g.tensors.iter().any(|t| t.name == "selector_hidden.weight")
    }

    pub fn from_gguf(g: &Gguf, target_vocab: usize) -> Result<Self> {
        ensure!(
            Self::is_dflash2_gguf(g),
            "{} is not a Qwen4 DFlash2 GGUF (expected general.architecture=dflash + selector_hidden.weight)",
            g.path.display()
        );
        let m = &g.meta;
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
        let rope_dims = m.get_u32("dflash.rope.dimension_count").unwrap_or(hd as u32) as usize;
        let rope_base = m.get_f32("dflash.rope.freq_base").unwrap_or(10_000_000.0);
        let rms_eps = m.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let block_size = m.get_u32("dflash.block_size").unwrap_or(8) as usize;
        let conv_kernel = m.get_u32("dflash.conv_kernel_size").unwrap_or(2) as usize;
        let conv_group_size = m.get_u32("dflash.conv_group_size").unwrap_or(16) as usize;
        let selector_rank = m.get_u32("dflash.selector_rank").unwrap_or(256) as usize;
        let selector_top_k = m.get_u32("dflash.selector_top_k").unwrap_or(16) as usize;
        let logit_scale = m.get_f32("dflash.logit_scale").unwrap_or(1.0);
        let sliding_window = m.get_u32("dflash.attention.sliding_window").unwrap_or(2048) as usize;
        let target_layers: Vec<usize> = m
            .get_u32_array("dflash.target_layers")
            .context("missing dflash.target_layers")?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        ensure!(!target_layers.is_empty(), "invalid DFlash2 target_layers");
        // Neither `qwen4_ops.{comp,metal}` DF2 attention op hard-codes 8 any more: `DF2_ATTN_PREP`
        // places the V-noise plane at `(bs * kv_dim) >> 1` from `pc.a4`, and `DF2_ATTN_RING` reads
        // it at `bs * kv_dim2`. Glimmer 1.5's official assistant is block 16; other drafts are 8.
        ensure!(
            (2..=16).contains(&block_size),
            "unsupported DFlash2 dflash.block_size={block_size}: expected 2..=16"
        );
        ensure!(
            conv_kernel > 0 && conv_group_size > 0 && h % conv_group_size == 0,
            "invalid DFlash2 conv_group_size={conv_group_size} for h={h}"
        );
        let mask_token_id = m
            .get_u32("tokenizer.ggml.mask_token_id")
            .or_else(|| m.get_u32("dflash.mask_token_id"))
            .unwrap_or(248_077)
            .min(target_vocab.saturating_sub(1) as u32);

        Ok(Self {
            n_layer,
            h,
            inter,
            nh,
            nkv,
            hd,
            rope_dims,
            rope_base,
            rms_eps,
            block_size,
            conv_kernel,
            conv_group_size,
            selector_rank,
            selector_top_k,
            logit_scale,
            sliding_window,
            target_layers,
            mask_token_id,
        })
    }

    #[inline]
    pub fn conv_groups(&self) -> usize {
        self.h / self.conv_group_size
    }

    #[inline]
    pub fn dyn_dim(&self) -> usize {
        2 * self.conv_kernel * self.conv_groups()
    }
}

/// Auto-discover a sibling or `MTP/` Qwen4 `DFlash2` GGUF next to `model_path`.
pub fn discover_qwen4_dflash2(model_path: &Path, explicit_draft: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit_draft {
        if p.is_file() {
            if let Ok(dg) = Gguf::open(p) {
                if Qwen4DFlash2Config::is_dflash2_gguf(&dg) {
                    return Some(p.to_path_buf());
                }
            }
        }
        return None;
    }
    if let Ok(ov) = std::env::var("LUNATIC_QWEN4_DFLASH") {
        if !ov.is_empty() {
            let p = PathBuf::from(ov);
            if p.is_file() {
                if let Ok(dg) = Gguf::open(&p) {
                    if Qwen4DFlash2Config::is_dflash2_gguf(&dg) {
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
            let rank = |p: &Path| -> i32 {
                let n = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let mut r = 0i32;
                if n.contains("inco") {
                    r += 40;
                }
                if n.contains("dflash2") || n.contains("dflash-2") || n.contains("dflash_2") {
                    r += 20;
                }
                if n.contains("bf16") || n.contains("f16") {
                    r += 8;
                } else if n.contains("q8_0") || n.contains("q8") {
                    r += 7;
                } else if n.contains("q6_k") || n.contains("q6") {
                    r += 6;
                } else if n.contains("q5_k") || n.contains("q5") {
                    r += 5;
                } else if n.contains("q4_k") || n.contains("q4") {
                    r += 4;
                }
                r
            };
            rank(b).cmp(&rank(a)).then_with(|| a.cmp(b))
        });
        for c in cands {
            if let Ok(dg) = Gguf::open(&c) {
                if Qwen4DFlash2Config::is_dflash2_gguf(&dg) {
                    return Some(c);
                }
            }
        }
    }
    None
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
}

fn alloc_f32(keep: &mut Vec<Buf>, gpu: &Gpu, n: usize) -> Result<usize> {
    let b = gpu.alloc((n.max(1) * 4) as u64)?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let b = gpu.alloc((data.len().max(1) * 4) as u64)?;
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data))?;
    }
    keep.push(b);
    Ok(keep.len() - 1)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn mm_fmt_df2(c: Canonical) -> Result<u32> {
    Ok(kernels::qwen4::canonical_mm_fmt(c))
}

#[derive(Clone, Copy)]
struct Df2W {
    ci: usize,
    pi: usize,
    fmt: u32,
    k: u32,
    rows: u32,
}

impl Df2W {
    fn upload(gpu: &Gpu, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str, glimmer: bool) -> Result<Self> {
        let e = sc.tensor(name).with_context(|| format!("DFlash2 sidecar missing {name}"))?;
        let cb = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
        keep.push(cb);
        let ci = keep.len() - 1;
        let pi = if e.params_len > 0 {
            let pb = if glimmer && e.canonical == Canonical::Q4K {
                #[cfg(target_os = "linux")]
                let params = crate::glimmer_xe::upload_params(gpu, sc, e)?;
                #[cfg(not(target_os = "linux"))]
                let params = kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?;
                params
            } else {
                kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?
            };
            keep.push(pb);
            keep.len() - 1
        } else {
            i_dummy
        };
        sc.advise_dontneed(e);
        Ok(Self {
            ci,
            pi,
            fmt: if glimmer && e.canonical == Canonical::Q4K && keep[pi].size * 2 == e.params_len {
                Q4_MM_Q4K_UNIFORM
            } else { mm_fmt_df2(e.canonical)? },
            k: e.dims[0] as u32,
            rows: e.dims[1] as u32,
        })
    }
}

struct HostCodebook {
    canon: Canonical,
    row_bytes: usize,
    rank: usize,
    raw: Vec<u8>,
}

impl HostCodebook {
    fn from_gguf(g: &Gguf, name: &str, expected_rank: usize) -> Result<Self> {
        let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
        let canon = Canonical::from_ggml(t.ty.context("unknown codebook type")?).context("unmapped codebook type")?;
        let rank = t.dims[0] as usize;
        ensure!(rank == expected_rank, "{name} rank {rank} != expected {expected_rank}");
        let row_bytes = (rank / canon.block_elems() as usize) * canon.block_bytes() as usize;
        let raw = g.tensor_bytes(name)?.to_vec();
        Ok(Self { canon, row_bytes, rank, raw })
    }

    #[inline]
    fn decode_row(&self, tok: u32, dst: &mut [f32]) {
        let off = (tok as usize) * self.row_bytes;
        if off + self.row_bytes <= self.raw.len() {
            dequant_row(self.canon, &self.raw[off..off + self.row_bytes], &mut dst[..self.rank]);
        } else {
            dst[..self.rank].fill(0.0);
        }
    }
}

struct Df2Shortlist {
    i_codes: usize,
    i_params: usize,
    i_sl_ids: usize,
    codes_row: usize,
    params_row: usize,
    static_len: usize,
    dyn_cap: usize,
    dyn_cursor: usize,
    d2t: Vec<u32>,
    t2d: Vec<u32>,
}

struct CommitLayerPipes {
    p_k_sm: usize,
    p_k_lg: usize,
    p_v_sm: usize,
    p_v_lg: usize,
    p_kv_commit: usize,
    k_rows: u32,
    k_k: u32,
}

/// Best-first rooted verification tree (`1..=8` nodes in topological order `parents[m] < m`,
/// combining `DFlash-2` bilinear Markov branches with optional `ShadowBurstDrafter` Prompt-Lookup branches).
#[derive(Debug, Clone, Default)]
pub struct Df2DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<u8>,
    pub depths: Vec<u8>,
    pub anc_masks: Vec<u8>,
    pub cum_probs: Vec<f32>,
    pub is_linear: bool,
    pub raw_pred_acc: f32,
}

impl Df2DraftTree {
    pub fn clear_with_root(&mut self, root_tok: u32) {
        self.tokens.clear();
        self.parents.clear();
        self.depths.clear();
        self.anc_masks.clear();
        self.cum_probs.clear();
        self.tokens.push(root_tok);
        self.parents.push(0);
        self.depths.push(0);
        self.anc_masks.push(1);
        self.cum_probs.push(1.0);
        self.is_linear = true;
        self.raw_pred_acc = 0.0;
    }

    /// Pack `(tree_parents, tree_depths, tree_masks_lo, tree_masks_hi)` for `frame[8..12]`,
    /// padding unused slots `len..b_m` as isolated depth-1 children of root `0`.
    pub fn pack_frame_words(&self, b_m: usize) -> (u32, u32, u32, u32) {
        let n = self.tokens.len().min(8);
        let cap = b_m.clamp(n, 8);
        let mut p_u32 = 0u32;
        let mut d_u32 = 0u32;
        let mut m_lo = 0u32;
        let mut m_hi = 0u32;
        for m in 0..cap {
            let (par, dep, msk) = if m < n {
                (self.parents[m] as u32 & 7, self.depths[m] as u32 & 7, self.anc_masks[m] as u32)
            } else {
                (0u32, 1u32, 1u32 | (1u32 << m))
            };
            p_u32 |= par << (m * 4);
            d_u32 |= dep << (m * 4);
            if m < 4 {
                m_lo |= msk << (m * 8);
            } else {
                m_hi |= msk << ((m - 4) * 8);
            }
        }
        (p_u32, d_u32, m_lo, m_hi)
    }
}

pub struct Qwen4DFlash2Gpu {
    pub cfg: Qwen4DFlash2Config,
    pub max_commit: usize,
    pub sl_len: usize,
    pub normal_rope: bool,
    _sc: Sidecar,
    pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    // Context commit pipes (`taps_f16 [N, n_taps*H]` -> `k_rings`, `v_rings`)
    p_fc_sm: usize,
    p_fc_lg: usize,
    fc_rows: u32,
    fc_k: u32,
    p_enc_norm: usize,
    commit_layers: Vec<CommitLayerPipes>,
    // Pre-recorded single-submit `propose_block8` command buffer!
    cmd_propose: RecordedCmd,
    // Pre-recorded small-N (`1..=8`) verify tap-commit command buffers!
    cmd_commit_small: Vec<Option<RecordedCmd>>,
    // Key buffer indices in `keep`
    pub i_taps_f16: usize,
    i_commit_frame: usize,
    i_propose_frame: usize,
    i_anchor_emb: usize,
    i_sel_h_out: usize,
    i_top_vals: usize,
    i_top_ids: usize,
    pub k_ring_idxs: Vec<usize>,
    pub v_ring_idxs: Vec<usize>,
    // Host-resident Markov codebooks (`0 MB` GPU wired memory!) + shortlist
    pred_book: HostCodebook,
    succ_book: HostCodebook,
    shortlist: Option<Df2Shortlist>,
    // Scratch vectors for `< 15 us` CPU Markov walk
    top_vals_host: Vec<f32>,
    top_ids_host: Vec<u32>,
    sel_h_host: Vec<f32>,
}

impl Qwen4DFlash2Gpu {
    pub fn open(
        draft_path: &Path,
        g_tgt: &Gguf,
        sc_tgt: &Sidecar,
        gpu: &Gpu,
        max_commit: usize,
    ) -> Result<Self> {
        let xe_glimmer = g_tgt.meta.get_str("general.architecture") == Some("muse-glimmer");
        Self::open_impl(draft_path, g_tgt, sc_tgt, gpu, max_commit, xe_glimmer)
    }

    pub(crate) fn open_impl(
        draft_path: &Path, g_tgt: &Gguf, sc_tgt: &Sidecar, gpu: &Gpu, max_commit: usize, xe_glimmer: bool,
    ) -> Result<Self> {
        ensure!(
            gpu.coopmat.supported,
            "Qwen4 DFlash2 GPU engine requires hardware simdgroup_matrix / cooperative matrix support"
        );
        let dg = Gguf::open(draft_path)?;
        let qsc_path = draft_path.with_extension("qsc");
        let align = if cfg!(target_os = "macos") { 16384 } else { 4096 };
        let dsc = match Sidecar::open(&qsc_path) {
            Ok(s) if !s.needs_rebuild(&dg) => s,
            _ => {
                eprintln!("building DFlash2 sidecar {}...", qsc_path.display());
                sidecar::build(&dg, &qsc_path, align)?;
                Sidecar::open(&qsc_path)?
            }
        };

        let lm_ent = sc_tgt
            .tensor("output.weight")
            .or_else(|| sc_tgt.tensor("token_embd.weight"))
            .context("target sidecar missing output.weight")?;
        let full_vocab = lm_ent.rows as usize;
        let mut cfg = Qwen4DFlash2Config::from_gguf(&dg, full_vocab)?;
        let flint = g_tgt.meta.get_u32("flint.block_count").is_some();
        if !xe_glimmer && cfg.block_size != 8 {
            anyhow::ensure!(
                false,
                "unsupported DFlash2 dflash.block_size={}: the DFlash2 attention kernels are fixed to block_size=8",
                cfg.block_size
            );
        }
        // The official assistant uses split-half RoPE, unlike its target (see glimmer/dflash.metal).
        let normal_rope = !xe_glimmer && g_tgt.meta.get_str("general.architecture") == Some("muse-glimmer");
        if xe_glimmer {
            ensure!(cfg.h == 6656 && cfg.inter == 19968 && cfg.n_layer == 5 && cfg.nh == 32 && cfg.nkv == 8
                && cfg.hd == 128 && cfg.block_size == 16 && cfg.target_layers == [2, 14, 26, 38, 50]
                && cfg.mask_token_id == 201818 && cfg.selector_rank == 256 && cfg.selector_top_k == 16
                && cfg.conv_kernel == 2 && cfg.conv_group_size == 16 && cfg.sliding_window == 2048
                && full_vocab == 202048 && dg.vocab.tokens == g_tgt.vocab.tokens
                && dg.meta.get_bool("dflash.attention.causal") == Some(false),
                "expected a matching Glimmer 1.5 DFlash2 draft and target vocabulary");
        } else if let Some(bs_ov) = std::env::var("LUNATIC_DFLASH2_BS").ok().and_then(|s| s.parse::<usize>().ok()) {
            if bs_ov >= 2 && bs_ov <= cfg.block_size {
                cfg.block_size = bs_ov;
            }
        } else if normal_rope && gpu.coop_mat_i8_rdna3 && cfg.block_size > 8 {
            // On AMD RDNA 3/3.5 UMA, block_size=8 matches Meta's native-int4 `dflash_n_draft=7`
            // (cuts propose from 34.6ms -> 27.6ms AND raises acceptance by avoiding noisy tail positions).
            cfg.block_size = 8;
        }
        let kv_commit_flags = 1u32 | if normal_rope { 2u32 } else { 0u32 };
        let noncausal = dg.meta.get_bool("dflash.attention.causal") == Some(false);
        if flint {
            ensure!(cfg.h == 2048 && cfg.inter == 6144 && cfg.n_layer == 5 && cfg.nh == 32 && cfg.nkv == 8
                && cfg.hd == 128 && cfg.block_size == 8 && cfg.target_layers == [6, 16, 27, 37, 47]
                && cfg.mask_token_id == 150019 && cfg.selector_rank == 256 && cfg.selector_top_k == 16
                && cfg.conv_kernel == 2 && cfg.conv_group_size == 16 && cfg.sliding_window == 2048
                && full_vocab == 150144 && dg.vocab.tokens == g_tgt.vocab.tokens,
                "expected a matching Flint-DFlash2 draft and target vocabulary");
        }
        let h = cfg.h;
        let inter = cfg.inter;
        let nh = cfg.nh;
        let nkv = cfg.nkv;
        let hd = cfg.hd;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let bs = cfg.block_size;
        let steps = bs - 1;
        let dyn_dim = cfg.dyn_dim();
        let rank = cfg.selector_rank;
        let top_k = cfg.selector_top_k;
        let win = cfg.sliding_window;
        let n_taps = cfg.target_layers.len();
        let max_commit = max_commit.max(bs);

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let i_dummy = alloc_f32(&mut keep, gpu, 16)?;
        let i_tab = {
            let tab = kernels::tables_u32();
            let b = gpu.alloc((tab.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&tab))?;
            keep.push(b);
            keep.len() - 1
        };

        // Upload DFlash2 weights
        let upload = |keep: &mut Vec<Buf>, name: &str| Df2W::upload(gpu, &dsc, keep, i_dummy, name, xe_glimmer);
        let w_fc = upload(&mut keep, "fc.weight")?;
        let enc_norm_name = if dg.tensors.iter().any(|t| t.name == "enc.output_norm.weight") {
            "enc.output_norm.weight"
        } else {
            "hidden_norm.weight"
        };
        let i_enc_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(&dg, enc_norm_name)?)?;
        let i_out_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(&dg, "output_norm.weight")?)?;
        let w_sel_h = upload(&mut keep, "selector_hidden.weight")?;

        struct LayerW {
            i_attn_norm: usize,
            i_ffn_norm: usize,
            i_attn_conv_base: usize,
            w_attn_conv_proj: Df2W,
            w_q: Df2W,
            w_k: Df2W,
            w_v: Df2W,
            w_out: Df2W,
            i_qk_norms: usize,
            i_k_norm: usize,
            i_ffn_conv_base: usize,
            w_ffn_conv_proj: Df2W,
            w_gate: Df2W,
            w_up: Df2W,
            w_down: Df2W,
        }
        let mut lws = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(&dg, &p("attn_norm.weight"))?)?;
            let i_ffn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(&dg, &p("ffn_norm.weight"))?)?;
            let i_attn_conv_base = upload_f32(&mut keep, gpu, &dequant_gguf_f32(&dg, &p("attn_conv_base"))?)?;
            let w_attn_conv_proj = upload(&mut keep, &p("attn_conv_proj.weight"))?;
            let w_q = upload(&mut keep, &p("attn_q.weight"))?;
            let w_k = upload(&mut keep, &p("attn_k.weight"))?;
            let w_v = upload(&mut keep, &p("attn_v.weight"))?;
            let w_out = upload(&mut keep, &p("attn_output.weight"))?;
            let qn = dequant_gguf_f32(&dg, &p("attn_q_norm.weight"))?;
            let kn = dequant_gguf_f32(&dg, &p("attn_k_norm.weight"))?;
            let mut qkn = qn;
            qkn.extend_from_slice(&kn);
            let i_qk_norms = upload_f32(&mut keep, gpu, &qkn)?;
            let i_k_norm = upload_f32(&mut keep, gpu, &kn)?;
            let i_ffn_conv_base = upload_f32(&mut keep, gpu, &dequant_gguf_f32(&dg, &p("ffn_conv_base"))?)?;
            let w_ffn_conv_proj = upload(&mut keep, &p("ffn_conv_proj.weight"))?;
            let w_gate = upload(&mut keep, &p("ffn_gate.weight"))?;
            let w_up = upload(&mut keep, &p("ffn_up.weight"))?;
            let w_down = upload(&mut keep, &p("ffn_down.weight"))?;
            lws.push(LayerW {
                i_attn_norm,
                i_ffn_norm,
                i_attn_conv_base,
                w_attn_conv_proj,
                w_q,
                w_k,
                w_v,
                w_out,
                i_qk_norms,
                i_k_norm,
                i_ffn_conv_base,
                w_ffn_conv_proj,
                w_gate,
                w_up,
                w_down,
            });
        }

        // Load host-side Markov codebooks (`0 MB` GPU wired memory!) and release DFlash2 GGUF mmap pages
        let pred_book = HostCodebook::from_gguf(&dg, "selector_predecessor.weight", rank)?;
        let succ_book = HostCodebook::from_gguf(&dg, "selector_successor.weight", rank)?;
        dg.advise_dontneed();
        dsc.advise_dontneed_all();

        // Build target `lm_head` shortlist (`98,304` default on >=28 GiB heap Macs like M5 Pro 48/64 GB & M5 Max,
        // `49,152` on <=24 GiB, ranked across ALL 248,320 vocab tokens by trained `selector_predecessor`/`selector_successor` L2 norm;
        // `LUNATIC_DFLASH2_VOCAB=0` or `248320` selects the full 248K vocabulary).
        // Match Qwen's narrow draft-vocabulary subset (~96k low ids + trailing specials) on every
        // supported Mac; the ordered shortlist below keeps all common BPE tokens permanently draftable.
        let default_sl = 65_536usize;
        let req_sl: usize = match std::env::var("LUNATIC_DFLASH2_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
        {
            Some(0) => full_vocab,
            Some(v) => v,
            None => default_sl,
        };
        let codes_row = (lm_ent.codes_len / lm_ent.rows) as usize;
        let params_row = (lm_ent.params_len / lm_ent.rows) as usize;
        let lm_fmt = mm_fmt_df2(lm_ent.canonical)?;
        // NVFP4 uses the auxiliary binding for the target's global scale, not the IQ lookup table.
        let lm_aux = if flint && lm_ent.canonical == Canonical::Nvfp4 {
            let scale = crate::flint::read_weight_scale_scalar(g_tgt, "output.weight")?;
            upload_f32(&mut keep, gpu, &[scale])?
        } else { i_tab };
        let can_sl = req_sl >= 4096 && req_sl + 1024 < full_vocab && (codes_row & 3) == 0 && (params_row & 3) == 0;

        let (sl_len, i_lm_codes, i_lm_params, i_sl_ids, shortlist) = if can_sl {
            let short_cap = (req_sl & !63usize).min(full_vocab);
            let dyn_cap = 1024usize.min(short_cap / 8);
            let static_len = short_cap - dyn_cap;
            let src_codes = sc_tgt.codes(lm_ent);
            let src_params = sc_tgt.params(lm_ent);

            let mut t2d = vec![u32::MAX; full_vocab];
            let mut d2t = Vec::with_capacity(short_cap);
            let push_tok = |tid: usize, d2t: &mut Vec<u32>, t2d: &mut [u32], cap: usize| {
                if tid < full_vocab && t2d[tid] == u32::MAX && d2t.len() < cap {
                    t2d[tid] = d2t.len() as u32;
                    d2t.push(tid as u32);
                }
            };
            // Cover the whole natural-language/code tokenizer prefix (all low ids, like Qwen's
            // draft-vocabulary subset) plus the trailing special tokens; rank only the dynamic
            // tail slots from the Markov selector codebooks.
            for tid in full_vocab.saturating_sub(512)..full_vocab {
                push_tok(tid, &mut d2t, &mut t2d, static_len);
            }
            let low_end = static_len.saturating_sub(d2t.len()).min(full_vocab);
            for tid in 0..low_end {
                push_tok(tid, &mut d2t, &mut t2d, static_len);
            }

            // Score all remaining vocab tokens by trained Markov selector L2 norm (`pred_book` + `succ_book`)
            // weighted by ASCII/code/math + BPE frequency priors (matching CUDA `Qwen4DFlash2`!).
            let tok_strs = g_tgt.meta.get_str_array("tokenizer.ggml.tokens");
            let mut ascii_mask = vec![false; full_vocab];
            if let Some(ref strs) = tok_strs {
                for (tid, s) in strs.iter().enumerate().take(full_vocab) {
                    ascii_mask[tid] = s.chars().all(|ch| {
                        let u = ch as u32;
                        u < 128
                            || u == 0x0120
                            || u == 0x010A
                            || u == 0x0109
                            || (0x0391..=0x03C9).contains(&u)
                            || (0x2010..=0x203A).contains(&u)
                            || (0x2190..=0x22FF).contains(&u)
                            || (0x2500..=0x259F).contains(&u)
                    });
                }
            }
            let mut scores = vec![0.0f32; full_vocab];
            let n_thr = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8);
            let chunk_v = full_vocab.div_ceil(n_thr).max(1);
            let pb_ref = &pred_book;
            let sb_ref = &succ_book;
            let am_ref = &ascii_mask;
            std::thread::scope(|scope| {
                let mut rest = scores.as_mut_slice();
                let mut v0 = 0usize;
                while v0 < full_vocab {
                    let cnt = chunk_v.min(full_vocab - v0);
                    let (sl_out, next) = rest.split_at_mut(cnt);
                    rest = next;
                    let start_v = v0;
                    v0 += cnt;
                    scope.spawn(move || {
                        let mut pr = vec![0.0f32; rank];
                        let mut sr = vec![0.0f32; rank];
                        for i in 0..cnt {
                            let v = start_v + i;
                            pb_ref.decode_row(v as u32, &mut pr);
                            sb_ref.decode_row(v as u32, &mut sr);
                            let mut ss = 0.0f32;
                            for d in (0..rank).step_by(2) {
                                ss += pr[d] * pr[d] + sr[d] * sr[d];
                            }
                            let mut bonus = if v < 40_000 {
                                1.35f32
                            } else if v < 100_000 {
                                1.15f32
                            } else {
                                1.0f32
                            };
                            if am_ref[v] {
                                bonus *= 1.20f32;
                            }
                            sl_out[i] = ss.sqrt() * bonus;
                        }
                    });
                }
            });
            let mut cands: Vec<(u32, u32)> = (0..full_vocab)
                .filter(|&v| t2d[v] == u32::MAX)
                .map(|v| (scores[v].max(0.0).to_bits(), v as u32))
                .collect();
            let need_more = short_cap.saturating_sub(d2t.len());
            if need_more > 0 && !cands.is_empty() {
                let cmp = |a: &(u32, u32), b: &(u32, u32)| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1));
                if cands.len() > need_more {
                    cands.select_nth_unstable_by(need_more, cmp);
                    cands.truncate(need_more);
                }
                cands.sort_unstable_by(cmp);
                for &(_, tid) in &cands {
                    push_tok(tid as usize, &mut d2t, &mut t2d, short_cap);
                }
            }
            for tid in 0..full_vocab {
                if d2t.len() >= short_cap {
                    break;
                }
                push_tok(tid, &mut d2t, &mut t2d, short_cap);
            }

            let mut short_codes = vec![0u8; short_cap * codes_row];
            let mut short_params = vec![0u8; (short_cap * params_row).max(4)];
            for (slot, &tid) in d2t.iter().enumerate() {
                let t = tid as usize;
                short_codes[slot * codes_row..(slot + 1) * codes_row]
                    .copy_from_slice(&src_codes[t * codes_row..(t + 1) * codes_row]);
                if params_row > 0 {
                    short_params[slot * params_row..(slot + 1) * params_row]
                        .copy_from_slice(&src_params[t * params_row..(t + 1) * params_row]);
                }
            }
            let i_c = alloc_bytes(&mut keep, gpu, short_codes.len() as u64)?;
            gpu.write_buf(&keep[i_c], &short_codes)?;
            let i_p = alloc_bytes(&mut keep, gpu, short_params.len() as u64)?;
            if params_row > 0 {
                gpu.write_buf(&keep[i_p], &short_params)?;
            }
            let i_ids = alloc_bytes(&mut keep, gpu, (short_cap * 4) as u64)?;
            gpu.write_buf(&keep[i_ids], bytemuck::cast_slice(&d2t))?;

            (
                short_cap,
                i_c,
                i_p,
                i_ids,
                Some(Df2Shortlist {
                    i_codes: i_c,
                    i_params: i_p,
                    i_sl_ids: i_ids,
                    codes_row,
                    params_row,
                    static_len,
                    dyn_cap,
                    dyn_cursor: 0,
                    d2t,
                    t2d,
                }),
            )
        } else {
            let cb = kernels::upload_sidecar_stream(gpu, sc_tgt, lm_ent.codes_off, sc_tgt.codes(lm_ent))?;
            keep.push(cb);
            let i_c = keep.len() - 1;
            let i_p = if lm_ent.params_len > 0 {
                let pb = kernels::upload_sidecar_stream(gpu, sc_tgt, lm_ent.params_off, sc_tgt.params(lm_ent))?;
                keep.push(pb);
                keep.len() - 1
            } else {
                i_dummy
            };
            (full_vocab, i_c, i_p, i_dummy, None)
        };

        // Allocate DFlash2 KV rings + scratch buffers
        let mut k_ring_idxs = Vec::with_capacity(cfg.n_layer);
        let mut v_ring_idxs = Vec::with_capacity(cfg.n_layer);
        let ring_bytes = (win * kv_dim * 2) as u64;
        for _ in 0..cfg.n_layer {
            let ik = alloc_bytes(&mut keep, gpu, ring_bytes)?;
            let iv = alloc_bytes(&mut keep, gpu, ring_bytes)?;
            k_ring_idxs.push(ik);
            v_ring_idxs.push(iv);
        }

        let i_taps_f16 = alloc_bytes(&mut keep, gpu, (max_commit * n_taps * h * 2) as u64)?;
        let i_ctx_f32 = alloc_f32(&mut keep, gpu, max_commit * h)?;
        let i_ctx_f16 = alloc_bytes(&mut keep, gpu, (max_commit * h * 2) as u64)?;
        let i_ctx_k = alloc_f32(&mut keep, gpu, max_commit * kv_dim)?;
        let i_ctx_v = alloc_f32(&mut keep, gpu, max_commit * kv_dim)?;
        let i_commit_frame = alloc_f32(&mut keep, gpu, 4)?;

        let i_propose_frame = alloc_f32(&mut keep, gpu, 4)?;
        let i_anchor_emb = alloc_f32(&mut keep, gpu, h)?;
        let mask_emb_f32 = {
            let te = g_tgt
                .tensors
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .context("target GGUF missing token_embd.weight")?;
            let emb_canon = Canonical::from_ggml(te.ty.context("unknown emb type")?).context("unmapped emb type")?;
            let row_bytes = (h / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
            let all_emb = g_tgt.tensor_bytes("token_embd.weight")?;
            let mid = (cfg.mask_token_id as usize).min(full_vocab.saturating_sub(1));
            let mut mrow = vec![0.0f32; h];
            dequant_row(emb_canon, &all_emb[mid * row_bytes..(mid + 1) * row_bytes], &mut mrow);
            mrow
        };
        let i_mask_emb = upload_f32(&mut keep, gpu, &mask_emb_f32)?;
        let i_blk_res = alloc_f32(&mut keep, gpu, bs * h)?;
        let i_blk_norm_f16 = alloc_bytes(&mut keep, gpu, (bs * h * 2) as u64)?;
        let i_blk_conv_f16 = alloc_bytes(&mut keep, gpu, (bs * h * 2) as u64)?;
        let i_blk_dyn = alloc_f32(&mut keep, gpu, bs * dyn_dim)?;
        let i_blk_q = alloc_f32(&mut keep, gpu, bs * q_dim)?;
        let i_blk_k = alloc_f32(&mut keep, gpu, bs * kv_dim)?;
        let i_blk_v = alloc_f32(&mut keep, gpu, bs * kv_dim)?;
        let i_blk_kv_noise = alloc_bytes(&mut keep, gpu, (2 * bs * kv_dim * 2) as u64)?;
        let i_blk_attn_f16 = alloc_bytes(&mut keep, gpu, (bs * q_dim * 2) as u64)?;
        let i_blk_sub_f32 = alloc_f32(&mut keep, gpu, bs * h)?;
        let i_blk_gate = alloc_f32(&mut keep, gpu, bs * inter)?;
        let i_blk_up = alloc_f32(&mut keep, gpu, bs * inter)?;
        let i_blk_mid_f16 = alloc_bytes(&mut keep, gpu, (bs * inter * 2) as u64)?;
        let max_blk_k = h.max(inter).max(q_dim).max(n_taps * h);
        let i_blk_q8 = alloc_bytes(&mut keep, gpu, (bs * max_blk_k) as u64)?;
        let i_blk_sa = alloc_f32(&mut keep, gpu, bs * (max_blk_k / 32) * 2)?;
        let i_logits = alloc_f32(&mut keep, gpu, bs * sl_len)?;
        let i_sel_h_out = alloc_f32(&mut keep, gpu, bs * rank)?;
        let i_top_vals = alloc_f32(&mut keep, gpu, steps * top_k)?;
        let i_top_ids = alloc_f32(&mut keep, gpu, steps * top_k)?;
        let topk_parts: u32 = if sl_len >= 4096 {
            ((sl_len.div_ceil(2048)) as u32).clamp(16, 128)
        } else {
            0
        };
        let (i_topk_pvals, i_topk_pids) = if topk_parts > 0 {
            let n_cand = steps * (topk_parts as usize) * top_k;
            (alloc_f32(&mut keep, gpu, n_cand)?, alloc_f32(&mut keep, gpu, n_cand)?)
        } else {
            (i_dummy, i_dummy)
        };

        let kq_canon = |fmt: u32| -> Option<Canonical> {
            match fmt {
                Q4_MM_Q2K => Some(Canonical::Q2K),
                Q4_MM_Q3K => Some(Canonical::Q3K),
                Q4_MM_Q4K => Some(Canonical::Q4K),
                Q4_MM_Q5K => Some(Canonical::Q5K),
                Q4_MM_Q6K => Some(Canonical::Q6K),
                _ => None,
            }
        };

        // ---- 1. Context Commit Pipelines (`BN=8` Metal / `BN=16` Vulkan for verify `1..=8`, `BN=64` for prefill chunks) ----
        let d = &keep[i_dummy];
        let tab_b = &keep[i_tab];
        let bn_commit_sm: u32 = if cfg!(target_os = "macos") { 8 } else { 16 };
        let p_fc_sm = push_pipe(
            &mut pipes,
            pipe_q4_mm(gpu, w_fc.fmt, true, 0, 64, bn_commit_sm, &keep[w_fc.ci], &keep[w_fc.pi], &keep[i_taps_f16], &keep[i_ctx_f32], tab_b, d)?,
        );
        let p_fc_lg = push_pipe(
            &mut pipes,
            pipe_q4_mm(gpu, w_fc.fmt, true, 0, 64, 64, &keep[w_fc.ci], &keep[w_fc.pi], &keep[i_taps_f16], &keep[i_ctx_f32], tab_b, d)?,
        );
        let p_enc_norm = push_pipe(
            &mut pipes,
            pipe_q4_pf_op(gpu, PF_OP_RMS_NORM_F16, &keep[i_ctx_f32], d, &keep[i_enc_norm], &keep[i_ctx_f16], d, d)?,
        );
        let mut commit_layers = Vec::with_capacity(cfg.n_layer);
        for (il, lw) in lws.iter().enumerate() {
            let p_k_sm = push_pipe(
                &mut pipes,
                pipe_q4_mm(gpu, lw.w_k.fmt, true, 0, 64, bn_commit_sm, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_ctx_f16], &keep[i_ctx_k], tab_b, d)?,
            );
            let p_k_lg = push_pipe(
                &mut pipes,
                pipe_q4_mm(gpu, lw.w_k.fmt, true, 0, 64, 64, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_ctx_f16], &keep[i_ctx_k], tab_b, d)?,
            );
            let p_v_sm = push_pipe(
                &mut pipes,
                pipe_q4_mm(gpu, lw.w_v.fmt, true, 0, 64, bn_commit_sm, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_ctx_f16], &keep[i_ctx_v], tab_b, d)?,
            );
            let p_v_lg = push_pipe(
                &mut pipes,
                pipe_q4_mm(gpu, lw.w_v.fmt, true, 0, 64, 64, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_ctx_f16], &keep[i_ctx_v], tab_b, d)?,
            );
            let p_kv_commit = push_pipe(
                &mut pipes,
                pipe_q4_op(
                    gpu,
                    Q4_OP_DF2_KV_COMMIT,
                    1,
                    &keep[i_ctx_k],
                    &keep[i_ctx_v],
                    &keep[lw.i_k_norm],
                    &keep[k_ring_idxs[il]],
                    &keep[v_ring_idxs[il]],
                    &keep[i_commit_frame],
                )?,
            );
            commit_layers.push(CommitLayerPipes {
                p_k_sm,
                p_k_lg,
                p_v_sm,
                p_v_lg,
                p_kv_commit,
                k_rows: lw.w_k.rows,
                k_k: lw.w_k.k,
            });
        }

        // Pre-record `cmd_commit_small` for `n = 1..=bs` (reads `start_pos` from `i_commit_frame[0]`)!
        let kq_layout_c = |fmt: u32| -> Option<(u32, u32, u32)> {
            match fmt {
                Q4_MM_Q2K => Some((3, 64, 20)),
                Q4_MM_Q3K => Some((4, 96, 14)),
                Q4_MM_Q4K => Some((5, 128, 16)),
                Q4_MM_Q5K => Some((6, 160, 16)),
                Q4_MM_Q6K => Some((7, 192, 18)),
                _ => None,
            }
        };
        let mut cmd_commit_small = Vec::with_capacity(bs + 1);
        cmd_commit_small.push(None);
        for n in 1..=bs {
            let n32 = n as u32;
            let mut pushes: Vec<Vec<u8>> = Vec::new();
            let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::new();

            if cfg!(target_os = "macos") && n <= 4 && kq_canon(w_fc.fmt).is_some() && w_fc.k % 256 == 0 {
                let canon = kq_canon(w_fc.fmt).unwrap();
                let pq = push_pipe(
                    &mut pipes,
                    pipe_q4_op(gpu, Q4_OP_F16_TO_Q8, 1, &keep[i_taps_f16], &keep[i_blk_q8], &keep[i_blk_sa], d, d, d)?,
                );
                pushes.push(q4_op_push(Q4_OP_F16_TO_Q8, w_fc.k, 0, 0, 0, 0, 0.0, 0.0));
                meta.push((pq, w_fc.k / 256, n32, 1, false));
                let nb = w_fc.k / 256;
                let two = matches!(canon, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K) && w_fc.rows >= 1024;
                let p = push_pipe(
                    &mut pipes,
                    pipe_kq_contig_m_spec_rows(gpu, canon, n32, nb, two, &keep[w_fc.ci], &keep[w_fc.pi], &keep[i_blk_q8], &keep[i_blk_sa], &keep[i_ctx_f32])?,
                );
                let rows_per_wg = if two { 16 } else { 8 };
                pushes.push(bytemuck::bytes_of(&kernels::PcL4t { n_rows: w_fc.rows, n_blocks: nb }).to_vec());
                meta.push((p, w_fc.rows.div_ceil(rows_per_wg), 1, 1, true));
            } else if gpu.coop_mat_i8_rdna3 && kq_layout_c(w_fc.fmt).is_some() && w_fc.k % 256 == 0 {
                let (kq_fmt, cb, pb) = kq_layout_c(w_fc.fmt).unwrap();
                let has_asum = u32::from(w_fc.fmt == Q4_MM_Q4K);
                let pq = push_pipe(
                    &mut pipes,
                    pipe_q4_op(gpu, Q4_OP_F16_TO_Q8, 1, &keep[i_taps_f16], &keep[i_blk_q8], &keep[i_blk_sa], d, d, d)?,
                );
                pushes.push(q4_op_push(Q4_OP_F16_TO_Q8, w_fc.k, has_asum, 0, 0, 0, 0.0, 0.0));
                meta.push((pq, w_fc.k / 256, n32, 1, false));
                let nb = w_fc.k / 256;
                let bufs = [
                    &keep[w_fc.ci], &keep[w_fc.pi], &keep[i_blk_q8], &keep[i_blk_sa],
                    &keep[i_ctx_f32], &keep[i_ctx_f32], &keep[i_ctx_f32], &keep[i_ctx_f32],
                    &keep[i_ctx_f32], &keep[i_ctx_f32], &keep[i_ctx_f32], &keep[i_ctx_f32],
                ];
                let p = push_pipe(
                    &mut pipes,
                    gpu.new_pipe_sg(kernels::KQ_SPV, &bufs, 8, 256, &[(0, kq_fmt), (1, cb), (2, pb), (3, n32), (4, 1u32), (5, nb), (7, has_asum)], 32)?,
                );
                pushes.push(bytemuck::bytes_of(&kernels::PcL4t { n_rows: w_fc.rows, n_blocks: nb }).to_vec());
                meta.push((p, w_fc.rows.div_ceil(8), 1, 1, true));
            } else {
                let pc_fc = PcQ4Mm { m: w_fc.rows, n: n32, k: w_fc.k, split_k: 1, hc: 1 };
                pushes.push(bytemuck::bytes_of(&pc_fc).to_vec());
                meta.push((p_fc_sm, w_fc.rows.div_ceil(64), n32.div_ceil(bn_commit_sm), 1, false));
            }

            pushes.push(q4_op_push(PF_OP_RMS_NORM_F16, h as u32, 0, 0, 0, 0, cfg.rms_eps, 0.0));
            meta.push((p_enc_norm, 1, n32, 1, true));

            let use_metal_kq_kv = cfg!(target_os = "macos")
                && n <= 8
                && !lws.is_empty()
                && lws.iter().all(|lw| kq_canon(lw.w_k.fmt).is_some() && kq_canon(lw.w_v.fmt).is_some())
                && lws[0].w_k.k % 256 == 0;
            let use_kq_kv = gpu.coop_mat_i8_rdna3
                && !lws.is_empty()
                && kq_layout_c(lws[0].w_k.fmt).is_some()
                && lws[0].w_k.k % 256 == 0;
            if use_metal_kq_kv || use_kq_kv {
                let has_asum = if use_metal_kq_kv { 0 } else { u32::from(lws[0].w_k.fmt == Q4_MM_Q4K) };
                let pq = push_pipe(
                    &mut pipes,
                    pipe_q4_op(gpu, Q4_OP_F16_TO_Q8, 1, &keep[i_ctx_f16], &keep[i_blk_q8], &keep[i_blk_sa], d, d, d)?,
                );
                pushes.push(q4_op_push(Q4_OP_F16_TO_Q8, h as u32, has_asum, 0, 0, 0, 0.0, 0.0));
                meta.push((pq, (h / 256) as u32, n32, 1, true));
            }

            for (il, cl) in commit_layers.iter().enumerate() {
                if use_metal_kq_kv {
                    let lw = &lws[il];
                    let ck = kq_canon(lw.w_k.fmt).unwrap();
                    let cv = kq_canon(lw.w_v.fmt).unwrap();
                    let nb = lw.w_k.k / 256;
                    let pk = push_pipe(
                        &mut pipes,
                        pipe_kq_contig_m_spec_rows(gpu, ck, n32, nb, false, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_blk_q8], &keep[i_blk_sa], &keep[i_ctx_k])?,
                    );
                    let pv = push_pipe(
                        &mut pipes,
                        pipe_kq_contig_m_spec_rows(gpu, cv, n32, nb, false, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_blk_q8], &keep[i_blk_sa], &keep[i_ctx_v])?,
                    );
                    let pc_kv = bytemuck::bytes_of(&kernels::PcL4t { n_rows: cl.k_rows, n_blocks: nb }).to_vec();
                    pushes.push(pc_kv.clone());
                    meta.push((pk, cl.k_rows.div_ceil(8), 1, 1, true));
                    pushes.push(pc_kv);
                    meta.push((pv, cl.k_rows.div_ceil(8), 1, 1, false));
                } else if use_kq_kv {
                    let lw = &lws[il];
                    let (kq_fmt, cb, pb) = kq_layout_c(lw.w_k.fmt).unwrap();
                    let has_asum = u32::from(lw.w_k.fmt == Q4_MM_Q4K);
                    let nb = lw.w_k.k / 256;
                    let bufs_k = [
                        &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_blk_q8], &keep[i_blk_sa],
                        &keep[i_ctx_k], &keep[i_ctx_k], &keep[i_ctx_k], &keep[i_ctx_k],
                        &keep[i_ctx_k], &keep[i_ctx_k], &keep[i_ctx_k], &keep[i_ctx_k],
                    ];
                    let pk = push_pipe(
                        &mut pipes,
                        gpu.new_pipe_sg(kernels::KQ_SPV, &bufs_k, 8, 256, &[(0, kq_fmt), (1, cb), (2, pb), (3, n32), (4, 1u32), (5, nb), (7, has_asum)], 32)?,
                    );
                    let bufs_v = [
                        &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_blk_q8], &keep[i_blk_sa],
                        &keep[i_ctx_v], &keep[i_ctx_v], &keep[i_ctx_v], &keep[i_ctx_v],
                        &keep[i_ctx_v], &keep[i_ctx_v], &keep[i_ctx_v], &keep[i_ctx_v],
                    ];
                    let pv = push_pipe(
                        &mut pipes,
                        gpu.new_pipe_sg(kernels::KQ_SPV, &bufs_v, 8, 256, &[(0, kq_fmt), (1, cb), (2, pb), (3, n32), (4, 1u32), (5, nb), (7, has_asum)], 32)?,
                    );
                    let pc_kv = bytemuck::bytes_of(&kernels::PcL4t { n_rows: cl.k_rows, n_blocks: nb }).to_vec();
                    pushes.push(pc_kv.clone());
                    meta.push((pk, cl.k_rows.div_ceil(8), 1, 1, true));
                    pushes.push(pc_kv);
                    meta.push((pv, cl.k_rows.div_ceil(8), 1, 1, false));
                } else {
                    let pc_kv = PcQ4Mm { m: cl.k_rows, n: n32, k: cl.k_k, split_k: 1, hc: 1 };
                    pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
                    meta.push((cl.p_k_sm, cl.k_rows.div_ceil(64), n32.div_ceil(bn_commit_sm), 1, true));
                    pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
                    meta.push((cl.p_v_sm, cl.k_rows.div_ceil(64), n32.div_ceil(bn_commit_sm), 1, false));
                }
                pushes.push(q4_op_push(
                    Q4_OP_DF2_KV_COMMIT,
                    kv_commit_flags,
                    nkv as u32,
                    hd as u32,
                    win as u32,
                    0,
                    cfg.rms_eps,
                    cfg.rope_base,
                ));
                meta.push((cl.p_kv_commit, nkv as u32, n32, 1, true));
            }
            let items: Vec<Item> = meta
                .iter()
                .enumerate()
                .map(|(idx, &(pi, gx, gy, gz, bar))| Item::Dispatch3(&pipes[pi], &pushes[idx], gx, gy, gz, bar))
                .collect();
            cmd_commit_small.push(Some(gpu.record_items(&items)?));
        }

        // ---- 2. Single-Submit Pre-Recorded `propose_block8` Schedule (`BN=8` Metal, `BN=16` Vulkan CoopMat!) ----
        let cmd_propose = {
            let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(96);
            let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(96);
            let bn = bs.next_power_of_two().max(if cfg!(target_os = "macos") { 8 } else { 16 }) as u32;
            // Apple7..9 (M1-M4): `32x8` (`BK=64`) hits the 4-WG/core software-pipelined register-prefetch kernel;
            // Apple10+  (M5+):   `64x8` (`SUB_M=16`) unlocks hardware NAX `matmul2d` cooperative tensors!
            let bm_prop = if cfg!(target_os = "macos") && !gpu.has_nax() { 32u32 } else { 64u32 };
            let bs32 = bs as u32;

            let mut last_q8_src: Option<(usize, u32)> = None;
            let kq_layout = |fmt: u32| -> Option<(u32, u32, u32)> {
                match fmt {
                    Q4_MM_Q2K => Some((3, 64, 20)),
                    Q4_MM_Q3K => Some((4, 96, 14)),
                    Q4_MM_Q4K => Some((5, 128, 16)),
                    Q4_MM_Q5K => Some((6, 160, 16)),
                    Q4_MM_Q6K => Some((7, 192, 18)),
                    _ => None,
                }
            };

            let mut add_mm8 = |pipes: &mut Vec<Pipe>,
                               pushes: &mut Vec<Vec<u8>>,
                               meta: &mut Vec<(usize, u32, u32, u32, bool)>,
                               w: &Df2W,
                               x_idx: usize,
                               y_idx: usize,
                               bar: bool|
             -> Result<()> {
                if bar {
                    last_q8_src = None;
                }
                // On Apple7..9 (M1–M4) Metal, small-row K-quant projections (`rows <= 1024`: `w_k 256`, `w_v 256`,
                // `conv_proj 512`, `selector_hidden 256`) use `gemv_kq` (`8` rows/WG = 32..64 WGs); on Apple10+ (M5+),
                // hardware NAX `matmul2d(16, 8, 64)` (`eff_bm=32, bn=8`) runs directly on F16 inputs with zero `F16_TO_Q8`!
                if cfg!(target_os = "macos") && !gpu.has_nax() && bs32 <= 8 && w.rows <= 1024 && w.k % 256 == 0 {
                    if let Some(canon) = kq_canon(w.fmt) {
                        let need_q8 = bar || last_q8_src != Some((x_idx, w.k));
                        let mm_bar = if need_q8 {
                            let pq = push_pipe(
                                pipes,
                                pipe_q4_op(
                                    gpu,
                                    Q4_OP_F16_TO_Q8,
                                    1,
                                    &keep[x_idx],
                                    &keep[i_blk_q8],
                                    &keep[i_blk_sa],
                                    &keep[i_dummy],
                                    &keep[i_dummy],
                                    &keep[i_dummy],
                                )?,
                            );
                            pushes.push(q4_op_push(Q4_OP_F16_TO_Q8, w.k, 0, 0, 0, 0, 0.0, 0.0));
                            meta.push((pq, w.k / 256, bs32, 1, bar));
                            last_q8_src = Some((x_idx, w.k));
                            true
                        } else {
                            false
                        };
                        let nb = w.k / 256;
                        let p = push_pipe(
                            pipes,
                            pipe_kq_contig_m_spec_rows(
                                gpu,
                                canon,
                                bs32,
                                nb,
                                false,
                                &keep[w.ci],
                                &keep[w.pi],
                                &keep[i_blk_q8],
                                &keep[i_blk_sa],
                                &keep[y_idx],
                            )?,
                        );
                        pushes.push(bytemuck::bytes_of(&kernels::PcL4t { n_rows: w.rows, n_blocks: nb }).to_vec());
                        meta.push((p, w.rows.div_ceil(8), 1, 1, mm_bar));
                        return Ok(());
                    }
                }
                // On AMD RDNA 3 / 3.5, coalesced Wave32 dp4a `gemv_kq` (M=bs, CONTIG=1) is 3-4x faster
                // than FP16 `qwen4_mm_wmma` for K-quant (Q4_K etc.) weights!
                if gpu.coop_mat_i8_rdna3 {
                    if let Some((kq_fmt, cb, pb)) = kq_layout(w.fmt) {
                        if w.k % 256 == 0 {
                            let has_asum = u32::from(w.fmt == Q4_MM_Q4K);
                            let need_q8 = bar || last_q8_src != Some((x_idx, w.k));
                            let mm_bar = if need_q8 {
                                let pq = push_pipe(
                                    pipes,
                                    pipe_q4_op(
                                        gpu,
                                        Q4_OP_F16_TO_Q8,
                                        1,
                                        &keep[x_idx],
                                        &keep[i_blk_q8],
                                        &keep[i_blk_sa],
                                        &keep[i_dummy],
                                        &keep[i_dummy],
                                        &keep[i_dummy],
                                    )?,
                                );
                                pushes.push(q4_op_push(Q4_OP_F16_TO_Q8, w.k, has_asum, 0, 0, 0, 0.0, 0.0));
                                meta.push((pq, w.k / 256, bs32, 1, bar));
                                last_q8_src = Some((x_idx, w.k));
                                true
                            } else {
                                false
                            };
                            let nb = w.k / 256;
                            let nr = if has_asum == 1 && bs32 <= 8 && w.rows >= 1024 { 2u32 } else { 1u32 };
                            let bufs = [
                                &keep[w.ci], &keep[w.pi], &keep[i_blk_q8], &keep[i_blk_sa],
                                &keep[y_idx], &keep[y_idx], &keep[y_idx], &keep[y_idx],
                                &keep[y_idx], &keep[y_idx], &keep[y_idx], &keep[y_idx],
                            ];
                            let p = push_pipe(
                                pipes,
                                gpu.new_pipe_sg(
                                    kernels::KQ_SPV,
                                    &bufs,
                                    8,
                                    256,
                                    &[(0, kq_fmt), (1, cb), (2, pb), (3, bs32), (4, 1u32), (5, nb), (7, has_asum), (8, nr)],
                                    32,
                                )?,
                            );
                            let pc = kernels::PcL4t { n_rows: w.rows, n_blocks: nb };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((p, w.rows.div_ceil(8 * nr), 1, 1, mm_bar));
                            return Ok(());
                        }
                    }
                }
                // On AMD RDNA 3 / 3.5, coalesced Wave32 BF16/F16 GEMV (`Q4_OP_GEMV_BF16`, TWO_ROWS)
                // is ~3x faster than FP16 `qwen4_mm_wmma` for `conv_proj` & `selector_hidden`!
                if gpu.coop_mat_i8_rdna3 && (w.fmt == Q4_MM_BF16 || w.fmt == Q4_MM_F16) && w.k % 4 == 0 && bs32 <= 16 {
                    let is_f16 = u32::from(w.fmt == Q4_MM_F16);
                    let p = push_pipe(
                        pipes,
                        pipe_q4_op(
                            gpu,
                            Q4_OP_GEMV_BF16,
                            bs32,
                            &keep[w.ci],
                            &keep[x_idx],
                            &keep[y_idx],
                            &keep[i_dummy],
                            &keep[i_dummy],
                            &keep[i_dummy],
                        )?,
                    );
                    pushes.push(q4_op_push(Q4_OP_GEMV_BF16, w.rows, w.k, 0, is_f16, 1, 0.0, 0.0));
                    meta.push((p, w.rows.div_ceil(16), 1, 1, bar));
                    return Ok(());
                }
                let eff_bm = if cfg!(target_os = "macos") && w.rows <= 1024 && bn == 8 {
                    32u32
                } else {
                    bm_prop
                };
                let p = push_pipe(
                    pipes,
                    pipe_q4_mm(gpu, w.fmt, true, 0, eff_bm, bn, &keep[w.ci], &keep[w.pi], &keep[x_idx], &keep[y_idx], &keep[i_tab], &keep[i_dummy])?,
                );
                let pc = PcQ4Mm { m: w.rows, n: bs32, k: w.k, split_k: 1, hc: 1 };
                pushes.push(bytemuck::bytes_of(&pc).to_vec());
                meta.push((p, w.rows.div_ceil(eff_bm), bs32.div_ceil(bn), 1, bar));
                Ok(())
            };

            // Step 0: Fused init `[anchor_emb, mask_emb x 7]` -> `blk_res` + `RMSNorm(layer0.attn_norm) -> blk_norm_f16`
            let p_init = push_pipe(
                &mut pipes,
                pipe_q4_op(
                    gpu,
                    Q4_OP_DF2_INIT_BLOCK,
                    1,
                    &keep[i_anchor_emb],
                    &keep[i_mask_emb],
                    &keep[lws[0].i_attn_norm],
                    &keep[i_blk_res],
                    &keep[i_blk_norm_f16],
                    &keep[i_propose_frame],
                )?,
            );
            pushes.push(q4_op_push(Q4_OP_DF2_INIT_BLOCK, h as u32, 0, 0, 0, 0, cfg.rms_eps, 0.0));
            meta.push((p_init, bs32, 1, 1, false));

            for (il, lw) in lws.iter().enumerate() {
                // 2a. attn_conv_proj -> DF2_CONV(side=0)
                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_attn_conv_proj, i_blk_norm_f16, i_blk_dyn, true)?;
                let p_ac0 = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_DF2_CONV,
                        1,
                        &keep[i_blk_norm_f16],
                        &keep[lw.i_attn_conv_base],
                        &keep[i_blk_dyn],
                        &keep[i_blk_res],
                        &keep[i_dummy],
                        &keep[i_blk_conv_f16],
                    )?,
                );
                pushes.push(q4_op_push(
                    Q4_OP_DF2_CONV,
                    h as u32,
                    cfg.conv_kernel as u32,
                    cfg.conv_group_size as u32,
                    0,
                    0,
                    cfg.rms_eps,
                    0.0,
                ));
                meta.push((p_ac0, bs32, 1, 1, true));

                // 2b. Q, K, V in parallel -> DF2_ATTN_PREP -> DF2_ATTN_RING -> o_proj -> DF2_CONV(side=1, +res, +ffn_norm)
                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_q, i_blk_conv_f16, i_blk_q, true)?;
                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_k, i_blk_conv_f16, i_blk_k, false)?;
                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_v, i_blk_conv_f16, i_blk_v, false)?;

                let p_ap = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_DF2_ATTN_PREP,
                        1,
                        &keep[i_blk_q],
                        &keep[i_blk_k],
                        &keep[i_blk_v],
                        &keep[lw.i_qk_norms],
                        &keep[i_blk_kv_noise],
                        &keep[i_propose_frame],
                    )?,
                );
                pushes.push(q4_op_push(
                    Q4_OP_DF2_ATTN_PREP,
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    normal_rope as u32,
                    bs32,
                    cfg.rms_eps,
                    cfg.rope_base,
                ));
                meta.push((p_ap, (nh + nkv) as u32, bs32, 1, true));

                let split_ring = cfg!(target_os = "macos")
                    || ((flint || xe_glimmer) && cfg!(target_os = "linux") && gpu.coopmat.f16_m == 8);
                let p_ar = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_DF2_ATTN_RING,
                        if split_ring { 8 } else { 1 },
                        &keep[i_blk_q],
                        &keep[k_ring_idxs[il]],
                        &keep[v_ring_idxs[il]],
                        &keep[i_blk_kv_noise],
                        &keep[i_blk_attn_f16],
                        &keep[i_propose_frame],
                    )?,
                );
                pushes.push(q4_op_push(
                    Q4_OP_DF2_ATTN_RING,
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    win as u32,
                    bs32,
                    if noncausal { 1.0 } else { 0.0 },
                    0.0,
                ));
                meta.push((p_ar, (if split_ring { nh } else { nkv }) as u32, bs32, 1, true));

                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_out, i_blk_attn_f16, i_blk_sub_f32, true)?;
                let p_ac1 = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_DF2_CONV,
                        1,
                        &keep[i_blk_sub_f32],
                        &keep[lw.i_attn_conv_base],
                        &keep[i_blk_dyn],
                        &keep[i_blk_res],
                        &keep[lw.i_ffn_norm],
                        &keep[i_blk_norm_f16],
                    )?,
                );
                pushes.push(q4_op_push(
                    Q4_OP_DF2_CONV,
                    h as u32,
                    cfg.conv_kernel as u32,
                    cfg.conv_group_size as u32,
                    1,
                    1,
                    cfg.rms_eps,
                    0.0,
                ));
                meta.push((p_ac1, bs32, 1, 1, true));

                // 2c. ffn_conv_proj -> DF2_CONV(side=0) -> ffn_gate + ffn_up -> SwiGLU -> ffn_down -> DF2_CONV(side=1, +res, +next_norm)
                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_ffn_conv_proj, i_blk_norm_f16, i_blk_dyn, true)?;
                let p_mc0 = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_DF2_CONV,
                        1,
                        &keep[i_blk_norm_f16],
                        &keep[lw.i_ffn_conv_base],
                        &keep[i_blk_dyn],
                        &keep[i_blk_res],
                        &keep[i_dummy],
                        &keep[i_blk_conv_f16],
                    )?,
                );
                pushes.push(q4_op_push(
                    Q4_OP_DF2_CONV,
                    h as u32,
                    cfg.conv_kernel as u32,
                    cfg.conv_group_size as u32,
                    0,
                    0,
                    cfg.rms_eps,
                    0.0,
                ));
                meta.push((p_mc0, bs32, 1, 1, true));

                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_gate, i_blk_conv_f16, i_blk_gate, true)?;
                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_up, i_blk_conv_f16, i_blk_up, false)?;
                let p_sw = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_DF2_SWIGLU_F16,
                        1,
                        &keep[i_blk_gate],
                        &keep[i_blk_up],
                        &keep[i_blk_mid_f16],
                        &keep[i_dummy],
                        &keep[i_dummy],
                        &keep[i_dummy],
                    )?,
                );
                let n_pairs = ((bs * inter) / 2) as u32;
                pushes.push(q4_op_push(Q4_OP_DF2_SWIGLU_F16, n_pairs, 0, 0, 0, 0, 0.0, 0.0));
                meta.push((p_sw, n_pairs.div_ceil(256), 1, 1, true));

                add_mm8(&mut pipes, &mut pushes, &mut meta, &lw.w_down, i_blk_mid_f16, i_blk_sub_f32, true)?;
                let i_next_norm = if il + 1 < lws.len() { lws[il + 1].i_attn_norm } else { i_out_norm };
                let p_mc1 = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_DF2_CONV,
                        1,
                        &keep[i_blk_sub_f32],
                        &keep[lw.i_ffn_conv_base],
                        &keep[i_blk_dyn],
                        &keep[i_blk_res],
                        &keep[i_next_norm],
                        &keep[i_blk_norm_f16],
                    )?,
                );
                pushes.push(q4_op_push(
                    Q4_OP_DF2_CONV,
                    h as u32,
                    cfg.conv_kernel as u32,
                    cfg.conv_group_size as u32,
                    1,
                    1,
                    cfg.rms_eps,
                    0.0,
                ));
                meta.push((p_mc1, bs32, 1, 1, true));
            }

            // 3. `selector_hidden` + Shortlist LM head in parallel -> TOPK16 on proposal rows `1..bs`!
            let metal_q8_lm = cfg!(target_os = "macos")
                && lm_fmt == Q4_MM_Q8
                && bs32 == 8
                && h % 32 == 0
                && sl_len >= 64;
            if metal_q8_lm {
                add_mm8(&mut pipes, &mut pushes, &mut meta, &w_sel_h, i_blk_norm_f16, i_sel_h_out, true)?;
                let w_sel_wrote_q8 = !gpu.has_nax()
                    && bs32 <= 8
                    && w_sel_h.rows <= 1024
                    && w_sel_h.k % 256 == 0
                    && kq_canon(w_sel_h.fmt).is_some();
                let lm_bar = if !w_sel_wrote_q8 {
                    let pq = push_pipe(
                        &mut pipes,
                        pipe_q4_op(
                            gpu,
                            Q4_OP_F16_TO_Q8,
                            1,
                            &keep[i_blk_norm_f16],
                            &keep[i_blk_q8],
                            &keep[i_blk_sa],
                            &keep[i_dummy],
                            &keep[i_dummy],
                            &keep[i_dummy],
                        )?,
                    );
                    pushes.push(q4_op_push(Q4_OP_F16_TO_Q8, h as u32, 0, 0, 0, 0, 0.0, 0.0));
                    meta.push((pq, (h / 256) as u32, bs32, 1, false));
                    true
                } else {
                    false
                };
                let p_lm = push_pipe(
                    &mut pipes,
                    pipe_q8_m_mma(
                        gpu,
                        bs32,
                        &keep[i_lm_codes],
                        &keep[i_lm_params],
                        &keep[i_blk_q8],
                        &keep[i_blk_sa],
                        &keep[i_logits],
                    )?,
                );
                let pc_lm = PcQ8 {
                    n_rows: sl_len as u32,
                    n_blocks: (h / 32) as u32,
                    mode: 0,
                };
                pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                meta.push((p_lm, (sl_len as u32).div_ceil(64), 1, 1, lm_bar));
            } else if gpu.coop_mat_i8_rdna3 && kq_layout(lm_fmt).is_some() && h % 256 == 0 {
                let (kq_fmt, cb, pb) = kq_layout(lm_fmt).unwrap();
                let has_asum = u32::from(lm_fmt == Q4_MM_Q4K);
                let pq = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_F16_TO_Q8,
                        1,
                        &keep[i_blk_norm_f16],
                        &keep[i_blk_q8],
                        &keep[i_blk_sa],
                        &keep[i_dummy],
                        &keep[i_dummy],
                        &keep[i_dummy],
                    )?,
                );
                pushes.push(q4_op_push(Q4_OP_F16_TO_Q8, h as u32, has_asum, 0, 0, 0, 0.0, 0.0));
                meta.push((pq, (h / 256) as u32, bs32, 1, true));
                let nb = (h / 256) as u32;
                let nr = if has_asum == 1 && bs32 <= 8 && sl_len >= 1024 { 2u32 } else { 1u32 };
                let bufs = [
                    &keep[i_lm_codes], &keep[i_lm_params], &keep[i_blk_q8], &keep[i_blk_sa],
                    &keep[i_logits], &keep[i_logits], &keep[i_logits], &keep[i_logits],
                    &keep[i_logits], &keep[i_logits], &keep[i_logits], &keep[i_logits],
                ];
                let p_lm = push_pipe(
                    &mut pipes,
                    gpu.new_pipe_sg(
                        kernels::KQ_SPV,
                        &bufs,
                        8,
                        256,
                        &[(0, kq_fmt), (1, cb), (2, pb), (3, bs32), (4, 1u32), (5, nb), (7, has_asum), (8, nr)],
                        32,
                    )?,
                );
                let pc_lm = kernels::PcL4t { n_rows: sl_len as u32, n_blocks: nb };
                pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                meta.push((p_lm, (sl_len as u32).div_ceil(8 * nr), 1, 1, true));
            } else {
                let p_lm = push_pipe(
                    &mut pipes,
                    pipe_q4_mm(
                        gpu,
                        lm_fmt,
                        true,
                        0,
                        bm_prop,
                        bn,
                        &keep[i_lm_codes],
                        &keep[i_lm_params],
                        &keep[i_blk_norm_f16],
                        &keep[i_logits],
                        &keep[lm_aux],
                        &keep[i_dummy],
                    )?,
                );
                let pc_lm = PcQ4Mm { m: sl_len as u32, n: bs32, k: h as u32, split_k: 1, hc: 1 };
                pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                meta.push((p_lm, (sl_len as u32).div_ceil(bm_prop), bs32.div_ceil(bn), 1, true));
            }

            if !metal_q8_lm {
                add_mm8(&mut pipes, &mut pushes, &mut meta, &w_sel_h, i_blk_norm_f16, i_sel_h_out, false)?;
            }

            let has_sl = u32::from(shortlist.is_some());
            let p_tk = push_pipe(
                &mut pipes,
                pipe_q4_op(
                    gpu,
                    Q4_OP_DF2_TOPK16,
                    1,
                    &keep[i_logits],
                    &keep[i_sl_ids],
                    &keep[i_top_vals],
                    &keep[i_top_ids],
                    &keep[i_topk_pvals],
                    &keep[i_topk_pids],
                )?,
            );
            if topk_parts > 0 {
                pushes.push(q4_op_push(
                    Q4_OP_DF2_TOPK16,
                    sl_len as u32,
                    top_k as u32,
                    has_sl,
                    1,
                    topk_parts,
                    cfg.logit_scale,
                    0.0,
                ));
                meta.push((p_tk, steps as u32, topk_parts, 1, true));
                pushes.push(q4_op_push(
                    Q4_OP_DF2_TOPK16,
                    sl_len as u32,
                    top_k as u32,
                    has_sl,
                    1,
                    0x8000_0000 | topk_parts,
                    cfg.logit_scale,
                    0.0,
                ));
                meta.push((p_tk, steps as u32, 1, 1, true));
            } else {
                pushes.push(q4_op_push(
                    Q4_OP_DF2_TOPK16,
                    sl_len as u32,
                    top_k as u32,
                    has_sl,
                    1,
                    0,
                    cfg.logit_scale,
                    0.0,
                ));
                meta.push((p_tk, steps as u32, 1, 1, true));
            }

            let items: Vec<Item> = meta
                .iter()
                .enumerate()
                .map(|(idx, &(pi, gx, gy, gz, bar))| Item::Dispatch3(&pipes[pi], &pushes[idx], gx, gy, gz, bar))
                .collect();
            gpu.record_items(&items)?
        };

        Ok(Self {
            cfg,
            max_commit,
            sl_len,
            normal_rope,
            _sc: dsc,
            pipes,
            keep,
            p_fc_sm,
            p_fc_lg,
            fc_rows: w_fc.rows,
            fc_k: w_fc.k,
            p_enc_norm,
            commit_layers,
            cmd_propose,
            cmd_commit_small,
            i_taps_f16,
            i_commit_frame,
            i_propose_frame,
            i_anchor_emb,
            i_sel_h_out,
            i_top_vals,
            i_top_ids,
            k_ring_idxs,
            v_ring_idxs,
            pred_book,
            succ_book,
            shortlist,
            top_vals_host: vec![0.0f32; steps * top_k],
            top_ids_host: vec![0u32; steps * top_k],
            sel_h_host: vec![0.0f32; bs * rank],
        })
    }

    pub fn buf(&self, idx: usize) -> &Buf {
        &self.keep[idx]
    }

    pub fn taps_buf(&self) -> &Buf {
        &self.keep[self.i_taps_f16]
    }

    pub fn ring_bytes(&self) -> u64 {
        (self.cfg.sliding_window * self.cfg.nkv * self.cfg.hd * 2) as u64
    }

    pub fn kv_snapshot_bytes(&self) -> u64 {
        self.ring_bytes() * 2 * (self.cfg.n_layer as u64)
    }

    pub fn append_save_kv_items<'a>(&'a self, dst: &'a Buf, items: &mut Vec<Item<'a>>) {
        let rb = self.ring_bytes();
        for i in 0..self.cfg.n_layer {
            let off = (i as u64) * 2 * rb;
            items.push(Item::Copy(&self.keep[self.k_ring_idxs[i]], 0, dst, off, rb));
            items.push(Item::Copy(&self.keep[self.v_ring_idxs[i]], 0, dst, off + rb, rb));
        }
    }

    pub fn append_restore_kv_items<'a>(&'a self, src: &'a Buf, items: &mut Vec<Item<'a>>) {
        let rb = self.ring_bytes();
        for i in 0..self.cfg.n_layer {
            let off = (i as u64) * 2 * rb;
            items.push(Item::Copy(src, off, &self.keep[self.k_ring_idxs[i]], 0, rb));
            items.push(Item::Copy(src, off + rb, &self.keep[self.v_ring_idxs[i]], 0, rb));
        }
    }

    pub fn reset_state(&self, gpu: &Gpu) -> Result<()> {
        let zeros = vec![0u8; self.ring_bytes() as usize];
        for i in 0..self.cfg.n_layer {
            gpu.write_buf(&self.keep[self.k_ring_idxs[i]], &zeros)?;
            gpu.write_buf(&self.keep[self.v_ring_idxs[i]], &zeros)?;
        }
        Ok(())
    }

    /// Update dynamic UMA shortlist ring for any newly encountered prompt / generated tokens.
    pub fn observe_tokens(&mut self, gpu: &Gpu, sc_tgt: &Sidecar, tokens: &[u32]) -> Result<()> {
        let Some(sl) = &mut self.shortlist else {
            return Ok(());
        };
        if sl.dyn_cap == 0 {
            return Ok(());
        }
        let Some(lm_ent) = sc_tgt.tensor("output.weight").or_else(|| sc_tgt.tensor("token_embd.weight")) else {
            return Ok(());
        };
        let src_codes = sc_tgt.codes(lm_ent);
        let src_params = sc_tgt.params(lm_ent);
        for &tok in tokens {
            let t = tok as usize;
            if t < sl.t2d.len() && sl.t2d[t] == u32::MAX {
                let slot = sl.static_len + sl.dyn_cursor;
                sl.dyn_cursor = (sl.dyn_cursor + 1) % sl.dyn_cap;
                let old = sl.d2t[slot] as usize;
                if old < sl.t2d.len() {
                    sl.t2d[old] = u32::MAX;
                }
                sl.d2t[slot] = tok;
                sl.t2d[t] = slot as u32;
                gpu.write_buf_at(
                    &self.keep[sl.i_codes],
                    (slot * sl.codes_row) as u64,
                    &src_codes[t * sl.codes_row..(t + 1) * sl.codes_row],
                )?;
                if sl.params_row > 0 {
                    gpu.write_buf_at(
                        &self.keep[sl.i_params],
                        (slot * sl.params_row) as u64,
                        &src_params[t * sl.params_row..(t + 1) * sl.params_row],
                    )?;
                }
                gpu.write_buf_at(&self.keep[sl.i_sl_ids], (slot * 4) as u64, &tok.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Stage `i_commit_frame` and return the pre-recorded small-N (`1..=8`) tap-commit command buffer
    /// when available, allowing callers to fuse `ReplaySSM` + `DFlash2` tap commit into a single submission!
    pub fn prepare_commit_staged_taps(&self, gpu: &Gpu, count: usize, start_pos: u32) -> Result<Option<&RecordedCmd>> {
        if count == 0 {
            return Ok(None);
        }
        ensure!(count <= self.max_commit, "DFlash2 commit count {count} > max_commit {}", self.max_commit);
        if count < self.cmd_commit_small.len() {
            if let Some(ref cmd) = self.cmd_commit_small[count] {
                let frame = [start_pos, count as u32, 0, 0];
                gpu.write_buf(&self.keep[self.i_commit_frame], bytemuck::cast_slice(&frame))?;
                return Ok(Some(cmd));
            }
        }
        Ok(None)
    }

    /// Commit `count` verified target tap rows already staged in `self.keep[self.i_taps_f16]` at `start_pos`.
    pub fn commit_staged_taps(&self, gpu: &Gpu, count: usize, start_pos: u32) -> Result<f64> {
        self.commit_staged_taps_from(gpu, 0, count, start_pos)
    }

    /// Commit `count` verified target tap rows starting at row `row_off` of `self.keep[self.i_taps_f16]`.
    pub fn commit_staged_taps_from(
        &self,
        gpu: &Gpu,
        row_off: usize,
        count: usize,
        start_pos: u32,
    ) -> Result<f64> {
        if count == 0 {
            return Ok(0.0);
        }
        if row_off == 0 {
            if let Some(cmd) = self.prepare_commit_staged_taps(gpu, count, start_pos)? {
                return gpu.submit_recorded(cmd);
            }
        } else {
            ensure!(
                row_off + count <= self.max_commit,
                "DFlash2 commit slice {}..{} > max_commit {}",
                row_off,
                row_off + count,
                self.max_commit
            );
        }
        let frame = [start_pos, count as u32, 0, 0];
        gpu.write_buf(&self.keep[self.i_commit_frame], bytemuck::cast_slice(&frame))?;
        let n32 = count as u32;
        let use_lg = count > 16;
        let bn = if use_lg { 64u32 } else { 16u32 };
        let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(2 + 3 * self.commit_layers.len());
        let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(2 + 3 * self.commit_layers.len());

        let pc_fc = PcQ4Mm { m: self.fc_rows, n: n32, k: self.fc_k, split_k: 1, hc: 1 };
        pushes.push(bytemuck::bytes_of(&pc_fc).to_vec());
        meta.push((
            if use_lg { self.p_fc_lg } else { self.p_fc_sm },
            self.fc_rows.div_ceil(64),
            n32.div_ceil(bn),
            1,
            false,
        ));
        pushes.push(q4_op_push(PF_OP_RMS_NORM_F16, self.cfg.h as u32, 0, 0, 0, 0, self.cfg.rms_eps, 0.0));
        meta.push((self.p_enc_norm, 1, n32, 1, true));

        for cl in &self.commit_layers {
            let pc_kv = PcQ4Mm { m: cl.k_rows, n: n32, k: cl.k_k, split_k: 1, hc: 1 };
            pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
            meta.push((
                if use_lg { cl.p_k_lg } else { cl.p_k_sm },
                cl.k_rows.div_ceil(64),
                n32.div_ceil(bn),
                1,
                true,
            ));
            pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
            meta.push((
                if use_lg { cl.p_v_lg } else { cl.p_v_sm },
                cl.k_rows.div_ceil(64),
                n32.div_ceil(bn),
                1,
                false,
            ));
            let kv_commit_flags = 1u32 | if self.normal_rope { 2u32 } else { 0u32 };
            pushes.push(q4_op_push(
                Q4_OP_DF2_KV_COMMIT,
                kv_commit_flags,
                self.cfg.nkv as u32,
                self.cfg.hd as u32,
                self.cfg.sliding_window as u32,
                0,
                self.cfg.rms_eps,
                self.cfg.rope_base,
            ));
            meta.push((cl.p_kv_commit, self.cfg.nkv as u32, n32, 1, true));
        }
        let mut items: Vec<Item> = Vec::with_capacity(meta.len() + usize::from(row_off > 0));
        if row_off > 0 {
            let row_bytes = (self.fc_k as u64) * 2;
            items.push(Item::Copy(
                &self.keep[self.i_taps_f16],
                (row_off as u64) * row_bytes,
                &self.keep[self.i_taps_f16],
                0,
                (count as u64) * row_bytes,
            ));
        }
        items.extend(
            meta.iter()
                .enumerate()
                .map(|(idx, &(pi, gx, gy, gz, bar))| Item::Dispatch3(&self.pipes[pi], &pushes[idx], gx, gy, gz, bar)),
        );
        gpu.run_items(&items, 1)
    }

    /// Propose `[anchor_tok, d1, ..., d_{block_size - 1}]` (`8` tokens total) in 1 pre-recorded Metal 4 submit
    /// + `< 15 us` CPU low-rank bilinear Markov path walk!
    pub fn propose_block(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        anchor_emb_f32: &[f32],
        ctx_pos: u32,
        out_block: &mut Vec<u32>,
    ) -> Result<f64> {
        let mut dummy_probs = Vec::new();
        self.propose_block_probs(gpu, anchor_tok, anchor_emb_f32, ctx_pos, out_block, &mut dummy_probs)
    }

    /// Propose `[anchor_tok, d1, ..., d_{block_size - 1}]` plus calibrated per-step reranked top-16
    /// conditional probabilities `out_probs[0..steps]` (`0.0..=1.0`) for `--verify-rows auto` cost-line gating.
    pub fn propose_block_probs(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        anchor_emb_f32: &[f32],
        ctx_pos: u32,
        out_block: &mut Vec<u32>,
        out_probs: &mut Vec<f32>,
    ) -> Result<f64> {
        self.propose_block_probs_with_commit(gpu, anchor_tok, anchor_emb_f32, ctx_pos, None, out_block, out_probs)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_block_probs_with_commit(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        anchor_emb_f32: &[f32],
        ctx_pos: u32,
        pre_commit: Option<(Option<&RecordedCmd>, usize, u32)>,
        out_block: &mut Vec<u32>,
        out_probs: &mut Vec<f32>,
    ) -> Result<f64> {
        gpu.write_buf(self.anchor_buf(), bytemuck::cast_slice(anchor_emb_f32))?;
        self.propose_staged_probs_with_commit(gpu, anchor_tok, ctx_pos, pre_commit, out_block, Some(out_probs))
            .map(|(secs, _)| secs)
    }

    pub(crate) fn anchor_buf(&self) -> &Buf { &self.keep[self.i_anchor_emb] }

    /// Return GPU seconds and the smallest reranked top-two gap in the first four proposals.
    #[allow(dead_code)]
    pub(crate) fn propose_staged(
        &mut self, gpu: &Gpu, anchor_tok: u32, ctx_pos: u32, out_block: &mut Vec<u32>,
    ) -> Result<(f64, f32)> {
        self.propose_staged_probs_with_commit(gpu, anchor_tok, ctx_pos, None, out_block, None)
    }

    fn propose_staged_probs_with_commit(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        ctx_pos: u32,
        pre_commit: Option<(Option<&RecordedCmd>, usize, u32)>,
        out_block: &mut Vec<u32>,
        mut out_probs: Option<&mut Vec<f32>>,
    ) -> Result<(f64, f32)> {
        let bs = self.cfg.block_size;
        let steps = bs - 1;
        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k;
        let frame = [ctx_pos, anchor_tok, 0, 0];
        gpu.write_buf(&self.keep[self.i_propose_frame], bytemuck::cast_slice(&frame))?;
        let secs = if let Some((state_cmd, n_kept, start_pos)) = pre_commit {
            #[cfg(target_os = "macos")]
            {
                let df2_cmd = self.prepare_commit_staged_taps(gpu, n_kept, start_pos)?;
                if df2_cmd.is_some() || n_kept == 0 {
                    gpu.submit_recorded_triple(state_cmd, df2_cmd, &self.cmd_propose)?
                } else {
                    let mut s = 0.0;
                    if let Some(sc) = state_cmd {
                        s += gpu.submit_recorded(sc)?;
                    }
                    s += self.commit_staged_taps(gpu, n_kept, start_pos)?;
                    s + gpu.submit_recorded(&self.cmd_propose)?
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let mut s = 0.0;
                if let Some(sc) = state_cmd {
                    s += gpu.submit_recorded(sc)?;
                }
                s += self.commit_staged_taps(gpu, n_kept, start_pos)?;
                s + gpu.submit_recorded(&self.cmd_propose)?
            }
        } else {
            gpu.submit_recorded(&self.cmd_propose)?
        };

        gpu.read_buf(&self.keep[self.i_top_vals], bytemuck::cast_slice_mut(&mut self.top_vals_host))?;
        gpu.read_buf(&self.keep[self.i_top_ids], bytemuck::cast_slice_mut(&mut self.top_ids_host))?;
        gpu.read_buf(&self.keep[self.i_sel_h_out], bytemuck::cast_slice_mut(&mut self.sel_h_host))?;

        out_block.clear();
        out_block.reserve(bs);
        out_block.push(anchor_tok);
        if let Some(ref mut op) = out_probs {
            op.clear();
            op.reserve(steps);
        }

        const MAX_TK: usize = 32;
        const MAX_STEPS: usize = 16;
        let eff_tk = top_k.min(MAX_TK);
        let eff_steps = steps.min(MAX_STEPS);

        let mut pred_vec = vec![0.0f32; rank];
        let mut q_mat = vec![0.0f32; eff_tk * rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut dp = [[f32::NEG_INFINITY; MAX_TK]; MAX_STEPS];
        let mut back = [[0u8; MAX_TK]; MAX_STEPS];
        let mut trans_best = [[f32::NEG_INFINITY; MAX_TK]; MAX_STEPS];

        if eff_steps > 0 && eff_tk > 0 {
            // Step 0: exact transition from committed `anchor_tok` -> `cand[0, k]`
            self.pred_book.decode_row(anchor_tok, &mut pred_vec);
            let h0 = &self.sel_h_host[rank..2 * rank];
            for r in 0..rank {
                q_mat[r] = pred_vec[r] * h0[r];
            }
            for k in 0..eff_tk {
                let cand = self.top_ids_host[k];
                let unary = self.top_vals_host[k];
                self.succ_book.decode_row(cand, &mut succ_vec);
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += q_mat[r] * succ_vec[r];
                }
                let sc = unary + dot;
                dp[0][k] = sc;
                trans_best[0][k] = sc;
            }

            // Steps 1..eff_steps: exact Viterbi DP over all `eff_tk x eff_tk` Markov transitions!
            for step in 1..eff_steps {
                let h_row = &self.sel_h_host[(1 + step) * rank..(2 + step) * rank];
                for p in 0..eff_tk {
                    let p_tok = self.top_ids_host[(step - 1) * top_k + p];
                    self.pred_book.decode_row(p_tok, &mut pred_vec);
                    let q_dst = &mut q_mat[p * rank..(p + 1) * rank];
                    for r in 0..rank {
                        q_dst[r] = pred_vec[r] * h_row[r];
                    }
                }
                for k in 0..eff_tk {
                    let cand = self.top_ids_host[step * top_k + k];
                    let unary = self.top_vals_host[step * top_k + k];
                    self.succ_book.decode_row(cand, &mut succ_vec);
                    let mut best_prev_total = f32::NEG_INFINITY;
                    let mut best_p = 0u8;
                    for p in 0..eff_tk {
                        let q_src = &q_mat[p * rank..(p + 1) * rank];
                        let mut dot = 0.0f32;
                        for r in 0..rank {
                            dot += q_src[r] * succ_vec[r];
                        }
                        let tot = dp[step - 1][p] + unary + dot;
                        if tot > best_prev_total {
                            best_prev_total = tot;
                            best_p = p as u8;
                        }
                    }
                    dp[step][k] = best_prev_total;
                    back[step][k] = best_p;
                }
            }

            // Backtrack globally optimal Viterbi token chain!
            let mut chosen_idx = [0usize; MAX_STEPS];
            let last_s = eff_steps - 1;
            let mut best_final = f32::NEG_INFINITY;
            let mut best_k_last = 0usize;
            for k in 0..eff_tk {
                if dp[last_s][k] > best_final {
                    best_final = dp[last_s][k];
                    best_k_last = k;
                }
            }
            chosen_idx[last_s] = best_k_last;
            for step in (1..eff_steps).rev() {
                chosen_idx[step - 1] = back[step][chosen_idx[step]] as usize;
            }

            let mut margin = f32::INFINITY;
            let mut prev_tok = anchor_tok;
            for step in 0..eff_steps {
                let win_k = chosen_idx[step];
                let win_tok = self.top_ids_host[step * top_k + win_k];
                out_block.push(win_tok);

                // Compute conditional step margin & softmax probability given `prev_tok` along the Viterbi path
                self.pred_book.decode_row(prev_tok, &mut pred_vec);
                let h_row = &self.sel_h_host[(1 + step) * rank..(2 + step) * rank];
                let q_row = &mut q_mat[..rank];
                for r in 0..rank {
                    q_row[r] = pred_vec[r] * h_row[r];
                }
                let mut step_scores = [0.0f32; MAX_TK];
                let mut s_best = f32::NEG_INFINITY;
                let mut s_second = f32::NEG_INFINITY;
                for k in 0..eff_tk {
                    let cand = self.top_ids_host[step * top_k + k];
                    let unary = self.top_vals_host[step * top_k + k];
                    self.succ_book.decode_row(cand, &mut succ_vec);
                    let mut dot = 0.0f32;
                    for r in 0..rank {
                        dot += q_row[r] * succ_vec[r];
                    }
                    let sc = unary + dot;
                    step_scores[k] = sc;
                    if sc > s_best {
                        s_second = s_best;
                        s_best = sc;
                    } else if sc > s_second {
                        s_second = sc;
                    }
                }
                if step < 4 {
                    margin = margin.min(s_best - s_second);
                }
                if let Some(ref mut op) = out_probs {
                    let win_sc = step_scores[win_k];
                    let p_win = if s_best.is_finite() {
                        let mut sum_exp = 0.0f32;
                        for &sc in &step_scores[..eff_tk] {
                            sum_exp += (sc - s_best).max(-40.0).exp();
                        }
                        let num = (win_sc - s_best).max(-40.0).exp();
                        if sum_exp > 0.0 { (num / sum_exp).clamp(0.0, 1.0) } else { 0.0 }
                    } else {
                        0.0
                    };
                    op.push(p_win);
                }
                prev_tok = win_tok;
            }
            let _ = trans_best;
            return Ok((secs, margin));
        }
        Ok((secs, 0.0))
    }

    /// Calibrate raw top-16 candidate probability `q` at proposal depth `pos` (`0..7`) via
    /// `logit(p) = 0.70 * logit(q) + intercepts[pos] + logit_bias` (preserving high-confidence
    /// `q -> 1` proposals even when average acceptance drops on prose).
    #[inline]
    pub fn calibrate_step_prob(q: f32, pos: usize, logit_bias: f32) -> f32 {
        const SLOPE: f32 = 0.84;
        const INTERCEPTS: [f32; 7] = [0.0, -0.20, -0.38, -0.42, -0.48, -0.52, -0.52];
        let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
        let lq = (qc / (1.0 - qc)).ln();
        let z = SLOPE * lq + INTERCEPTS[pos.min(6)] + logit_bias;
        1.0 / (1.0 + (-z).exp())
    }

    /// Empirical prompt-lookup acceptance rate given match length, proposal depth (`0..`), and
    /// draft candidate agreement (`0 = Top`, `1 = Candidate`, `2 = Absent`).
    #[inline]
    fn lookup_prior_rate(match_len: usize, depth: usize, agreement: usize) -> f32 {
        const PRIOR: [[[f32; 3]; 5]; 6] = [
            // match_len == 3
            [[0.966, 0.214, 0.125], [0.973, 0.307, 0.232], [0.980, 0.516, 0.559], [0.979, 0.652, 0.732], [0.973, 0.569, 0.551]],
            // match_len 4..=7
            [[0.975, 0.249, 0.153], [0.980, 0.349, 0.276], [0.985, 0.564, 0.614], [0.984, 0.694, 0.775], [0.980, 0.616, 0.607]],
            // match_len 8..=15
            [[0.981, 0.307, 0.163], [0.985, 0.419, 0.292], [0.989, 0.634, 0.633], [0.988, 0.753, 0.789], [0.985, 0.682, 0.626]],
            // match_len 16..=31
            [[0.987, 0.327, 0.220], [0.990, 0.441, 0.374], [0.992, 0.655, 0.714], [0.992, 0.770, 0.844], [0.990, 0.702, 0.708]],
            // match_len 32..=63
            [[0.995, 0.648, 0.439], [0.996, 0.750, 0.624], [0.997, 0.878, 0.874], [0.997, 0.927, 0.937], [0.996, 0.899, 0.871]],
            // match_len >= 64
            [[0.999, 0.955, 0.859], [1.000, 0.972, 0.928], [1.000, 0.988, 0.982], [1.000, 0.993, 0.992], [1.000, 0.990, 0.981]],
        ];
        let lb = match match_len {
            0..=3 => 0,
            4..=7 => 1,
            8..=15 => 2,
            16..=31 => 3,
            32..=63 => 4,
            _ => 5,
        };
        let db = match depth {
            0 => 0,
            1 => 1,
            2..=3 => 2,
            4..=7 => 3,
            _ => 4,
        };
        PRIOR[lb][db][agreement.min(2)]
    }

    /// Propose a best-first hybrid `DFlash-2 + ShadowBurst` verification tree (`1 + k <= 8` nodes)
    /// in 1 pre-recorded Metal 4 / Vulkan submit + `< 20 us` CPU bilinear Markov & n-gram expansion!
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        anchor_emb_f32: &[f32],
        ctx_pos: u32,
        max_drafts: usize,
        logit_bias: f32,
        costs: &[f32; 8],
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        out_tree: &mut Df2DraftTree,
    ) -> Result<f64> {
        self.propose_tree_with_commit(
            gpu,
            anchor_tok,
            anchor_emb_f32,
            ctx_pos,
            None,
            max_drafts,
            logit_bias,
            costs,
            verify_all,
            allow_tree,
            burst_alt,
            out_tree,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_with_commit(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        anchor_emb_f32: &[f32],
        ctx_pos: u32,
        pre_commit: Option<(Option<&RecordedCmd>, usize, u32)>,
        max_drafts: usize,
        logit_bias: f32,
        costs: &[f32; 8],
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        out_tree: &mut Df2DraftTree,
    ) -> Result<f64> {
        let max_k = max_drafts.min(7).min(self.cfg.block_size.saturating_sub(1));
        out_tree.clear_with_root(anchor_tok);
        if max_k == 0 {
            if let Some((state_cmd, n_kept, start_pos)) = pre_commit {
                let mut s = 0.0;
                if let Some(sc) = state_cmd {
                    s += gpu.submit_recorded(sc)?;
                }
                s += self.commit_staged_taps(gpu, n_kept, start_pos)?;
                return Ok(s);
            }
            return Ok(0.0);
        }

        let mut lin_block = Vec::with_capacity(self.cfg.block_size);
        let mut lin_probs = Vec::with_capacity(self.cfg.block_size);
        let secs = self.propose_block_probs_with_commit(
            gpu,
            anchor_tok,
            anchor_emb_f32,
            ctx_pos,
            pre_commit,
            &mut lin_block,
            &mut lin_probs,
        )?;
        let df_toks = if lin_block.len() > 1 { &lin_block[1..] } else { &[] };
        if df_toks.is_empty() {
            return Ok(secs);
        }

        if !allow_tree || max_k <= 1 {
            let avail_k = df_toks.len().min(max_k);
            let take = if verify_all || lin_probs.len() < avail_k {
                avail_k
            } else {
                let mut best_k = 0usize;
                let mut best_rate = 1.0 / costs[0].max(0.40);
                let mut survive = 1.0f32;
                let mut exp_acc = 0.0f32;
                for cand_k in 1..=avail_k {
                    let p_i = Self::calibrate_step_prob(lin_probs[cand_k - 1], cand_k - 1, logit_bias);
                    survive *= p_i;
                    exp_acc += survive;
                    let rate = (1.0 + exp_acc) / costs[cand_k];
                    if rate >= best_rate {
                        best_rate = rate;
                        best_k = cand_k;
                    }
                }
                best_k
            };
            let mut surv = 1.0f32;
            let mut prior_sum = 0.0f32;
            let mut prior_surv = 1.0f32;
            for j in 0..take {
                let p_raw = lin_probs.get(j).copied().unwrap_or(0.5);
                prior_surv *= Self::calibrate_step_prob(p_raw, j, 0.0);
                prior_sum += prior_surv;
                surv *= Self::calibrate_step_prob(p_raw, j, logit_bias);
                let m = j + 1;
                out_tree.tokens.push(df_toks[j]);
                out_tree.parents.push(j as u8);
                out_tree.depths.push(m as u8);
                let prev_m = out_tree.anc_masks[j];
                out_tree.anc_masks.push(prev_m | (1u8 << m));
                out_tree.cum_probs.push(surv);
            }
            out_tree.raw_pred_acc = prior_sum;
            out_tree.is_linear = true;
            return Ok(secs);
        }

        // Best-First Hybrid `DFlash-2 + ShadowBurst` Tree Construction (`<= 8` nodes)
        let steps = (self.cfg.block_size - 1).min(7);
        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k;
        let eff_tk = top_k.min(32);

        #[derive(Clone, Copy)]
        struct NodeMeta {
            score: f32,
            raw_cum: f32,
            on_vit: bool,
            burst_idx: Option<u8>,
        }
        #[derive(Clone, Copy)]
        struct Cand {
            score: f32,
            cal_cum: f32,
            raw_cum: f32,
            parent: u8,
            depth: u8,
            tok: u32,
            on_vit: bool,
            burst_next: Option<u8>,
        }

        let mut node_meta = Vec::with_capacity(8);
        node_meta.push(NodeMeta {
            score: 10.0,
            raw_cum: 1.0,
            on_vit: true,
            burst_idx: burst_alt.map(|_| 0u8),
        });
        let mut cands: Vec<Cand> = Vec::with_capacity(32);
        let mut pred_vec = vec![0.0f32; rank];
        let mut q_row = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];

        let mut expand_node = |n_idx: usize,
                               tree: &Df2DraftTree,
                               metas: &[NodeMeta],
                               cands_out: &mut Vec<Cand>| {
            let d = tree.depths[n_idx] as usize;
            if d >= steps {
                return;
            }
            let p_tok = tree.tokens[n_idx];
            let p_cal_cum = tree.cum_probs[n_idx];
            let p_meta = metas[n_idx];

            self.pred_book.decode_row(p_tok, &mut pred_vec);
            let h_row = &self.sel_h_host[(1 + d) * rank..(2 + d) * rank];
            for r in 0..rank {
                q_row[r] = pred_vec[r] * h_row[r];
            }
            let mut step_sc = [(f32::NEG_INFINITY, 0u32); 32];
            let mut s_best = f32::NEG_INFINITY;
            for k in 0..eff_tk {
                let cand = self.top_ids_host[d * top_k + k];
                let unary = self.top_vals_host[d * top_k + k];
                self.succ_book.decode_row(cand, &mut succ_vec);
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += q_row[r] * succ_vec[r];
                }
                let sc = unary + dot;
                step_sc[k] = (sc, cand);
                if sc > s_best {
                    s_best = sc;
                }
            }
            let mut sum_exp = 0.0f32;
            let mut exps = [0.0f32; 32];
            if s_best.is_finite() {
                for k in 0..eff_tk {
                    let e = (step_sc[k].0 - s_best).max(-40.0).exp();
                    exps[k] = e;
                    sum_exp += e;
                }
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

            // Order this step's candidates by descending Markov score
            let mut order: [usize; 32] = std::array::from_fn(|i| i);
            order[..eff_tk].sort_unstable_by(|&a, &b| step_sc[b].0.total_cmp(&step_sc[a].0));

            let vit_tok = df_toks.get(d).copied();
            let burst_match = match (p_meta.burst_idx, burst_alt) {
                (Some(bi), Some((btoks, mlen))) if (bi as usize) < btoks.len() => {
                    let bt = btoks[bi as usize];
                    let agree = if eff_tk > 0 && step_sc[order[0]].1 == bt {
                        0usize
                    } else if (0..eff_tk).any(|i| step_sc[i].1 == bt) {
                        1usize
                    } else {
                        2usize
                    };
                    let rate = Self::lookup_prior_rate(mlen, d, agree);
                    Some((bt, bi + 1, rate))
                }
                _ => None,
            };
            let chain_rate = burst_match.map_or(0.0f32, |(_, _, r)| r);
            let mut reserved = chain_rate;
            let mut left = (1.0 - chain_rate).max(0.0);
            let mut prev_own = 1.0f32;
            let mut prev_prior_own = 1.0f32;
            let mut left_prior = (1.0 - chain_rate).max(0.0);
            let mut reserved_prior = chain_rate;
            let mut burst_covered = false;
            let fanout = if d <= 1 { 4usize } else { 2usize }.min(eff_tk);
            for &k in &order[..fanout] {
                let cand_tok = step_sc[k].1;
                let p_raw = (exps[k] * inv_sum).clamp(0.0, 1.0);
                let is_vit = p_meta.on_vit && (Some(cand_tok) == vit_tok);
                let joins_chain = burst_match.is_some_and(|(bt, _, _)| cand_tok == bt);
                let b_next = if joins_chain {
                    burst_covered = true;
                    burst_match.map(|(_, bn, _)| bn)
                } else {
                    None
                };

                let cap = if joins_chain { left + reserved } else { left };
                let est_cal = Self::calibrate_step_prob(p_raw, d, logit_bias);
                let raw_own = if joins_chain { est_cal.max(reserved) } else { est_cal };
                let own = raw_own.min(cap).min(if joins_chain { 1.0 } else { prev_own });
                if joins_chain {
                    left = (cap - own).max(0.0);
                    reserved = 0.0;
                } else {
                    left = (left - own).max(0.0);
                    prev_own = own;
                }

                let cap_pr = if joins_chain { left_prior + reserved_prior } else { left_prior };
                let est_pr = Self::calibrate_step_prob(p_raw, d, 0.0);
                let raw_own_pr = if joins_chain { est_pr.max(reserved_prior) } else { est_pr };
                let own_pr = raw_own_pr.min(cap_pr).min(if joins_chain { 1.0 } else { prev_prior_own });
                if joins_chain {
                    left_prior = (cap_pr - own_pr).max(0.0);
                    reserved_prior = 0.0;
                } else {
                    left_prior = (left_prior - own_pr).max(0.0);
                    prev_prior_own = own_pr;
                }

                // Prune low-probability off-Viterbi noise so confident rounds stay compact!
                if !is_vit && !joins_chain && own < 0.06 {
                    continue;
                }
                let cal_cum = p_cal_cum * own;
                let raw_cum = p_meta.raw_cum * own_pr;
                let score = cal_cum.min(p_meta.score - 1e-5);
                cands_out.push(Cand {
                    score,
                    cal_cum,
                    raw_cum,
                    parent: n_idx as u8,
                    depth: (d + 1) as u8,
                    tok: cand_tok,
                    on_vit: is_vit,
                    burst_next: b_next,
                });
            }
            // Make sure the Viterbi primary child is always considered even if outside top `fanout`
            if p_meta.on_vit {
                if let Some(vt) = vit_tok {
                    if !cands_out.iter().any(|c| c.parent == n_idx as u8 && c.tok == vt) {
                        if let Some(vk) = (0..eff_tk).find(|&k| step_sc[k].1 == vt) {
                            let p_raw = (exps[vk] * inv_sum).clamp(0.0, 1.0);
                            let p_cal = Self::calibrate_step_prob(p_raw, d, logit_bias).min(left);
                            let p_pr = Self::calibrate_step_prob(p_raw, d, 0.0).min(left_prior);
                            if p_cal > 0.01 {
                                let cal_cum = p_cal_cum * p_cal;
                                cands_out.push(Cand {
                                    score: cal_cum.min(p_meta.score - 1e-5),
                                    cal_cum,
                                    raw_cum: p_meta.raw_cum * p_pr,
                                    parent: n_idx as u8,
                                    depth: (d + 1) as u8,
                                    tok: vt,
                                    on_vit: true,
                                    burst_next: None,
                                });
                            }
                        }
                    }
                }
            }
            // Inject diverging `ShadowBurst` Prompt-Lookup branch into the same tree!
            if !burst_covered {
                if let Some((bt, bn, rate)) = burst_match {
                    if rate >= 0.08 {
                        let cal_cum = p_cal_cum * rate;
                        cands_out.push(Cand {
                            score: cal_cum.min(p_meta.score - 1e-5),
                            cal_cum,
                            raw_cum: p_meta.raw_cum * rate,
                            parent: n_idx as u8,
                            depth: (d + 1) as u8,
                            tok: bt,
                            on_vit: false,
                            burst_next: Some(bn),
                        });
                    }
                }
            }
        };

        expand_node(0, out_tree, &node_meta, &mut cands);
        while out_tree.tokens.len() < 1 + max_k && !cands.is_empty() {
            let mut best_ci = 0usize;
            for ci in 1..cands.len() {
                if cands[ci].score > cands[best_ci].score {
                    best_ci = ci;
                }
            }
            let chosen = cands.swap_remove(best_ci);
            let dup = (1..out_tree.tokens.len())
                .any(|m| out_tree.parents[m] == chosen.parent && out_tree.tokens[m] == chosen.tok);
            if dup {
                continue;
            }
            let new_idx = out_tree.tokens.len();
            let p_mask = out_tree.anc_masks[chosen.parent as usize];
            out_tree.tokens.push(chosen.tok);
            out_tree.parents.push(chosen.parent);
            out_tree.depths.push(chosen.depth);
            out_tree.anc_masks.push(p_mask | (1u8 << new_idx));
            out_tree.cum_probs.push(chosen.cal_cum);
            node_meta.push(NodeMeta {
                score: chosen.score,
                raw_cum: chosen.raw_cum,
                on_vit: chosen.on_vit,
                burst_idx: chosen.burst_next,
            });
            expand_node(new_idx, out_tree, &node_meta, &mut cands);
        }

        let built_k = out_tree.tokens.len() - 1;
        if built_k == 0 {
            return Ok(secs);
        }
        let best_take = if verify_all {
            built_k
        } else {
            let mut best_k = 0usize;
            let mut best_rate = 1.0 / costs[0].max(0.40);
            let mut exp_acc = 0.0f32;
            for cand_k in 1..=built_k {
                exp_acc += out_tree.cum_probs[cand_k];
                let rate = (1.0 + exp_acc) / costs[cand_k];
                if rate >= best_rate {
                    best_rate = rate;
                    best_k = cand_k;
                }
            }
            best_k
        };
        let keep_len = 1 + best_take;
        out_tree.tokens.truncate(keep_len);
        out_tree.parents.truncate(keep_len);
        out_tree.depths.truncate(keep_len);
        out_tree.anc_masks.truncate(keep_len);
        out_tree.cum_probs.truncate(keep_len);
        out_tree.raw_pred_acc = node_meta[1..keep_len].iter().map(|m| m.raw_cum).sum();
        out_tree.is_linear = (1..keep_len).all(|m| out_tree.parents[m] as usize == m - 1);
        Ok(secs)
    }
}
