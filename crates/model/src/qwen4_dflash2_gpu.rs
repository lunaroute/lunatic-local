//! Native Metal 4 / Vulkan `DFlash 2` Block-8 Speculative Drafter for Qwen 4 (`qwen4exp`).
//!
//! Supports `unsloth/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-*.gguf` (`general.architecture = "dflash"`
//! with `selector_hidden.weight` / `selector_predecessor.weight` / `selector_successor.weight`):
//! - 5 causal GQA-8 sliding-window (`SWA-2048`) layers with 2-tap grouped dynamic causal convolutions
//! - Taps target `attn_hc` mixed hidden states at `dflash.target_layers` (`[20, 24, 28, 32, 36]`)
//! - Lossless `49,152`-row `lm_head` shortlist (`45,056` static BPE/LaTeX/code prior + `4,096` dynamic UMA ring)
//! - Single pre-recorded Metal 4 `RecordedCmd` for `propose_block8` + low-rank bilinear Markov path walk
//!   (`0 MB` GPU wired codebook overhead; `< 15 us` CPU NEON decode of only the `1 + 16` candidate rows/step).

use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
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
        // `DF2_ATTN_PREP` writes the V-noise plane at a hard-coded block-8 offset
        // (`(8 * kv_dim) >> 1` in `qwen4_ops.{comp,metal}`) while `DF2_ATTN_RING` reads at
        // `bs * kv_dim2`: any other block_size writes past the `i_blk_kv_noise` buffer
        // (bs < 8, an OOB GPU store) or mis-addresses the plane (bs > 8).
        ensure!(
            block_size == 8,
            "unsupported DFlash2 dflash.block_size={block_size}: the DFlash2 attention kernels are fixed to block_size=8"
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
        cands.sort();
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
    Ok(match c {
        Canonical::Q8 => Q4_MM_Q8,
        Canonical::Q4K => Q4_MM_Q4K,
        Canonical::Q5K => Q4_MM_Q5K,
        Canonical::Q6K => Q4_MM_Q6K,
        Canonical::Bf16 => Q4_MM_BF16,
        Canonical::F16 => Q4_MM_F16,
        Canonical::F32 => Q4_MM_F32,
        Canonical::Nvfp4 => Q4_MM_NVFP4,
        Canonical::Iq4Xs => Q4_MM_IQ4XS,
        Canonical::Iq2S => Q4_MM_IQ2S,
        Canonical::Iq3Xxs => Q4_MM_IQ3XXS,
        Canonical::Iq3S => Q4_MM_IQ3S,
        Canonical::Q2K => Q4_MM_Q2K,
        Canonical::Q3K => Q4_MM_Q3K,
        Canonical::Iq2Xs => Q4_MM_IQ2XS,
        Canonical::Iq2Xxs => Q4_MM_IQ2XXS,
        Canonical::Iq1S => Q4_MM_IQ1S,
        Canonical::Iq1M => Q4_MM_IQ1M,
        Canonical::Q4_0 => Q4_MM_Q4_0,
        Canonical::Q4_1 => Q4_MM_Q4_1,
        Canonical::Q5_0 => Q4_MM_Q5_0,
        Canonical::Q5_1 => Q4_MM_Q5_1,
        Canonical::Iq4Nl => Q4_MM_IQ4NL,
    })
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
        Self::open_impl(draft_path, g_tgt, sc_tgt, gpu, max_commit, false)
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

        // Build target `lm_head` shortlist (`49,152` default, or full vocab when small)
        let req_sl: usize = std::env::var("LUNATIC_DFLASH2_VOCAB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(49_152);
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
            let dyn_cap = 4096usize.min(short_cap / 8);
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
            for tid in full_vocab.saturating_sub(512)..full_vocab {
                push_tok(tid, &mut d2t, &mut t2d, static_len);
            }
            for tid in 0..8192.min(full_vocab) {
                push_tok(tid, &mut d2t, &mut t2d, static_len);
            }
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
                    })
                };
                for (tid, s) in tok_strs.iter().enumerate() {
                    if d2t.len() >= static_len {
                        break;
                    }
                    if is_ascii_or_math(s) {
                        push_tok(tid, &mut d2t, &mut t2d, static_len);
                    }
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

        // ---- 1. Context Commit Pipelines (`BN=16` for verify `1..=8`, `BN=64` for prefill chunks) ----
        let d = &keep[i_dummy];
        let tab_b = &keep[i_tab];
        let p_fc_sm = push_pipe(
            &mut pipes,
            pipe_q4_mm(gpu, w_fc.fmt, true, 0, 64, 16, &keep[w_fc.ci], &keep[w_fc.pi], &keep[i_taps_f16], &keep[i_ctx_f32], tab_b, d)?,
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
                pipe_q4_mm(gpu, lw.w_k.fmt, true, 0, 64, 16, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_ctx_f16], &keep[i_ctx_k], tab_b, d)?,
            );
            let p_k_lg = push_pipe(
                &mut pipes,
                pipe_q4_mm(gpu, lw.w_k.fmt, true, 0, 64, 64, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_ctx_f16], &keep[i_ctx_k], tab_b, d)?,
            );
            let p_v_sm = push_pipe(
                &mut pipes,
                pipe_q4_mm(gpu, lw.w_v.fmt, true, 0, 64, 16, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_ctx_f16], &keep[i_ctx_v], tab_b, d)?,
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

            if gpu.coop_mat_i8_rdna3 && kq_layout_c(w_fc.fmt).is_some() && w_fc.k % 256 == 0 {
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
                meta.push((p_fc_sm, w_fc.rows.div_ceil(64), n32.div_ceil(16), 1, false));
            }

            pushes.push(q4_op_push(PF_OP_RMS_NORM_F16, h as u32, 0, 0, 0, 0, cfg.rms_eps, 0.0));
            meta.push((p_enc_norm, 1, n32, 1, true));

            let use_kq_kv = gpu.coop_mat_i8_rdna3
                && !lws.is_empty()
                && kq_layout_c(lws[0].w_k.fmt).is_some()
                && lws[0].w_k.k % 256 == 0;
            if use_kq_kv {
                let has_asum = u32::from(lws[0].w_k.fmt == Q4_MM_Q4K);
                let pq = push_pipe(
                    &mut pipes,
                    pipe_q4_op(gpu, Q4_OP_F16_TO_Q8, 1, &keep[i_ctx_f16], &keep[i_blk_q8], &keep[i_blk_sa], d, d, d)?,
                );
                pushes.push(q4_op_push(Q4_OP_F16_TO_Q8, h as u32, has_asum, 0, 0, 0, 0.0, 0.0));
                meta.push((pq, (h / 256) as u32, n32, 1, true));
            }

            for (il, cl) in commit_layers.iter().enumerate() {
                if use_kq_kv {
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
                    meta.push((cl.p_k_sm, cl.k_rows.div_ceil(64), n32.div_ceil(16), 1, true));
                    pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
                    meta.push((cl.p_v_sm, cl.k_rows.div_ceil(64), n32.div_ceil(16), 1, false));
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
            let bm_prop = if cfg!(target_os = "macos") { 32u32 } else { 64u32 };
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
                let p = push_pipe(
                    pipes,
                    pipe_q4_mm(gpu, w.fmt, true, 0, bm_prop, bn, &keep[w.ci], &keep[w.pi], &keep[x_idx], &keep[y_idx], &keep[i_tab], &keep[i_dummy])?,
                );
                let pc = PcQ4Mm { m: w.rows, n: bs32, k: w.k, split_k: 1, hc: 1 };
                pushes.push(bytemuck::bytes_of(&pc).to_vec());
                meta.push((p, w.rows.div_ceil(bm_prop), bs32.div_ceil(bn), 1, bar));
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

                let split_ring = (flint || xe_glimmer) && cfg!(target_os = "linux") && gpu.coopmat.f16_m == 8;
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

            // 3. Shortlist LM head + selector_hidden in parallel -> TOPK16 on proposal rows `1..bs`!
            // Target `lm_head` (shortlist or full vocab) + `selector_hidden`
            if gpu.coop_mat_i8_rdna3 && kq_layout(lm_fmt).is_some() && h % 256 == 0 {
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

            add_mm8(&mut pipes, &mut pushes, &mut meta, &w_sel_h, i_blk_norm_f16, i_sel_h_out, false)?;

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
                    &keep[i_dummy],
                    &keep[i_dummy],
                )?,
            );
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

    /// Commit `count` verified target tap rows already staged in `self.keep[self.i_taps_f16]` at `start_pos`.
    pub fn commit_staged_taps(&self, gpu: &Gpu, count: usize, start_pos: u32) -> Result<f64> {
        if count == 0 {
            return Ok(0.0);
        }
        ensure!(count <= self.max_commit, "DFlash2 commit count {count} > max_commit {}", self.max_commit);
        let frame = [start_pos, count as u32, 0, 0];
        gpu.write_buf(&self.keep[self.i_commit_frame], bytemuck::cast_slice(&frame))?;
        if count < self.cmd_commit_small.len() {
            if let Some(ref cmd) = self.cmd_commit_small[count] {
                return gpu.submit_recorded(cmd);
            }
        }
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
        let items: Vec<Item> = meta
            .iter()
            .enumerate()
            .map(|(idx, &(pi, gx, gy, gz, bar))| Item::Dispatch3(&self.pipes[pi], &pushes[idx], gx, gy, gz, bar))
            .collect();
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
        gpu.write_buf(self.anchor_buf(), bytemuck::cast_slice(anchor_emb_f32))?;
        self.propose_staged(gpu, anchor_tok, ctx_pos, out_block)
            .map(|(secs, _)| secs)
    }

    pub(crate) fn anchor_buf(&self) -> &Buf { &self.keep[self.i_anchor_emb] }

    /// Return GPU seconds and the smallest reranked top-two gap in the first four proposals.
    pub(crate) fn propose_staged(
        &mut self, gpu: &Gpu, anchor_tok: u32, ctx_pos: u32, out_block: &mut Vec<u32>,
    ) -> Result<(f64, f32)> {
        let bs = self.cfg.block_size;
        let steps = bs - 1;
        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k;
        let frame = [ctx_pos, anchor_tok, 0, 0];
        gpu.write_buf(&self.keep[self.i_propose_frame], bytemuck::cast_slice(&frame))?;
        let secs = gpu.submit_recorded(&self.cmd_propose)?;

        gpu.read_buf(&self.keep[self.i_top_vals], bytemuck::cast_slice_mut(&mut self.top_vals_host))?;
        gpu.read_buf(&self.keep[self.i_top_ids], bytemuck::cast_slice_mut(&mut self.top_ids_host))?;
        gpu.read_buf(&self.keep[self.i_sel_h_out], bytemuck::cast_slice_mut(&mut self.sel_h_host))?;

        out_block.clear();
        out_block.reserve(bs);
        out_block.push(anchor_tok);

        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut q_vec = vec![0.0f32; rank];
        let mut pred_tok = anchor_tok;
        let mut margin = f32::INFINITY;

        for step in 0..steps {
            self.pred_book.decode_row(pred_tok, &mut pred_vec);
            // Row zero is the anchor; proposals start at row one.
            let h_row = &self.sel_h_host[(1 + step) * rank..(2 + step) * rank];
            for r in 0..rank {
                q_vec[r] = pred_vec[r] * h_row[r];
            }

            let mut best_score = f32::NEG_INFINITY;
            let mut second = f32::NEG_INFINITY;
            let mut best_tok = self.top_ids_host[step * top_k];
            for k in 0..top_k {
                let cand = self.top_ids_host[step * top_k + k];
                let unary = self.top_vals_host[step * top_k + k];
                self.succ_book.decode_row(cand, &mut succ_vec);
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += q_vec[r] * succ_vec[r];
                }
                let score = unary + dot;
                if score > best_score {
                    second = best_score;
                    best_score = score;
                    best_tok = cand;
                } else if score > second {
                    second = score;
                }
            }
            if step < 4 {
                margin = margin.min(best_score - second);
            }
            out_block.push(best_tok);
            pred_tok = best_tok;
        }
        Ok((secs, margin))
    }
}
