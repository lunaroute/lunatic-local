//! Native Apple Silicon Metal 4 / Vulkan `DFlash` Block-Diffusion Speculative Drafter (`DFlashGpu`).
//!
//! Executes all `B - 1` (`15`) `<MASK>` draft tokens in parallel in a **single** 6-layer non-causal
//! transformer pass conditioned on injected multi-layer target hidden states (`fc` + `enc.output_norm`),
//! borrowing the target model's `token_embd.weight` / `output.weight` with zero duplicate VRAM.
use crate::gpu::GpuDecode;
use crate::gpu_prefill::PfCmd;
use anyhow::{ensure, Context, Result};
use gguf::Gguf;
use kernels::elementwise;
#[cfg(target_os = "macos")]
use kernels::{attn_pipe, elementwise::Elem};
#[cfg(not(target_os = "macos"))]
use wave32::{attn_pipe, Elem};
use kernels::qwen4::{canonical_mm_fmt, pipe_q4_mm_acc, PcQ4Mm};
use kernels::{tables_u32, upload_sidecar_stream, AttnPush, Resident};

// Only DFlash uses the six-buffer block diffusion ABI on Vulkan.
#[cfg(not(target_os = "macos"))]
mod wave32 {
    use super::*;
    pub struct Elem { pub pipe: Pipe }
    pub fn attn_pipe(gpu: &Gpu, a: &Buf, b: &Buf, w: &Buf, v: &Buf, out: &Buf, y: &Buf) -> Result<Pipe> {
        // The push block covers `AttnPush` (32 B: `pos` full width + appended `meta` word) so
        // `op == 4` can read `n_tok` from `meta`; elementwise dispatches pad `meta = 0` to 32 B.
        gpu.new_pipe_sg(kernels::DFLASH35_SPV, &[a, b, w, v, out, y], std::mem::size_of::<AttnPush>() as u32, 256, &[], 32)
    }
    impl Elem {
        pub fn new(gpu: &Gpu, a: &Buf, b: &Buf, w: &Buf, v: &Buf, out: &Buf) -> Result<Self> {
            Ok(Self { pipe: attn_pipe(gpu, a, b, w, v, out, b)? })
        }
        pub fn new_ext(gpu: &Gpu, a: &Buf, b: &Buf, w: &Buf, v: &Buf, out: &Buf, y: &Buf, _: &Buf) -> Result<Self> {
            Ok(Self { pipe: attn_pipe(gpu, a, b, w, v, out, y)? })
        }
    }
}

fn elem_push(op: u32, n: u32, p0: f32, p1: f32, a0: u32, a1: u32, a2: u32) -> Vec<u8> {
    let mut p = elementwise::push(op, n, p0, p1, a0, a1, a2);
    if cfg!(not(target_os = "macos")) {
        p.extend_from_slice(&0u32.to_ne_bytes());
    }
    p
}
use quant::Canonical;
use sidecar::Sidecar;
use vk::{Buf, Gpu, Item, Pipe};

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub n_swa: usize,
    pub is_swa: Vec<bool>,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub mask_token_id: u32,
}

impl DFlashConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").unwrap_or("");
        ensure!(arch == "dflash", "expected general.architecture=dflash, got {arch:?}");
        let n_layer = m.get_u32("dflash.block_count").context("dflash.block_count")? as usize;
        let n_embd = m.get_u32("dflash.embedding_length").context("dflash.embedding_length")? as usize;
        let n_ff = m.get_u32("dflash.feed_forward_length").context("dflash.feed_forward_length")? as usize;
        let n_head = m.get_u32("dflash.attention.head_count").context("dflash.attention.head_count")? as usize;
        let n_head_kv = m.get_u32("dflash.attention.head_count_kv").context("dflash.attention.head_count_kv")? as usize;
        let head_dim = m.get_u32("dflash.attention.key_length").unwrap_or(128) as usize;
        let rope_dim = m.get_u32("dflash.rope.dimension_count").unwrap_or(head_dim as u32) as usize;
        let rope_base = m.get_f32("dflash.rope.freq_base").unwrap_or(10_000_000.0);
        let rms_eps = m.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let n_swa = m.get_u32("dflash.attention.sliding_window").unwrap_or(0) as usize;
        let is_swa = m
            .get_bool_array("dflash.attention.sliding_window_pattern")
            .unwrap_or_else(|| vec![false; n_layer]);
        let block_size = m.get_u32("dflash.block_size").unwrap_or(16) as usize;
        let target_layers: Vec<usize> = m
            .get_u32_array("dflash.target_layers")
            .or_else(|| m.get_u32_array("dflash.target_layer_ids"))
            .context("dflash.target_layers")?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let mask_token_id = m
            .get_u32("tokenizer.ggml.mask_token_id")
            .or_else(|| m.get_u32("dflash.mask_token_id"))
            .unwrap_or(248077);
        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_base,
            rms_eps,
            n_swa,
            is_swa,
            block_size,
            target_layers,
            mask_token_id,
        })
    }
}

pub struct DraftBlockOut {
    pub top1: Vec<u32>,
    pub p1: Vec<f32>,
    pub top2: Vec<u32>,
    pub p2: Vec<f32>,
}

impl DraftBlockOut {
    /// Wave32 verifies the alternative lazily, so it needs a useful tail
    /// rather than spare rows in a fixed Metal verification tier.
    pub(crate) fn wave_fork(&self) -> Option<(usize, u32)> {
        let mut reach = 1.0;
        let mut best = 0.0;
        let mut fork = None;
        for i in 0..self.top1.len().saturating_sub(1) {
            let gain = reach * self.p2[i] * self.p1[i + 1];
            if self.p2[i] >= 0.08 && self.top1[i] != self.top2[i] && gain > best {
                best = gain;
                fork = Some((i, self.top2[i]));
            }
            reach *= self.p1[i];
        }
        fork
    }

    /// Closed-form survival-weighted expected-gain 2-branch `Weaver` tree planner
    /// (`zero-extra-row-in-row-branch-verify`):
    /// Never steps up above `1 + d_raw`'s verify tier (`4`, `8`, or `16`).
    /// - Uses free slack slots in the tier (`1 + d_raw < tier_cap`) by ranking candidate forks `b` by
    ///   cumulative survival `surv[b] * p2[b] * (1 + cont)` rather than raw `p2[b]`.
    /// - When `1 + d_raw == tier_cap` (e.g. `8/8` or `16/16` full chain), trades the last `1` or `2`
    ///   low-survival tail slots for an early rank-2 side branch whenever expected branch gain exceeds
    ///   expected tail survival (`gain_b > tail_loss + 0.02`).
    /// Returns `(req_tokens, d_main, branch_opt)`.
    pub fn plan_weaver_tree(
        &self,
        pending: u32,
        p_min: f32,
        enable_weaver: bool,
    ) -> (Vec<u32>, usize, Option<(usize, usize)>) {
        let n_draft = self.top1.len();
        let d_raw = if p_min > 0.0 {
            self.p1.iter().take_while(|&&p| p >= p_min).count()
        } else {
            n_draft
        };
        let l_raw = 1 + d_raw;
        let tier_cap = if l_raw <= 4 {
            4usize
        } else if l_raw <= 8 {
            8usize
        } else {
            16usize
        };

        if !enable_weaver || d_raw == 0 {
            let mut req = Vec::with_capacity(l_raw);
            req.push(pending);
            req.extend_from_slice(&self.top1[..d_raw]);
            return (req, d_raw, None);
        }

        // `reach_surv[b]` = probability top-1 chain reaches draft slot `b` (`prod_{j < b} p1[j]`).
        // `pass_surv[j]`  = probability top-1 chain survives through slot `j` (`prod_{m <= j} p1[m]`).
        let mut reach_surv = [0.0f32; 16];
        let mut pass_surv = [0.0f32; 16];
        let mut cur = 1.0f32;
        for j in 0..n_draft.min(16) {
            reach_surv[j] = cur;
            cur *= self.p1[j].clamp(0.0, 1.0);
            pass_surv[j] = cur;
        }

        let d_main = d_raw;
        let mut chosen_fork: Option<usize> = None;

        if l_raw < tier_cap {
            // Free slack slots exist in `tier_cap`: zero tail loss; note DFlash v1 predicts slots in parallel
            // (marginal `p1`, not conditional), so score forks by `p2[b]` with a 2nd-token continuation bonus!
            let free = tier_cap - l_raw;
            let scan_hi = d_raw.min(7);
            let mut best_gain = 0.0f32;
            for b in 0..scan_hi {
                if self.p2[b] < 0.08 || self.top2[b] == self.top1[b] {
                    continue;
                }
                let cont = if free >= 2 && b + 1 < n_draft && (p_min <= 0.0 || self.p1[b + 1] >= p_min) {
                    self.p1[b + 1].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let gain = self.p2[b] * (1.0 + 0.25 * cont);
                if gain > best_gain {
                    best_gain = gain;
                    chosen_fork = Some(b);
                }
            }
        }

        let l_main = 1 + d_main;
        let mut req = Vec::with_capacity(tier_cap);
        req.push(pending);
        req.extend_from_slice(&self.top1[..d_main]);

        let mut branch = None;
        if let Some(b) = chosen_fork {
            if b + 1 < l_main && l_main < tier_cap {
                let free = tier_cap - l_main;
                req.push(self.top2[b]);
                for k in 1..free {
                    if b + k < n_draft && (p_min <= 0.0 || self.p1[b + k] >= p_min) {
                        req.push(self.top1[b + k]);
                    } else {
                        break;
                    }
                }
                branch = Some((l_main, b));
            }
        }
        (req, d_main, branch)
    }
}

#[derive(Clone, Copy)]
struct MmPipes {
    p64: usize, // BN=64 (prefill inject)
    p16: usize, // BN=16 (draft B=9..16 & step inject)
    p8: usize,  // BN=8  (draft B=2..8  & step inject)
    bm_16: u32,
    bm_8: u32,
    rows: u32,
    k: u32,
}

struct DfLayer {
    i_kv_k: usize,
    i_kv_v: usize,
    // KV cache injection pipes (reads `i_ctx_f16` -> `i_k_inj`, `i_v_inj` -> `kv_k`, `kv_v`)
    mm_k_inj: MmPipes,
    mm_v_inj: MmPipes,
    p_k_inj_prep: usize,
    // Block-diffusion draft pipes (`B <= 16` tokens)
    p_attn_norm: usize,
    mm_q: MmPipes,
    mm_k: MmPipes,
    mm_v: MmPipes,
    p_q_prep: usize,
    p_k_prep: usize,
    p_attend: usize,
    mm_out: MmPipes,
    p_ffn_norm: usize,
    mm_ffn_gate: MmPipes,
    mm_ffn_up: MmPipes,
    p_swiglu: usize,
    mm_ffn_down: MmPipes,
    swa_ctx: u32,
}

pub struct DFlashGpu {
    pub cfg: DFlashConfig,
    pub max_inject: usize,
    pub draft_vocab: u32,
    pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    mm_fc: MmPipes,
    p_enc_norm: usize,
    layers: Vec<DfLayer>,
    p_out_norm: usize,
    mm_lm: MmPipes,
    p_am1: usize,
    p_am2: usize,
    p_weaver: Option<usize>,
    i_h: usize,
    i_draft_out: usize,
    mask_embd: Vec<f32>,
    // Optional lossless `32K`–`49K` draft LM-head shortlist + 512-slot GPU-to-GPU dynamic prompt/session overlay:
    shortlist: Option<ShortlistLm>,
}

struct ShortlistLm {
    lm_meta_idx: usize,
    i_codes: usize,
    i_params: usize,
    codes_row: u64,
    params_row: u64,
    static_len: usize,
    dyn_cap: usize,
    dyn_cursor: usize,
    d2t: Vec<u32>,
    t2d: Vec<u32>,
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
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

fn dequant_tok_embd(g: &Gguf, tok: u32, e: usize) -> Result<Vec<f32>> {
    let t_emb = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd")?;
    let emb_bytes = g.tensor_bytes("token_embd.weight")?;
    let canon = Canonical::from_ggml(t_emb.ty.unwrap()).unwrap();
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let bpr = e.div_ceil(be);
    let start = tok as usize * bpr;
    let mut dst = vec![0f32; e];
    for (bi, src) in emb_bytes[start * bb..(start + bpr) * bb].chunks_exact(bb).enumerate() {
        quant::dequant_block(canon, src, &mut dst[bi * be..(bi + 1) * be]);
    }
    Ok(dst)
}

fn mm_fmt(c: Canonical) -> Result<u32> {
    Ok(canonical_mm_fmt(c))
}

impl DFlashGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dec: &GpuDecode,
        taps_f16: &Buf,
        g_tgt: &Gguf,
        sc_tgt: &Sidecar,
        g_dft: &Gguf,
        sc_dft: &Sidecar,
        gpu: &Gpu,
        max_inject: usize,
    ) -> Result<Self> {
        Self::build(Some(dec), dec.ctx as usize, dec.cfg.n_embd as usize, dec.vocab as usize,
            taps_f16, g_tgt, sc_tgt, g_dft, sc_dft, gpu, max_inject)
    }

    pub(crate) fn build(
        dec: Option<&GpuDecode>, ctx: usize, width: usize, vocab: usize,
        taps_f16: &Buf, g_tgt: &Gguf, sc_tgt: &Sidecar, g_dft: &Gguf,
        sc_dft: &Sidecar, gpu: &Gpu, max_inject: usize,
    ) -> Result<Self> {
        let cfg = DFlashConfig::from_gguf(g_dft)?;
        ensure!(cfg.n_embd == width, "DFlash n_embd {} != target {width}", cfg.n_embd);
        #[cfg(not(target_os = "macos"))]
        ensure!(gpu.coopmat.f16_m == 16 && cfg.head_dim == 128 && cfg.rope_dim <= 128
            && cfg.rope_dim % 4 == 0 && cfg.n_head_kv > 0 && cfg.n_head % cfg.n_head_kv == 0
            && (2..=16).contains(&cfg.block_size) && ctx <= 65536,
            "DFlash Wave32 requires 128-wide GQA, block <=16 and ctx <=65536");
        let e = cfg.n_embd;
        let ffn = cfg.n_ff;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let bmax = cfg.block_size.max(16);
        let inj_cap = max_inject.max(bmax);
        ensure!((cfg.mask_token_id as usize) < vocab, "DFlash mask token outside target vocabulary");

        let mask_embd = dequant_tok_embd(g_tgt, cfg.mask_token_id, e)?;

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();

        let i_dummy = alloc_bytes(&mut keep, gpu, 64)?;
        let tv = tables_u32();
        let i_tab = alloc_bytes(&mut keep, gpu, (tv.len() * 4) as u64)?;
        gpu.write_buf(&keep[i_tab], bytemuck::cast_slice(&tv))?;

        // Context injection buffers (`[inj_cap, ...]`)
        let i_ctx_f32 = alloc_bytes(&mut keep, gpu, (inj_cap * e * 4) as u64)?;
        let i_ctx_f16 = alloc_bytes(&mut keep, gpu, (inj_cap * e * 2) as u64)?;
        let i_k_inj = alloc_bytes(&mut keep, gpu, (inj_cap * nkv * hd * 4) as u64)?;
        let i_v_inj = alloc_bytes(&mut keep, gpu, (inj_cap * nkv * hd * 4) as u64)?;

        // Block-diffusion draft buffers (`[bmax, ...]`)
        let i_h = alloc_bytes(&mut keep, gpu, (bmax * e * 4) as u64)?;
        let i_x_f16 = alloc_bytes(&mut keep, gpu, (bmax * e * 2) as u64)?;
        let i_y = alloc_bytes(&mut keep, gpu, (bmax * e * 2) as u64)?;
        let i_q = alloc_bytes(&mut keep, gpu, (bmax * nh * hd * 4) as u64)?;
        let i_k = alloc_bytes(&mut keep, gpu, (bmax * nkv * hd * 4) as u64)?;
        let i_v = alloc_bytes(&mut keep, gpu, (bmax * nkv * hd * 4) as u64)?;
        let i_mid16 = alloc_bytes(&mut keep, gpu, (bmax * ffn.max(nh * hd) * 2) as u64)?;
        let i_gate = alloc_bytes(&mut keep, gpu, (bmax * 2 * ffn * 2) as u64)?;
        let i_up = alloc_bytes(&mut keep, gpu, (bmax * ffn * 2) as u64)?;
        let i_logits = alloc_bytes(&mut keep, gpu, (bmax * vocab * 4) as u64)?;
        let i_am_vals = alloc_bytes(&mut keep, gpu, (bmax * 128 * 4) as u64)?;
        let i_am_idxs = alloc_bytes(&mut keep, gpu, (bmax * 64 * 4) as u64)?;
        let i_draft_out = alloc_bytes(&mut keep, gpu, (bmax * 4 * 4) as u64)?;

        let upload_dft_w = |keep: &mut Vec<Buf>, name: &str| -> Result<(usize, usize, u32, u32, u32)> {
            let plan = Resident::plan(sc_dft, name)?;
            let fmt = mm_fmt(plan.canonical)?;
            let ent = sc_dft
                .tensor(name)
                .with_context(|| format!("missing DFlash sidecar tensor {name}"))?
                .clone();
            let cb = upload_sidecar_stream(gpu, sc_dft, ent.codes_off, sc_dft.codes(&ent))?;
            keep.push(cb);
            let ci = keep.len() - 1;
            let pb = if ent.params_len > 0 {
                upload_sidecar_stream(gpu, sc_dft, ent.params_off, sc_dft.params(&ent))?
            } else {
                gpu.alloc(4)?
            };
            keep.push(pb);
            let pi = keep.len() - 1;
            Ok((ci, pi, fmt, plan.rows, plan.weights_per_row))
        };

        let make_pipes = |pipes: &mut Vec<Pipe>,
                          keep: &[Buf],
                          ci: usize,
                          pi: usize,
                          fmt: u32,
                          rows: u32,
                          k: u32,
                          x_buf: &Buf,
                          y_buf: &Buf,
                          out_f16: bool,
                          need_p64: bool|
         -> Result<MmPipes> {
            let bm_16 = if cfg!(target_os = "macos") { 32 } else { 64 };
            // Apple7..9 (M1-M4): `32x8` (`BK=64`) hits the 4-WG/core software-pipelined kernel;
            // Apple10+  (M5+):   `64x8` (`SUB_M=16`) on `rows >= 2048` unlocks hardware NAX `matmul2d`!
            let bm_8 = if cfg!(target_os = "macos") && (!gpu.has_nax() || rows < 2048) { 32 } else { 64 };
            let p16 = push_pipe(
                pipes,
                pipe_q4_mm_acc(
                    gpu,
                    fmt,
                    true,
                    u32::from(out_f16),
                    bm_16,
                    16,
                    false,
                    &keep[ci],
                    &keep[pi],
                    x_buf,
                    y_buf,
                    &keep[i_tab],
                    &keep[i_dummy],
                )?,
            );
            let p8 = if cfg!(target_os = "macos") {
                push_pipe(
                    pipes,
                    pipe_q4_mm_acc(
                        gpu,
                        fmt,
                        true,
                        u32::from(out_f16),
                        bm_8,
                        8,
                        false,
                        &keep[ci],
                        &keep[pi],
                        x_buf,
                        y_buf,
                        &keep[i_tab],
                        &keep[i_dummy],
                    )?,
                )
            } else {
                p16
            };
            let p64 = if need_p64 {
                push_pipe(
                    pipes,
                    pipe_q4_mm_acc(
                        gpu,
                        fmt,
                        true,
                        u32::from(out_f16),
                        64,
                        64,
                        false,
                        &keep[ci],
                        &keep[pi],
                        x_buf,
                        y_buf,
                        &keep[i_tab],
                        &keep[i_dummy],
                    )?,
                )
            } else {
                p16
            };
            Ok(MmPipes { p64, p16, p8, bm_16, bm_8, rows, k })
        };

        // 1. Target feature fusion encoder: `fc.weight` (`[n_taps * E -> E]`) + `enc.output_norm.weight`
        let (fc_c, fc_p, fc_fmt, fc_rows, fc_k) = upload_dft_w(&mut keep, "fc.weight")?;
        ensure!(fc_rows as usize == e && fc_k as usize == cfg.target_layers.len() * e,
            "DFlash fc.weight does not match target tap geometry");
        let mm_fc = make_pipes(&mut pipes, &keep, fc_c, fc_p, fc_fmt, fc_rows, fc_k, taps_f16, &keep[i_ctx_f32], false, true)?;
        let enc_nw = upload_f32(
            &mut keep,
            gpu,
            &dequant_1d(g_dft, "enc.output_norm.weight")
                .or_else(|_| dequant_1d(g_dft, "hidden_norm.weight"))?,
        )?;
        let p_enc_norm = push_pipe(
            &mut pipes,
            Elem::new_ext(
                gpu,
                &keep[i_ctx_f32],
                &keep[i_dummy],
                &keep[enc_nw],
                &keep[i_dummy],
                &keep[i_ctx_f16],
                &keep[i_dummy],
                &keep[i_dummy],
            )?
            .pipe,
        );

        // 2. 6 non-causal DFlash transformer layers + dedicated FP16 KV caches (`2 * 6 * ctx * 8 * 128 * 2B = 48 MiB @ ctx=2048`)
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let kv_bytes = (ctx * nkv * hd * 2) as u64;
            let i_kv_k = alloc_bytes(&mut keep, gpu, kv_bytes)?;
            let i_kv_v = alloc_bytes(&mut keep, gpu, kv_bytes)?;

            let anw = upload_f32(&mut keep, gpu, &dequant_1d(g_dft, &format!("blk.{il}.attn_norm.weight"))?)?;
            let fnw = upload_f32(&mut keep, gpu, &dequant_1d(g_dft, &format!("blk.{il}.ffn_norm.weight"))?)?;
            let qnw = upload_f32(&mut keep, gpu, &dequant_1d(g_dft, &format!("blk.{il}.attn_q_norm.weight"))?)?;
            let knw = upload_f32(&mut keep, gpu, &dequant_1d(g_dft, &format!("blk.{il}.attn_k_norm.weight"))?)?;

            let (qc, qp, qfmt, qrows, qk) = upload_dft_w(&mut keep, &format!("blk.{il}.attn_q.weight"))?;
            let (kc, kp, kfmt, krows, kk) = upload_dft_w(&mut keep, &format!("blk.{il}.attn_k.weight"))?;
            let (vc, vp, vfmt, vrows, vk) = upload_dft_w(&mut keep, &format!("blk.{il}.attn_v.weight"))?;
            let (oc, op, ofmt, orows, ok) = upload_dft_w(&mut keep, &format!("blk.{il}.attn_output.weight"))?;
            let (gc, gp, gfmt, grows, gk) = upload_dft_w(&mut keep, &format!("blk.{il}.ffn_gate.weight"))?;
            let (uc, up, ufmt, urows, uk) = upload_dft_w(&mut keep, &format!("blk.{il}.ffn_up.weight"))?;
            let (dc, dp, dfmt, drows, dk) = upload_dft_w(&mut keep, &format!("blk.{il}.ffn_down.weight"))?;

            ensure!(qrows as usize == nh * hd && krows as usize == nkv * hd && vrows == krows
                && orows as usize == e && ok == qrows && grows as usize == ffn && urows == grows
                && drows as usize == e && dk == grows
                && [qk, kk, vk, gk, uk].iter().all(|&k| k as usize == e),
                "DFlash layer {il} projection dimensions disagree with metadata");
            let mm_k_inj = make_pipes(&mut pipes, &keep, kc, kp, kfmt, krows, kk, &keep[i_ctx_f16], &keep[i_k_inj], false, true)?;
            let mm_v_inj = make_pipes(&mut pipes, &keep, vc, vp, vfmt, vrows, vk, &keep[i_ctx_f16], &keep[i_v_inj], false, true)?;
            let p_k_inj_prep = push_pipe(
                &mut pipes,
                Elem::new(gpu, &keep[i_k_inj], &keep[i_v_inj], &keep[knw], &keep[i_kv_k], &keep[i_kv_v])?.pipe,
            );

            let p_attn_norm = push_pipe(
                &mut pipes,
                Elem::new_ext(gpu, &keep[i_h], &keep[i_dummy], &keep[anw], &keep[i_dummy], &keep[i_x_f16], &keep[i_y], &keep[i_dummy])?.pipe,
            );
            let mm_q = make_pipes(&mut pipes, &keep, qc, qp, qfmt, qrows, qk, &keep[i_x_f16], &keep[i_q], false, false)?;
            let mm_k = make_pipes(&mut pipes, &keep, kc, kp, kfmt, krows, kk, &keep[i_x_f16], &keep[i_k], false, false)?;
            let mm_v = make_pipes(&mut pipes, &keep, vc, vp, vfmt, vrows, vk, &keep[i_x_f16], &keep[i_v], false, false)?;

            // Ungated Q norm + 128-dim RoPE in-place on `i_q`!
            let p_q_prep = push_pipe(
                &mut pipes,
                Elem::new(gpu, &keep[i_q], &keep[i_dummy], &keep[qnw], &keep[i_dummy], &keep[i_q])?.pipe,
            );
            let p_k_prep = push_pipe(
                &mut pipes,
                Elem::new(gpu, &keep[i_k], &keep[i_v], &keep[knw], &keep[i_kv_k], &keep[i_kv_v])?.pipe,
            );
            let p_attend = push_pipe(
                &mut pipes,
                attn_pipe(gpu, &keep[i_q], &keep[i_dummy], &keep[i_kv_k], &keep[i_kv_v], &keep[i_mid16], &keep[i_dummy])?,
            );
            let mm_out = make_pipes(&mut pipes, &keep, oc, op, ofmt, orows, ok, &keep[i_mid16], &keep[i_y], true, false)?;

            let p_ffn_norm = push_pipe(
                &mut pipes,
                Elem::new_ext(gpu, &keep[i_h], &keep[i_dummy], &keep[fnw], &keep[i_dummy], &keep[i_x_f16], &keep[i_y], &keep[i_dummy])?.pipe,
            );
            let g_name = format!("blk.{il}.ffn_gate.weight");
            let u_name = format!("blk.{il}.ffn_up.weight");
            let (mm_ffn_gate, mm_ffn_up) = match (sc_dft.tensor(&g_name), sc_dft.tensor(&u_name)) {
                (Some(eg), Some(eu))
                    if cfg!(target_os = "macos")
                        && eg.canonical == eu.canonical
                        && eu.codes_off == eg.codes_off + eg.codes_len
                        && eu.params_off == eg.params_off + eg.params_len =>
                {
                    let raw = sc_dft.raw_bytes();
                    let cb = upload_sidecar_stream(
                        gpu,
                        sc_dft,
                        eg.codes_off,
                        &raw[eg.codes_off as usize..(eu.codes_off + eu.codes_len) as usize],
                    )?;
                    keep.push(cb);
                    let fci = keep.len() - 1;
                    let pb = if eg.params_len + eu.params_len > 0 {
                        upload_sidecar_stream(
                            gpu,
                            sc_dft,
                            eg.params_off,
                            &raw[eg.params_off as usize..(eu.params_off + eu.params_len) as usize],
                        )?
                    } else {
                        gpu.alloc(4)?
                    };
                    keep.push(pb);
                    let fpi = keep.len() - 1;
                    let fused = make_pipes(&mut pipes, &keep, fci, fpi, gfmt, grows + urows, gk, &keep[i_x_f16], &keep[i_gate], true, false)?;
                    let empty = MmPipes { p64: 0, p16: 0, p8: 0, bm_16: 32, bm_8: 32, rows: 0, k: uk };
                    (fused, empty)
                }
                _ => (
                    make_pipes(&mut pipes, &keep, gc, gp, gfmt, grows, gk, &keep[i_x_f16], &keep[i_gate], true, false)?,
                    make_pipes(&mut pipes, &keep, uc, up, ufmt, urows, uk, &keep[i_x_f16], &keep[i_up], true, false)?,
                ),
            };
            let p_swiglu = push_pipe(
                &mut pipes,
                Elem::new(gpu, &keep[i_gate], &keep[i_up], &keep[i_dummy], &keep[i_dummy], &keep[i_mid16])?.pipe,
            );
            let mm_ffn_down = make_pipes(&mut pipes, &keep, dc, dp, dfmt, drows, dk, &keep[i_mid16], &keep[i_y], true, false)?;

            let swa_ctx = if cfg.is_swa.get(il).copied().unwrap_or(false) {
                cfg.n_swa as u32
            } else {
                0
            };

            layers.push(DfLayer {
                i_kv_k,
                i_kv_v,
                mm_k_inj,
                mm_v_inj,
                p_k_inj_prep,
                p_attn_norm,
                mm_q,
                mm_k,
                mm_v,
                p_q_prep,
                p_k_prep,
                p_attend,
                mm_out,
                p_ffn_norm,
                mm_ffn_gate,
                mm_ffn_up,
                p_swiglu,
                mm_ffn_down,
                swa_ctx,
            });
        }

        // 3. Final RMSNorm + lossless Draft LM Head (default 32,768-row BPE/ASCII+512-dynamic-overlay shortlist; `LUNATIC_DFLASH_VOCAB=0` uses full 248K)
        let onw = upload_f32(&mut keep, gpu, &dequant_1d(g_dft, "output_norm.weight")?)?;
        let p_out_norm = push_pipe(
            &mut pipes,
            Elem::new_ext(gpu, &keep[i_h], &keep[i_dummy], &keep[onw], &keep[i_dummy], &keep[i_x_f16], &keep[i_y], &keep[i_dummy])?.pipe,
        );

        let lm = dec.and_then(|d| d.matvecs.iter().enumerate()
            .find(|(_, m)| m.name == "output.weight" || m.name == "token_embd.weight"));
        let lm_meta_idx = lm.map_or(0, |(i, _)| i);
        let lm_name = lm.map_or_else(|| if sc_tgt.tensor("output.weight").is_some() {
            "output.weight"
        } else { "token_embd.weight" }, |(_, m)| m.name.as_str());
        let lm_t = g_tgt
            .tensors
            .iter()
            .find(|t| t.name == lm_name)
            .context("target GGUF missing LM head tensor")?;
        let lm_fmt = mm_fmt(Canonical::from_ggml(lm_t.ty.unwrap()).unwrap())?;
        let lm_k = lm_t.dims[0] as u32;
        let full_vocab = lm_t.dims[1] as usize;

        let default_shortlist = if cfg!(target_os = "macos")
            && gpu.device_local_heap_bytes() >= (48u64 << 30)
        {
            0usize
        } else {
            57_344usize
        };
        let req_shortlist: usize = std::env::var("LUNATIC_DFLASH_VOCAB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_shortlist);
        let lm_ent = sc_tgt.tensor(lm_name);
        ensure!(full_vocab == vocab && lm_k as usize == e, "DFlash target output shape mismatch");
        let can_shortlist = req_shortlist >= 4096
            && req_shortlist.saturating_add(1024) < full_vocab
            && lm_ent.map_or(false, |ent| {
                let cr = ent.codes_len / ent.rows;
                let pr = ent.params_len / ent.rows;
                (cr & 3) == 0 && (pr & 3) == 0
            });

        let bm_16 = if cfg!(target_os = "macos") { 32 } else { 64 };
        let bm_8 = if cfg!(target_os = "macos") && !gpu.has_nax() { 32 } else { 64 };
        let lm_out_mode = u32::from(cfg!(target_os = "macos"));

        let (draft_vocab, lm_p16, lm_p8, shortlist) = if can_shortlist {
            let ent = lm_ent.unwrap();
            let short_cap = (req_shortlist & !63usize).min(full_vocab);
            let dyn_cap = if dec.is_some() { 512usize.min(short_cap / 8) } else { 0 };
            let static_len = short_cap - dyn_cap;
            let codes_row = (ent.codes_len / ent.rows) as usize;
            let params_row = (ent.params_len / ent.rows) as usize;
            let src_codes = sc_tgt.codes(ent);
            let src_params = sc_tgt.params(ent);

            let mut t2d = vec![u32::MAX; full_vocab];
            let mut d2t = Vec::with_capacity(short_cap);
            let push_tok = |tid: usize, d2t: &mut Vec<u32>, t2d: &mut [u32], cap: usize| {
                if tid < full_vocab && t2d[tid] == u32::MAX && d2t.len() < cap {
                    t2d[tid] = d2t.len() as u32;
                    d2t.push(tid as u32);
                }
            };

            // (a) Special / control tokens at the tail of vocab (`<|endoftext|>`, `<|im_end|>`, `<think>`, `</think>`, etc.)
            for tid in full_vocab.saturating_sub(512)..full_vocab {
                push_tok(tid, &mut d2t, &mut t2d, static_len);
            }
            // (b) Lowest-rank 8,192 BPE tokens (raw bytes + highest-frequency universal merges)
            for tid in 0..8192.min(full_vocab) {
                push_tok(tid, &mut d2t, &mut t2d, static_len);
            }
            // (c) All LaTeX / code / markdown operator tokens (`\`, `^`, `_`, `**`, `##`, ```) across full vocab (~3.5K tokens total!),
            //     followed by all ASCII + GPT-2 whitespace + math/typography UTF-8 in true BPE frequency rank order!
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
                            || u == 0x00D7 || u == 0x00F7 || u == 0x00B1 || u == 0x00B2 || u == 0x00B3
                    })
                };
                for (tid, s) in tok_strs.iter().enumerate() {
                    if d2t.len() >= static_len {
                        break;
                    }
                    if is_ascii_or_math(s) && (s.contains('\\') || s.contains('^') || s.contains("__") || s.contains("**") || s.contains("```")) {
                        push_tok(tid, &mut d2t, &mut t2d, static_len);
                    }
                }
                for (tid, s) in tok_strs.iter().enumerate() {
                    if d2t.len() >= static_len {
                        break;
                    }
                    if is_ascii_or_math(s) {
                        push_tok(tid, &mut d2t, &mut t2d, static_len);
                    }
                }
            }
            // Fill any remaining static + initial dynamic ring slots by BPE merge rank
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

            let i_codes = alloc_bytes(&mut keep, gpu, short_codes.len() as u64)?;
            gpu.write_buf(&keep[i_codes], &short_codes)?;
            let i_params = alloc_bytes(&mut keep, gpu, short_params.len() as u64)?;
            if params_row > 0 {
                gpu.write_buf(&keep[i_params], &short_params)?;
            }

            let p16 = push_pipe(
                &mut pipes,
                pipe_q4_mm_acc(
                    gpu,
                    lm_fmt,
                    true,
                    lm_out_mode,
                    bm_16,
                    16,
                    false,
                    &keep[i_codes],
                    &keep[i_params],
                    &keep[i_x_f16],
                    &keep[i_logits],
                    &keep[i_tab],
                    &keep[i_dummy],
                )?,
            );
            let p8 = if cfg!(target_os = "macos") {
                push_pipe(
                    &mut pipes,
                    pipe_q4_mm_acc(
                        gpu,
                        lm_fmt,
                        true,
                        lm_out_mode,
                        bm_8,
                        8,
                        false,
                        &keep[i_codes],
                        &keep[i_params],
                        &keep[i_x_f16],
                        &keep[i_logits],
                        &keep[i_tab],
                        &keep[i_dummy],
                    )?,
                )
            } else {
                p16
            };
            (
                short_cap as u32,
                p16,
                p8,
                Some(ShortlistLm {
                    lm_meta_idx,
                    i_codes,
                    i_params,
                    codes_row: codes_row as u64,
                    params_row: params_row as u64,
                    static_len,
                    dyn_cap,
                    dyn_cursor: 0,
                    d2t,
                    t2d,
                }),
            )
        } else if let Some((_, lm_meta)) = lm {
            let p16 = push_pipe(
                &mut pipes,
                pipe_q4_mm_acc(
                    gpu,
                    lm_fmt,
                    true,
                    lm_out_mode,
                    bm_16,
                    16,
                    false,
                    &lm_meta.keep[0],
                    &lm_meta.keep[1],
                    &keep[i_x_f16],
                    &keep[i_logits],
                    &lm_meta.keep[2],
                    &keep[i_dummy],
                )?,
            );
            let p8 = if cfg!(target_os = "macos") {
                push_pipe(
                    &mut pipes,
                    pipe_q4_mm_acc(
                        gpu,
                        lm_fmt,
                        true,
                        lm_out_mode,
                        bm_8,
                        8,
                        false,
                        &lm_meta.keep[0],
                        &lm_meta.keep[1],
                        &keep[i_x_f16],
                        &keep[i_logits],
                        &lm_meta.keep[2],
                        &keep[i_dummy],
                    )?,
                )
            } else {
                p16
            };
            (full_vocab as u32, p16, p8, None)
        } else {
            let ent = lm_ent.context("missing target LM head sidecar tensor")?;
            let cb = upload_sidecar_stream(gpu, sc_tgt, ent.codes_off, sc_tgt.codes(ent))?;
            keep.push(cb);
            let ci = keep.len() - 1;
            let pb = if ent.params_len > 0 {
                upload_sidecar_stream(gpu, sc_tgt, ent.params_off, sc_tgt.params(ent))?
            } else {
                gpu.alloc(4)?
            };
            keep.push(pb);
            let pi = keep.len() - 1;
            let p16 = push_pipe(
                &mut pipes,
                pipe_q4_mm_acc(
                    gpu,
                    lm_fmt,
                    true,
                    lm_out_mode,
                    bm_16,
                    16,
                    false,
                    &keep[ci],
                    &keep[pi],
                    &keep[i_x_f16],
                    &keep[i_logits],
                    &keep[i_tab],
                    &keep[i_dummy],
                )?,
            );
            let p8 = if cfg!(target_os = "macos") {
                push_pipe(
                    &mut pipes,
                    pipe_q4_mm_acc(
                        gpu,
                        lm_fmt,
                        true,
                        lm_out_mode,
                        bm_8,
                        8,
                        false,
                        &keep[ci],
                        &keep[pi],
                        &keep[i_x_f16],
                        &keep[i_logits],
                        &keep[i_tab],
                        &keep[i_dummy],
                    )?,
                )
            } else {
                p16
            };
            (full_vocab as u32, p16, p8, None)
        };
        let mm_lm = MmPipes {
            p64: lm_p16,
            p16: lm_p16,
            p8: lm_p8,
            bm_16,
            bm_8,
            rows: draft_vocab,
            k: lm_k,
        };

        let p_am1 = push_pipe(
            &mut pipes,
            Elem::new(gpu, &keep[i_logits], &keep[i_am_vals], &keep[i_dummy], &keep[i_dummy], &keep[i_am_idxs])?.pipe,
        );
        let p_am2 = push_pipe(
            &mut pipes,
            Elem::new(gpu, &keep[i_am_vals], &keep[i_am_idxs], &keep[i_dummy], &keep[i_dummy], &keep[i_draft_out])?.pipe,
        );

        let p_weaver = if !cfg!(target_os = "macos") && matches!(std::env::var("LUNATIC_WEAVER").as_deref(), Ok("1" | "parallel")) {
            Some(push_pipe(&mut pipes, Elem::new(gpu, &keep[i_logits], &keep[i_dummy],
                &keep[i_dummy], &keep[i_dummy], &keep[i_draft_out])?.pipe))
        } else { None };
        Ok(Self {
            cfg,
            max_inject: inj_cap,
            draft_vocab,
            pipes,
            keep,
            mm_fc,
            p_enc_norm,
            layers,
            p_out_norm,
            mm_lm,
            p_am1,
            p_am2,
            p_weaver,
            i_h,
            i_draft_out,
            mask_embd,
            shortlist,
        })
    }

    fn map_tok(&self, raw_id: u32) -> u32 {
        if let Some(sl) = &self.shortlist {
            sl.d2t.get(raw_id as usize).copied().unwrap_or(0)
        } else {
            raw_id
        }
    }

    /// Queue zero-host-copy GPU-to-GPU shortlist insertions for any prompt/bonus tokens not yet in `shortlist`!
    /// Returns `(codes_src_idx, slot, tok_id)` pairs so `append_shortlist_copies` can emit `PfCmd::Copy` without borrowing `&mut self`.
    pub fn stage_shortlist_tokens(&mut self, tokens: &[u32]) -> Vec<(usize, u32)> {
        let mut staged = Vec::new();
        let Some(sl) = &mut self.shortlist else {
            return staged;
        };
        if sl.dyn_cap == 0 {
            return staged;
        }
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
                staged.push((slot, tok));
            }
        }
        staged
    }

    pub fn append_shortlist_copies<'a>(
        &'a self,
        dec: &'a GpuDecode,
        staged: &[(usize, u32)],
        out_cmds: &mut Vec<PfCmd<'a>>,
    ) {
        let Some(sl) = &self.shortlist else {
            return;
        };
        let lm_meta = &dec.matvecs[sl.lm_meta_idx];
        for &(slot, tok) in staged {
            let s_off = (tok as u64) * sl.codes_row;
            let d_off = (slot as u64) * sl.codes_row;
            out_cmds.push(PfCmd::Copy(&lm_meta.keep[0], s_off, &self.keep[sl.i_codes], d_off, sl.codes_row));
            if sl.params_row > 0 {
                let sp = (tok as u64) * sl.params_row;
                let dp = (slot as u64) * sl.params_row;
                out_cmds.push(PfCmd::Copy(&lm_meta.keep[1], sp, &self.keep[sl.i_params], dp, sl.params_row));
            }
        }
    }

    pub fn prepare_draft_input(&self, gpu: &Gpu, g_tgt: &Gguf, anchor_tok: u32, block_len: usize) -> Result<()> {
        let e = self.cfg.n_embd;
        let anchor_emb = dequant_tok_embd(g_tgt, anchor_tok, e)?;
        let mut h_host = Vec::with_capacity(block_len * e);
        h_host.extend_from_slice(&anchor_emb);
        for _ in 1..block_len {
            h_host.extend_from_slice(&self.mask_embd);
        }
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&h_host))
    }

    pub fn append_inject<'a>(
        &'a self,
        pushes: &mut Vec<Vec<u8>>,
        out_cmds: &mut Vec<PfCmd<'a>>,
        pos0: u32,
        n_tok: usize,
        bar_before_fc: bool,
    ) -> Result<()> {
        ensure!(n_tok >= 1 && n_tok <= self.max_inject, "DFlashGpu::inject n_tok={n_tok} out of 1..={}", self.max_inject);
        let nt = n_tok as u32;
        let e = self.cfg.n_embd as u32;
        let hd = self.cfg.head_dim as u32;
        let nkv = self.cfg.n_head_kv as u32;
        let rd = self.cfg.rope_dim as u32;
        let eps = self.cfg.rms_eps;
        let rbase = self.cfg.rope_base;

        let pick_mm = |m: &MmPipes| -> (usize, u32, u32) {
            if n_tok <= 8 {
                (m.p8, m.rows.div_ceil(m.bm_8), 1)
            } else if n_tok <= 16 {
                (m.p16, m.rows.div_ceil(m.bm_16), 1)
            } else {
                (m.p64, m.rows.div_ceil(64), nt.div_ceil(64))
            }
        };
        let mut add = |pi: usize, p: Vec<u8>, gx: u32, gy: u32, bar: bool| {
            let idx = pushes.len();
            pushes.push(p);
            out_cmds.push(PfCmd::Dispatch(&self.pipes[pi], idx, gx, gy, bar));
        };

        let (fc_pi, fc_gx, fc_gy) = pick_mm(&self.mm_fc);
        let pc_fc = PcQ4Mm { m: self.mm_fc.rows, n: nt, k: self.mm_fc.k, split_k: 1, hc: 0 };
        add(fc_pi, bytemuck::bytes_of(&pc_fc).to_vec(), fc_gx, fc_gy, bar_before_fc);
        add(self.p_enc_norm, elem_push(elementwise::PF_RMS_NORM_F16, e, eps, 0.0, 0, 0, 0), nt, 1, true);

        for l in &self.layers {
            let (kpi, kgx, kgy) = pick_mm(&l.mm_k_inj);
            let (vpi, vgx, vgy) = pick_mm(&l.mm_v_inj);
            let pc_k = PcQ4Mm { m: l.mm_k_inj.rows, n: nt, k: l.mm_k_inj.k, split_k: 1, hc: 0 };
            let pc_v = PcQ4Mm { m: l.mm_v_inj.rows, n: nt, k: l.mm_v_inj.k, split_k: 1, hc: 0 };
            add(kpi, bytemuck::bytes_of(&pc_k).to_vec(), kgx, kgy, true);
            add(vpi, bytemuck::bytes_of(&pc_v).to_vec(), vgx, vgy, false);
            add(
                l.p_k_inj_prep,
                elem_push(elementwise::PF_ATTN_PREP_KV, hd, eps, rbase, nkv, rd, pos0 | 0x8000_0000),
                nt * nkv,
                1,
                true,
            );
        }
        Ok(())
    }

    pub fn append_draft<'a>(
        &'a self,
        pushes: &mut Vec<Vec<u8>>,
        out_cmds: &mut Vec<PfCmd<'a>>,
        pos0: u32,
        block_len: usize,
        bar_first: bool,
    ) -> Result<()> {
        ensure!(block_len >= 2 && block_len <= self.cfg.block_size.max(16), "invalid block_len={block_len}");
        let e = self.cfg.n_embd;
        let ffn = self.cfg.n_ff as u32;
        let nh = self.cfg.n_head as u32;
        let nkv = self.cfg.n_head_kv as u32;
        let hd = self.cfg.head_dim as u32;
        let rd = self.cfg.rope_dim as u32;
        let eps = self.cfg.rms_eps;
        let rbase = self.cfg.rope_base;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let nt = block_len as u32;
        let use_p8 = block_len <= 8;

        let mut add = |pi: usize, p: Vec<u8>, gx: u32, gy: u32, bar: bool| {
            let idx = pushes.len();
            pushes.push(p);
            out_cmds.push(PfCmd::Dispatch(&self.pipes[pi], idx, gx, gy, bar));
        };
        let add_mm = |add: &mut dyn FnMut(usize, Vec<u8>, u32, u32, bool), m: &MmPipes, bar: bool| {
            let (pi, bm) = if use_p8 { (m.p8, m.bm_8) } else { (m.p16, m.bm_16) };
            let pc = PcQ4Mm { m: m.rows, n: nt, k: m.k, split_k: 1, hc: 0 };
            add(pi, bytemuck::bytes_of(&pc).to_vec(), m.rows.div_ceil(bm), 1, bar);
        };

        for (li, l) in self.layers.iter().enumerate() {
            let fuse_prev = u32::from(li > 0);
            let bar0 = if li == 0 { bar_first } else { true };
            add(l.p_attn_norm, elem_push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, fuse_prev, 1, 0), nt, 1, bar0);
            add_mm(&mut add, &l.mm_q, true);
            add_mm(&mut add, &l.mm_k, false);
            add_mm(&mut add, &l.mm_v, false);
            add(l.p_q_prep, elem_push(elementwise::PF_ATTN_PREP_KV, hd, eps, rbase, nh, rd, pos0 | 0x4000_0000), nt * nh, 1, true);
            add(l.p_k_prep, elem_push(elementwise::PF_ATTN_PREP_KV, hd, eps, rbase, nkv, rd, pos0 | 0x8000_0000), nt * nkv, 1, false);

            let ap = AttnPush {
                op: 4,
                pos: pos0,
                ctx: l.swa_ctx,
                n_heads: nh,
                n_kv: nkv,
                hd,
                scale,
                meta: nt,
            };
            add(l.p_attend, bytemuck::bytes_of(&ap).to_vec(), nt * nh, 1, true);
            add_mm(&mut add, &l.mm_out, true);

            add(l.p_ffn_norm, elem_push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), nt, 1, true);
            add_mm(&mut add, &l.mm_ffn_gate, true);
            let swiglu_a1 = if l.mm_ffn_up.rows > 0 {
                add_mm(&mut add, &l.mm_ffn_up, false);
                0
            } else {
                ffn
            };
            add(l.p_swiglu, elem_push(elementwise::PF_SWIGLU_F16, nt * ffn, 0.0, 0.0, 1, swiglu_a1, 0), (nt * ffn).div_ceil(256), 1, true);
            add_mm(&mut add, &l.mm_ffn_down, true);
        }

        add(self.p_out_norm, elem_push(elementwise::PF_RMS_NORM_F16, e as u32, eps, 0.0, 1, 1, 0), nt, 1, true);
        add_mm(&mut add, &self.mm_lm, true);
        let lm_f16 = u32::from(cfg!(target_os = "macos"));
        add(self.p_am1, elem_push(elementwise::PF_BATCH_ARGMAX, self.draft_vocab, 0.0, 0.0, 0, lm_f16, nt), nt * 32, 1, true);
        add(self.p_am2, elem_push(elementwise::PF_BATCH_ARGMAX, self.draft_vocab, 0.0, 0.0, 1, 0, nt), nt, 1, true);
        if let Some(pi) = self.p_weaver {
            add(pi, elem_push(elementwise::PF_BATCH_ARGMAX, self.draft_vocab, 0.0, 0.0, 2, 0, nt), nt, 1, true);
        }
        Ok(())
    }

    pub fn read_draft_out(&self, gpu: &Gpu, block_len: usize) -> Result<DraftBlockOut> {
        let mut raw = vec![0u32; block_len * 4];
        // The greedy-only shader leaves probability and runner-up rows unwritten.
        let rows = if cfg!(target_os = "macos") || self.p_weaver.is_some() { 4 } else { 1 };
        gpu.read_buf(&self.keep[self.i_draft_out], bytemuck::cast_slice_mut(&mut raw[..rows * block_len]))?;
        let top1 = raw[1..block_len].iter().map(|&id| self.map_tok(id)).collect();
        let p1 = raw[block_len + 1..block_len * 2].iter().map(|&u| f32::from_bits(u)).collect();
        let top2 = raw[block_len * 2 + 1..block_len * 3].iter().map(|&id| self.map_tok(id)).collect();
        let p2 = raw[block_len * 3 + 1..block_len * 4].iter().map(|&u| f32::from_bits(u)).collect();
        Ok(DraftBlockOut { top1, p1, top2, p2 })
    }

    /// Project `n_tok` (`1..=max_inject`) concatenated target hidden-state taps from `taps_f16[0..n_tok]`
    /// through `fc -> enc.output_norm` and inject `K_ctx`/`V_ctx` into all 6 draft KV caches at `pos0..pos0+n_tok`.
    pub fn inject(&self, gpu: &Gpu, pos0: u32, n_tok: usize) -> Result<f64> {
        let mut pushes = Vec::with_capacity(24);
        let mut pcmds = Vec::with_capacity(24);
        self.append_inject(&mut pushes, &mut pcmds, pos0, n_tok, false)?;
        let items: Vec<Item> = pcmds
            .iter()
            .map(|c| match *c {
                PfCmd::Copy(src, so, dst, doff, len) => Item::Copy(src, so, dst, doff, len),
                PfCmd::Dispatch(pipe, pi, gx, gy, bar) => Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar),
            })
            .collect();
        gpu.run_items(&items, 1)
    }

    /// Propose `block_len - 1` (`1..=15`) draft tokens (Metal also returns probabilities and top2)
    /// in parallel in a single 6-layer block-diffusion forward pass!
    pub fn draft_block(
        &self,
        _dec: &GpuDecode,
        gpu: &Gpu,
        g_tgt: &Gguf,
        anchor_tok: u32,
        pos0: u32,
        block_len: usize,
    ) -> Result<(DraftBlockOut, f64)> {
        self.propose(gpu, g_tgt, anchor_tok, pos0, block_len, 0)
    }

    pub(crate) fn propose(&self, gpu: &Gpu, g_tgt: &Gguf, anchor_tok: u32, pos0: u32, block_len: usize, inject: usize) -> Result<(DraftBlockOut, f64)> {
        self.prepare_draft_input(gpu, g_tgt, anchor_tok, block_len)?;
        let mut pushes = Vec::with_capacity(96);
        let mut pcmds = Vec::with_capacity(96);
        // Reuse the preceding verifier's accepted taps in the same submission
        // as the next proposal. Never inject a rejected row.
        if inject != 0 {
            self.append_inject(&mut pushes, &mut pcmds, pos0 - inject as u32, inject, false)?;
        }
        self.append_draft(&mut pushes, &mut pcmds, pos0, block_len, inject != 0)?;
        let items: Vec<Item> = pcmds
            .iter()
            .map(|c| match *c {
                PfCmd::Copy(src, so, dst, doff, len) => Item::Copy(src, so, dst, doff, len),
                PfCmd::Dispatch(pipe, pi, gx, gy, bar) => Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar),
            })
            .collect();
        let secs = gpu.run_items(&items, 1)?;
        Ok((self.read_draft_out(gpu, block_len)?, secs))
    }

    /// Borrow DFlash's 6-layer `(kv_k, kv_v)` GPU buffers for zero-host-copy `Item::Copy` history banks.
    pub fn kv_bufs(&self) -> Vec<(&Buf, &Buf)> {
        self.layers
            .iter()
            .map(|l| (&self.keep[l.i_kv_k], &self.keep[l.i_kv_v]))
            .collect()
    }

    pub fn kv_row_bytes(&self) -> usize {
        self.cfg.n_head_kv * self.cfg.head_dim * 2
    }

    /// Snapshot the first `pos` tokens of DFlash's 6-layer FP16 KV cache for lossless multi-turn prefix caching.
    pub fn snapshot_kv(&self, gpu: &Gpu, pos: usize) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let row_bytes = self.cfg.n_head_kv * self.cfg.head_dim * 2;
        let mut out = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let cap_rows = self.keep[l.i_kv_k].size as usize / row_bytes.max(1);
            let n_bytes = pos.min(cap_rows) * row_bytes;
            let mut kb = vec![0u8; n_bytes];
            let mut vb = vec![0u8; n_bytes];
            if n_bytes > 0 {
                gpu.read_buf(&self.keep[l.i_kv_k], &mut kb)?;
                gpu.read_buf(&self.keep[l.i_kv_v], &mut vb)?;
            }
            out.push((kb, vb));
        }
        Ok(out)
    }

    /// Restore DFlash's 6-layer FP16 KV cache from a saved prefix checkpoint.
    pub fn restore_kv(&self, gpu: &Gpu, rows: &[(Vec<u8>, Vec<u8>)]) -> Result<()> {
        for (l, (kb, vb)) in self.layers.iter().zip(rows) {
            if !kb.is_empty() {
                gpu.write_buf(&self.keep[l.i_kv_k], kb)?;
                gpu.write_buf(&self.keep[l.i_kv_v], vb)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_elem_push_matches_pipeline_push_block_size() {
        let p = elem_push(elementwise::PF_RMS_NORM_F16, 2048, 1e-6, 0.0, 0, 1, 0);
        if cfg!(target_os = "macos") {
            assert_eq!(p.len(), std::mem::size_of::<elementwise::Push>());
        } else {
            assert_eq!(p.len(), std::mem::size_of::<AttnPush>());
            assert_eq!(&p[28..32], &0u32.to_ne_bytes());
        }
    }
}
