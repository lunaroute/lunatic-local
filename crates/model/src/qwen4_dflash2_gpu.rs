//! Native Metal 4 / Vulkan `DFlash 2` Block-8 Speculative Drafter for Qwen 4 (`qwen4exp`).
//!
//! Supports `unsloth/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-*.gguf` (`general.architecture = "dflash"`
//! with `selector_hidden.weight` / `selector_predecessor.weight` / `selector_successor.weight`):
//! - 5 causal GQA-8 sliding-window (`SWA-2048`) layers with 2-tap grouped dynamic causal convolutions
//! - Taps target `attn_hc` mixed hidden states at `dflash.target_layers` (`[20, 24, 28, 32, 36]`)
//! - Lossless `49,152`-row `lm_head` shortlist (`45,056` static BPE/LaTeX/code prior + `4,096` dynamic UMA ring)
//! - Single pre-recorded Metal 4 `RecordedCmd` for `propose_block8` + low-rank bilinear Markov path walk
//!   (`0 MB` GPU wired codebook overhead; `< 15 us` CPU NEON decode of only the `1 + 16` candidate rows/step).

use crate::qwen4_spec::{DraftPolicy, LookupAcceptance, LookupAgreement, LookupOutcome};
use crate::sample::{draw_from_probs, NodeProposal, Rng, SampleCfg};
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

#[cfg(target_os = "macos")]
pub(crate) mod df2_nax {
    use anyhow::{ensure, Result};
    use kernels::qwen4::canonical_moe_fmt;
    use quant::Canonical;
    use std::sync::OnceLock;
    use vk::{Buf, Gpu, Item, Pipe};

    const SRC: &str = include_str!("../../vk/metal_shaders/qwen4_df2_nax.metal");

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub(crate) struct PcDf2Nax {
        pub m: u32,
        pub n: u32,
        pub k: u32,
        pub a3: u32,
        pub a4: u32,
        pub f0: f32,
        pub f1: f32,
    }

    impl PcDf2Nax {
        pub(crate) fn new(m: u32, n: u32, k: u32, a3: u32, a4: u32) -> Self {
            Self { m, n, k, a3, a4, f0: 0.0, f1: 0.0 }
        }
    }

    fn blob() -> &'static [u8] {
        static BLOB: OnceLock<Vec<u8>> = OnceLock::new();
        BLOB.get_or_init(|| {
            let mut hdr = vec![0u8; 38];
            hdr[0..4].copy_from_slice(b"LMTL");
            hdr[4] = 8; // slots 0..7
            hdr[5] = 30; // push buffer(30)
            hdr[6] = 1; // native metal flags
            for i in 0..8 {
                hdr[8 + i] = i as u8;
            }
            hdr.extend_from_slice(SRC.as_bytes());
            hdr
        })
    }

    fn probe_height(gpu: &Gpu, height: u32) -> Result<bool> {
        let a_vals: Vec<u16> = (0..height as usize * 16)
            .map(|idx| {
                let r = idx / 16;
                let k = idx % 16;
                half::f16::from_f32(1.0 + (r as f32) * 0.5 + (k as f32) * 0.0625).to_bits()
            })
            .collect();
        let a_buf = gpu.alloc((a_vals.len() * 2) as u64)?;
        gpu.write_buf(&a_buf, bytemuck::cast_slice(&a_vals))?;
        let out_buf = gpu.alloc_readback((height as usize * 32 * 4) as u64)?;
        let dummy = gpu.alloc(16)?;
        let pipe = gpu.new_pipe_sg(
            blob(),
            &[&dummy, &dummy, &a_buf, &out_buf, &dummy, &dummy, &dummy, &dummy],
            28,
            32,
            &[(0, 3), (1, 1), (2, height), (3, 4), (4, 0)],
            32,
        )?;
        let pc = PcDf2Nax::new(32, height, 16, 0, 0);
        gpu.run_items(&[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), 1, 1, 1, false)], 1)?;
        let mut got = vec![0.0f32; height as usize * 32];
        gpu.read_buf(&out_buf, bytemuck::cast_slice_mut(&mut got))?;
        let mut max_err = 0.0f32;
        for r in 0..height as usize {
            for c in 0..32usize {
                let mut ref_v = 0.0f32;
                for k in 0..16usize {
                    let av = half::f16::from_bits(a_vals[r * 16 + k]).to_f32();
                    let bv = half::f16::from_f32(1.0 + (c as f32) * 0.25 + (k as f32) * 0.125).to_f32();
                    ref_v += av * bv;
                }
                max_err = max_err.max((got[r * 32 + c] - ref_v).abs());
            }
        }
        Ok(max_err < 1e-2)
    }

    pub(crate) fn ok(gpu: &Gpu) -> bool {
        if matches!(std::env::var("LUNATIC_DF2_KSPLIT").ok().as_deref(), Some("0" | "false" | "off")) {
            return false;
        }
        static OK: OnceLock<bool> = OnceLock::new();
        gpu.has_nax()
            && *OK.get_or_init(|| {
                [8u32, 16, 32]
                    .into_iter()
                    .all(|h| probe_height(gpu, h).unwrap_or(false))
            })
    }

    pub(crate) fn has_h24(gpu: &Gpu) -> bool {
        static H24: OnceLock<bool> = OnceLock::new();
        ok(gpu) && *H24.get_or_init(|| probe_height(gpu, 24).unwrap_or(false))
    }

    pub(crate) fn supported(gpu: &Gpu, canon: Canonical, rows: u32, k: u32) -> bool {
        ok(gpu)
            && matches!(
                canon,
                Canonical::Iq4Xs
                    | Canonical::Q4K
                    | Canonical::Q5K
                    | Canonical::Q6K
                    | Canonical::Q8
                    | Canonical::Bf16
                    | Canonical::F16
                    | Canonical::F32
            )
            && rows >= 32
            && k % 256 == 0
    }

    #[inline]
    pub(crate) fn height_for(gpu: &Gpu, n: u32) -> u32 {
        if n <= 8 {
            8
        } else if n <= 16 {
            16
        } else if n <= 24 && has_h24(gpu) {
            24
        } else {
            32
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pipe_mm(
        gpu: &Gpu,
        canon: Canonical,
        height: u32,
        splits: u32,
        out_f16: bool,
        codes: &Buf,
        params: &Buf,
        x: &Buf,
        out: &Buf,
        dummy: &Buf,
    ) -> Result<Pipe> {
        ensure!(matches!(height, 8 | 16 | 24 | 32) && matches!(splits, 4 | 8));
        gpu.new_pipe_sg(
            blob(),
            &[codes, params, x, out, dummy, dummy, dummy, dummy],
            28,
            splits * 32,
            &[
                (0, 0),
                (1, canonical_moe_fmt(canon)),
                (2, height),
                (3, splits),
                (4, u32::from(out_f16)),
            ],
            32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pipe_gate_up_swiglu(
        gpu: &Gpu,
        canon: Canonical,
        height: u32,
        gate_codes: &Buf,
        gate_params: &Buf,
        up_codes: &Buf,
        up_params: &Buf,
        x: &Buf,
        out_f16: &Buf,
        dummy: &Buf,
    ) -> Result<Pipe> {
        ensure!(matches!(height, 8 | 16 | 24 | 32));
        gpu.new_pipe_sg(
            blob(),
            &[gate_codes, gate_params, up_codes, up_params, x, out_f16, dummy, dummy],
            28,
            8 * 32,
            &[(0, 1), (1, canonical_moe_fmt(canon)), (2, height), (3, 8), (4, 1)],
            32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pipe_lm_topk(
        gpu: &Gpu,
        canon: Canonical,
        height: u32,
        splits: u32,
        codes: &Buf,
        params: &Buf,
        x_prop: &Buf,
        part_vals: &Buf,
        part_ids: &Buf,
        dummy: &Buf,
    ) -> Result<Pipe> {
        ensure!(matches!(height, 8 | 16 | 24 | 32) && matches!(splits, 4 | 8));
        gpu.new_pipe_sg(
            blob(),
            &[codes, params, x_prop, part_vals, part_ids, dummy, dummy, dummy],
            28,
            splits * 32,
            &[(0, 2), (1, canonical_moe_fmt(canon)), (2, height), (3, splits), (4, 0)],
            32,
        )
    }

    pub(crate) fn pipe_pack_prop(gpu: &Gpu, src: &Buf, dst: &Buf, dummy: &Buf) -> Result<Pipe> {
        gpu.new_pipe_sg(
            blob(),
            &[src, dst, dummy, dummy, dummy, dummy, dummy, dummy],
            28,
            256,
            &[(0, 4), (1, 1), (2, 8), (3, 4), (4, 0)],
            32,
        )
    }

    pub(crate) fn ring_split_supported(gpu: &Gpu, nh: usize, nkv: usize, hd: usize, bs: usize, win: usize) -> bool {
        ok(gpu)
            && nkv > 0
            && nh % nkv == 0
            && (nh / nkv) % 4 == 0
            && hd == 128
            && bs == 8
            && win % 64 == 0
    }

    pub(crate) fn ring_partial_floats(nh: usize, nkv: usize, splits: u32) -> usize {
        let total_groups = nkv * ((nh / nkv) / 4);
        total_groups * splits as usize * 32 * (128 + 2)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pipe_ring_split(
        gpu: &Gpu,
        q_in: &Buf,
        k_ring: &Buf,
        v_ring: &Buf,
        noise: &Buf,
        partials: &Buf,
        frame: &Buf,
        dummy: &Buf,
    ) -> Result<Pipe> {
        gpu.new_pipe_sg(
            blob(),
            &[q_in, k_ring, v_ring, noise, partials, frame, dummy, dummy],
            28,
            256,
            &[(0, 6), (1, 1), (2, 8), (3, 8), (4, 0)],
            32,
        )
    }

    pub(crate) fn pipe_ring_reduce(
        gpu: &Gpu,
        partials: &Buf,
        out_f16: &Buf,
        dummy: &Buf,
    ) -> Result<Pipe> {
        gpu.new_pipe_sg(
            blob(),
            &[partials, out_f16, dummy, dummy, dummy, dummy, dummy, dummy],
            28,
            256,
            &[(0, 7), (1, 1), (2, 8), (3, 8), (4, 0)],
            32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pipe_conv(
        gpu: &Gpu,
        side: u32,
        x: &Buf,
        conv_base: &Buf,
        dyn_k: &Buf,
        res: &Buf,
        norm_w: &Buf,
        out_f16: &Buf,
        dummy: &Buf,
    ) -> Result<Pipe> {
        gpu.new_pipe_sg(
            blob(),
            &[x, conv_base, dyn_k, res, norm_w, out_f16, dummy, dummy],
            28,
            256,
            &[(0, 8), (1, 1), (2, 8), (3, 4), (4, side)],
            32,
        )
    }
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
pub(crate) struct Df2W {
    pub(crate) ci: usize,
    pub(crate) pi: usize,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) canon: Canonical,
    fmt: u32,
    pub(crate) k: u32,
    pub(crate) rows: u32,
}

impl Df2W {
    fn upload(gpu: &Gpu, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str, glimmer: bool) -> Result<Self> {
        let e = sc.tensor(name).with_context(|| format!("DFlash2 sidecar missing {name}"))?;
        let cb = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
        keep.push(cb);
        let ci = keep.len() - 1;
        // AMD RDNA 3/3.5 (`coop_mat_i8_rdna3`) and Intel Xe2/Xe3 (`coop_mat_i8_xmx`) keep canonical
        // Q4_K so `propose` runs the batched dp4a `gemm_kq` kernels (~90 GB/s at M = 16 tokens vs
        // ~38 GB/s for `qwen4_mm` Q4_K uniform); `Q4_MM_Q4K_UNIFORM` stays for the Metal engine.
        let xe_uniform_q4k = glimmer && !gpu.coop_mat_i8_rdna3 && !gpu.coop_mat_i8_xmx && e.canonical == Canonical::Q4K;
        let pi = if e.params_len > 0 {
            let pb = if xe_uniform_q4k {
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
            canon: e.canonical,
            fmt: if xe_uniform_q4k && keep[pi].size * 2 == e.params_len {
                Q4_MM_Q4K_UNIFORM
            } else { mm_fmt_df2(e.canonical)? },
            k: e.dims[0] as u32,
            rows: e.dims[1] as u32,
        })
    }
}

/// Weights of one drafter layer, by index into `Qwen4DFlash2Gpu::keep`.
pub(crate) struct Df2LayerW {
    pub(crate) i_attn_norm: usize,
    pub(crate) i_ffn_norm: usize,
    pub(crate) i_attn_conv_base: usize,
    pub(crate) w_attn_conv_proj: Df2W,
    pub(crate) w_q: Df2W,
    pub(crate) w_k: Df2W,
    pub(crate) w_v: Df2W,
    pub(crate) w_out: Df2W,
    pub(crate) i_qk_norms: usize,
    pub(crate) i_k_norm: usize,
    pub(crate) i_ffn_conv_base: usize,
    pub(crate) w_ffn_conv_proj: Df2W,
    pub(crate) w_gate: Df2W,
    pub(crate) w_up: Df2W,
    pub(crate) w_down: Df2W,
}

/// What the lanes (`qwen4_dflash2_lanes`) read besides the layers and the config, by index into `Qwen4DFlash2Gpu::keep`.
#[cfg(target_os = "macos")]
pub(crate) struct Df2LaneInputs {
    pub(crate) dummy: usize,
    pub(crate) fc: Df2W,
    pub(crate) enc_norm: usize,
    pub(crate) out_norm: usize,
    pub(crate) sel_h: Df2W,
    /// The shortlist's rows of the target's LM head, or all of them.
    pub(crate) lm: Df2W,
    /// Their token ids, or `None` when the head has all rows.
    pub(crate) sl_ids: Option<usize>,
    pub(crate) mask_emb: usize,
    pub(crate) layers: Vec<Df2LayerW>,
    /// Partitions of the top-k search, 0 for a search in one stage.
    pub(crate) topk_parts: u32,
    pub(crate) noncausal: bool,
}

/// What a draft pass leaves for the CPU: the top candidates of each proposal step and the selector's hidden rows.
#[derive(Clone, Copy)]
pub(crate) struct Proposals<'a> {
    pub(crate) top_vals: &'a [f32],
    pub(crate) top_ids: &'a [u32],
    pub(crate) sel_h: &'a [f32],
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

/// Quantize a single `Q8_0` or `Q6_K` canonical sidecar row into canonical `Q4_K`
/// (`128 B/256` codes, `16 B/256` params) for fast draft-only LM head evaluation.
fn quantize_sidecar_row_to_q4k(
    canon: Canonical,
    src_c: &[u8],
    src_p: &[u8],
    k: usize,
    out_c: &mut [u8],
    out_p: &mut [u8],
    fbuf: &mut [f32],
) {
    match canon {
        Canonical::Q8 => {
            let nb32 = k / 32;
            for b in 0..nb32 {
                let d = half::f16::from_le_bytes([src_p[2 * b], src_p[2 * b + 1]]).to_f32();
                let c = &src_c[b * 32..(b + 1) * 32];
                let dst = &mut fbuf[b * 32..(b + 1) * 32];
                for l in 0..32 {
                    dst[l] = (c[l] as i8) as f32 * d;
                }
            }
        }
        Canonical::Q6K => {
            let n_blk = k / 256;
            for blk in 0..n_blk {
                let cb = &src_c[blk * 192..(blk + 1) * 192];
                let pb = &src_p[blk * 18..(blk + 1) * 18];
                let d = half::f16::from_le_bytes([pb[16], pb[17]]).to_f32();
                let dst = &mut fbuf[blk * 256..(blk + 1) * 256];
                for part in 0..2 {
                    let ql = &cb[part * 64..(part + 1) * 64];
                    let qh = &cb[128 + part * 32..128 + (part + 1) * 32];
                    let sc = &pb[part * 8..(part + 1) * 8];
                    for r in 0..4 {
                        let sh_l = (r >> 1) * 4;
                        let sh_h = r * 2;
                        let ql_r = &ql[(r & 1) * 32..((r & 1) + 1) * 32];
                        let s0 = d * (sc[2 * r] as i8) as f32;
                        let s1 = d * (sc[2 * r + 1] as i8) as f32;
                        let base = part * 128 + r * 32;
                        for l in 0..32 {
                            let q = ((ql_r[l] >> sh_l) & 0x0F) | (((qh[l] >> sh_h) & 0x03) << 4);
                            let s = if l < 16 { s0 } else { s1 };
                            dst[base + l] = (q as i32 - 32) as f32 * s;
                        }
                    }
                }
            }
        }
        _ => unreachable!("quantize_sidecar_row_to_q4k called with unsupported {canon:?}"),
    }

    let n_blk = k / 256;
    let mut sc_f = [0.0f32; 8];
    let mut mn_f = [0.0f32; 8];
    let mut sc_u = [0u8; 8];
    let mut mn_u = [0u8; 8];
    let mut qbuf = [0u8; 256];
    for b in 0..n_blk {
        let xb = &fbuf[b * 256..(b + 1) * 256];
        let mut max_sc = 0.0f32;
        let mut max_mn = 0.0f32;
        for j in 0..8 {
            let mut lo = 0.0f32;
            let mut hi = 0.0f32;
            for &v in &xb[j * 32..(j + 1) * 32] {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let mn = -lo;
            let sc = (hi - lo) * (1.0 / 15.0);
            sc_f[j] = sc;
            mn_f[j] = mn;
            max_sc = max_sc.max(sc);
            max_mn = max_mn.max(mn);
        }
        let d_h = half::f16::from_f32(max_sc * (1.0 / 63.0));
        let dm_h = half::f16::from_f32(max_mn * (1.0 / 63.0));
        let d_eff = d_h.to_f32();
        let dm_eff = dm_h.to_f32();
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_dm = if dm_eff > 0.0 { 1.0 / dm_eff } else { 0.0 };
        for j in 0..8 {
            sc_u[j] = (sc_f[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            mn_u[j] = (mn_f[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
            let ds = d_eff * sc_u[j] as f32;
            let dm = dm_eff * mn_u[j] as f32;
            let inv_ds = if ds > 0.0 { 1.0 / ds } else { 0.0 };
            for l in 0..32 {
                qbuf[j * 32 + l] = ((xb[j * 32 + l] + dm) * inv_ds).round().clamp(0.0, 15.0) as u8;
            }
        }
        let pr = &mut out_p[b * 16..(b + 1) * 16];
        pr[0..2].copy_from_slice(&d_h.to_le_bytes());
        pr[2..4].copy_from_slice(&dm_h.to_le_bytes());
        for j in 0..4 {
            pr[4 + j] = sc_u[j] | ((sc_u[j + 4] >> 4) << 6);
            pr[8 + j] = mn_u[j] | ((mn_u[j + 4] >> 4) << 6);
            pr[12 + j] = (sc_u[j + 4] & 0x0F) | ((mn_u[j + 4] & 0x0F) << 4);
        }
        let cd = &mut out_c[b * 128..(b + 1) * 128];
        for pair in 0..4 {
            let lo_b = (2 * pair) * 32;
            let hi_b = (2 * pair + 1) * 32;
            for l in 0..32 {
                cd[pair * 32 + l] = qbuf[lo_b + l] | (qbuf[hi_b + l] << 4);
            }
        }
    }
}

struct Df2Shortlist {
    i_codes: usize,
    i_params: usize,
    i_sl_ids: usize,
    codes_row: usize,
    params_row: usize,
    /// When `Some((src_canon, src_codes_row, src_params_row, k))`, dynamic insertions quantize on the fly to Q4_K.
    q4k_from: Option<(Canonical, usize, usize, usize)>,
    static_len: usize,
    dyn_cap: usize,
    dyn_cursor: usize,
    d2t: Vec<u32>,
    t2d: Vec<u32>,
    /// The tokens the dynamic slots (`static_len..`) held after loading.
    initial_dyn: Vec<u32>,
}

impl Df2Shortlist {
    /// Replace the token in `slot` with `tok`, on the host and in the GPU's LM-head rows.
    fn put(&mut self, gpu: &Gpu, keep: &[Buf], sc_tgt: &Sidecar, slot: usize, tok: u32) -> Result<()> {
        let Some(lm) = sc_tgt.tensor("output.weight").or_else(|| sc_tgt.tensor("token_embd.weight")) else {
            return Ok(());
        };
        let (codes, params, t) = (sc_tgt.codes(lm), sc_tgt.params(lm), tok as usize);
        // A restart may already have moved `old` to its own slot again.
        let old = self.d2t[slot] as usize;
        if self.t2d.get(old) == Some(&(slot as u32)) {
            self.t2d[old] = u32::MAX;
        }
        self.d2t[slot] = tok;
        self.t2d[t] = slot as u32;
        let (cr, pr) = (self.codes_row, self.params_row);
        if let Some((src_canon, scr, spr, k)) = self.q4k_from {
            let mut qc = vec![0u8; cr];
            let mut qp = vec![0u8; pr];
            let mut fbuf = vec![0.0f32; k];
            quantize_sidecar_row_to_q4k(
                src_canon,
                &codes[t * scr..(t + 1) * scr],
                &params[t * spr..(t + 1) * spr],
                k,
                &mut qc,
                &mut qp,
                &mut fbuf,
            );
            gpu.write_buf_at(&keep[self.i_codes], (slot * cr) as u64, &qc)?;
            gpu.write_buf_at(&keep[self.i_params], (slot * pr) as u64, &qp)?;
        } else {
            gpu.write_buf_at(&keep[self.i_codes], (slot * cr) as u64, &codes[t * cr..(t + 1) * cr])?;
            if pr > 0 {
                gpu.write_buf_at(&keep[self.i_params], (slot * pr) as u64, &params[t * pr..(t + 1) * pr])?;
            }
        }
        gpu.write_buf_at(&keep[self.i_sl_ids], (slot * 4) as u64, &tok.to_le_bytes())
    }
}

struct CommitLayerPipes {
    p_k_sm: usize,
    p_k_lg: usize,
    p_v_sm: usize,
    p_v_lg: usize,
    p_kv_commit: usize,
    k_rows: u32,
    k_k: u32,
    k_nax_lg: bool,
    v_nax_lg: bool,
}

/// Best-first rooted verification tree (`1..=16` nodes in topological order `parents[m] < m`,
/// combining `DFlash-2` bilinear Markov branches with optional `ShadowBurstDrafter` Prompt-Lookup branches).
#[derive(Debug, Clone, Default)]
pub struct Df2DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<u8>,
    pub depths: Vec<u8>,
    pub anc_masks: Vec<u16>,
    pub cum_probs: Vec<f32>,
    /// `cum_probs` without the policy's correction for this text.
    pub raw_probs: Vec<f32>,
    pub is_linear: bool,
    pub raw_pred_acc: f32,
    /// Per-node raw conditional draft probability `q in [0, 1]` (or `NaN` for root / lookup nodes),
    /// aligned with `tokens`, for [`crate::qwen4_spec::VerifyBudget::tree_labels`].
    pub node_raw_probs: Vec<f32>,
    /// Per-node acceptance cap `<= 1.0` (remaining probability mass under parent), aligned with `tokens`.
    pub node_caps: Vec<f32>,
    /// Per-node prompt-lookup drafter agreement (`Some(agree)` along the lookup chain, `None` otherwise),
    /// aligned with `tokens`, for [`LookupAcceptance::tree_outcome`].
    pub node_lookup_agree: Vec<Option<LookupAgreement>>,
    /// Per-node normalized proposal distribution `q(· | node)` for exact multi-child tree rejection sampling.
    /// Empty when built deterministically (`T == 0` or `spec_reject == false`).
    pub proposals: Vec<NodeProposal>,
    /// Per-node flag indicating a deterministic candidate (e.g. `ShadowBurst` lookup branch, `q = delta_{tok}`),
    /// aligned with `tokens`. Only populated when `proposals` is non-empty.
    pub is_deterministic: Vec<bool>,
}

impl Df2DraftTree {
    pub fn clear_with_root(&mut self, root_tok: u32) {
        self.tokens.clear();
        self.parents.clear();
        self.depths.clear();
        self.anc_masks.clear();
        self.cum_probs.clear();
        self.raw_probs.clear();
        self.node_raw_probs.clear();
        self.node_caps.clear();
        self.node_lookup_agree.clear();
        self.proposals.clear();
        self.is_deterministic.clear();
        self.tokens.push(root_tok);
        self.parents.push(0);
        self.depths.push(0);
        self.anc_masks.push(1);
        self.cum_probs.push(1.0);
        self.raw_probs.push(1.0);
        self.node_raw_probs.push(f32::NAN);
        self.node_caps.push(1.0);
        self.node_lookup_agree.push(None);
        self.is_linear = true;
        self.raw_pred_acc = 0.0;
    }

    /// Append a node below node `parent` (marks raw draft probability as `NaN` so non-draft lookup rows
    /// are excluded from [`crate::qwen4_spec::VerifyBudget`] calibration).
    pub fn push(&mut self, tok: u32, parent: u8, prob: f32, raw_prob: f32) {
        self.push_with_meta(tok, parent, prob, raw_prob, f32::NAN, 1.0);
    }

    /// Append a pure lookup-chain node below `parent` with its drafter agreement class.
    pub fn push_lookup(&mut self, tok: u32, parent: u8, prob: f32, raw_prob: f32, agree: LookupAgreement) {
        self.push_with_meta_lookup(tok, parent, prob, raw_prob, f32::NAN, 1.0, Some(agree));
    }

    /// Append a node below node `parent` with explicit raw draft probability `node_raw_q` and `node_cap`
    /// for online [`crate::qwen4_spec::VerifyBudget`] calibration.
    pub fn push_with_meta(&mut self, tok: u32, parent: u8, prob: f32, raw_prob: f32, node_raw_q: f32, node_cap: f32) {
        self.push_with_meta_lookup(tok, parent, prob, raw_prob, node_raw_q, node_cap, None);
    }

    /// Append a node below `parent` with explicit [`crate::qwen4_spec::VerifyBudget`] metadata and optional
    /// [`LookupAgreement`] if the node lies on the prompt-lookup chain.
    #[allow(clippy::too_many_arguments)]
    pub fn push_with_meta_lookup(
        &mut self,
        tok: u32,
        parent: u8,
        prob: f32,
        raw_prob: f32,
        node_raw_q: f32,
        node_cap: f32,
        lookup_agree: Option<LookupAgreement>,
    ) {
        let node = self.tokens.len();
        debug_assert!(node < 16, "Df2DraftTree supports at most 16 nodes");
        self.is_linear &= usize::from(parent) + 1 == node;
        self.raw_pred_acc += raw_prob;
        self.tokens.push(tok);
        self.parents.push(parent);
        self.depths.push(self.depths[usize::from(parent)] + 1);
        self.anc_masks.push(self.anc_masks[usize::from(parent)] | (1u16 << node));
        self.cum_probs.push(prob);
        self.raw_probs.push(raw_prob);
        self.node_raw_probs.push(node_raw_q);
        self.node_caps.push(node_cap);
        self.node_lookup_agree.push(lookup_agree);
    }

    /// Extract [`crate::qwen4_spec::BudgetLabel`] observations from this verified tree given the accepted
    /// node indices `accepted_path` (`> 0`) and `bonus_tok` returned by `verify_draft_tree`.
    pub fn budget_labels(&self, accepted_path: &[usize], bonus_tok: u32) -> Vec<crate::qwen4_spec::BudgetLabel> {
        crate::qwen4_spec::VerifyBudget::tree_labels(
            &self.tokens,
            &self.parents,
            &self.node_raw_probs,
            &self.node_caps,
            accepted_path,
            bonus_tok,
        )
    }

    /// Extract [`LookupOutcome`] by walking `chain` inside this verified tree.
    pub fn lookup_outcome(&self, chain: &[u32], accepted_path: &[usize], bonus_tok: u32) -> LookupOutcome {
        LookupAcceptance::tree_outcome(
            chain,
            &self.tokens,
            &self.parents,
            &self.node_lookup_agree,
            accepted_path,
            bonus_tok,
        )
    }

    /// Keep the root and the first nodes, `len` in all. Every node comes after its parent, so this is a tree too.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.tokens.truncate(len);
        self.parents.truncate(len);
        self.depths.truncate(len);
        self.anc_masks.truncate(len);
        self.cum_probs.truncate(len);
        self.raw_probs.truncate(len);
        self.node_raw_probs.truncate(len);
        self.node_caps.truncate(len);
        self.node_lookup_agree.truncate(len);
        if !self.proposals.is_empty() {
            self.proposals.truncate(len);
        }
        if !self.is_deterministic.is_empty() {
            self.is_deterministic.truncate(len);
        }
        self.raw_pred_acc = self.raw_probs[1..].iter().sum();
        self.is_linear = (1..self.parents.len()).all(|m| usize::from(self.parents[m]) == m - 1);
    }

    /// Pack `(tree_parents, tree_depths, tree_masks_lo, tree_masks_hi)` for `frame[8..12]` (`b_m <= 8`),
    /// padding unused slots `len..b_m` as isolated depth-1 children of root `0`.
    pub fn pack_frame_words(&self, b_m: usize) -> (u32, u32, u32, u32) {
        let mut frame = [0u32; 24];
        self.write_frame_tree(b_m.min(8), &mut frame);
        (frame[8], frame[9], frame[10], frame[11])
    }

    /// Populate tree topology words in a 24-word `frame` (`frame[8..12]`, `frame[13..15]`, `frame[16..24]`),
    /// padding unused slots `len..b_m` as isolated depth-1 children of root `0`.
    /// Covers both `b_m <= 8` (8-bit masks in `frame[10..12]`) and `b_m <= 16` (extended parents/depths in
    /// `frame[13..15]` and 16-bit ancestor masks in `frame[16..24]`).
    pub fn write_frame_tree(&self, b_m: usize, frame: &mut [u32; 24]) {
        let n = self.tokens.len().min(16);
        let cap = b_m.clamp(n, 16);
        let mut p_lo = 0u32;
        let mut d_lo = 0u32;
        let mut p_hi = 0u32;
        let mut d_hi = 0u32;
        let mut m8_lo = 0u32;
        let mut m8_hi = 0u32;
        let mut m16 = [0u32; 8];
        for m in 0..cap {
            let (par, dep, msk) = if m < n {
                (self.parents[m] as u32 & 15, self.depths[m] as u32 & 15, self.anc_masks[m] as u32)
            } else {
                (0u32, 1u32, 1u32 | (1u32 << m))
            };
            if m < 8 {
                p_lo |= par << (m * 4);
                d_lo |= dep << (m * 4);
                if m < 4 {
                    m8_lo |= (msk & 0xFF) << (m * 8);
                } else {
                    m8_hi |= (msk & 0xFF) << ((m - 4) * 8);
                }
            } else {
                p_hi |= par << ((m - 8) * 4);
                d_hi |= dep << ((m - 8) * 4);
            }
            m16[m >> 1] |= (msk & 0xFFFF) << ((m & 1) * 16);
        }
        frame[8] = p_lo;
        frame[9] = d_lo;
        frame[10] = m8_lo;
        frame[11] = m8_hi;
        frame[13] = p_hi;
        frame[14] = d_hi;
        frame[16..24].copy_from_slice(&m16);
    }
}

/// In-flight asynchronous single-lane `commit + propose` GPU submission.
///
/// Must be consumed by [`Qwen4DFlash2Gpu::finish_propose_tree`] (or drained via
/// [`Qwen4DFlash2Gpu::drain_pending_draft`]) before any subsequent DFlash-2 GPU submission or shortlist mutation.
#[derive(Debug)]
pub struct PendingDf2Draft {
    ticket: vk::GpuCmdTicket,
    sync_secs: f64,
    anchor_tok: u32,
}

pub struct Qwen4DFlash2Gpu {
    pub cfg: Qwen4DFlash2Config,
    pub max_commit: usize,
    pub sl_len: usize,
    pub normal_rope: bool,
    single_nax: bool,
    _sc: Sidecar,
    pipes: Vec<Pipe>,
    pub(crate) keep: Vec<Buf>,
    #[cfg(target_os = "macos")]
    pub(crate) lane_inputs: Df2LaneInputs,
    #[cfg(target_os = "macos")]
    pub(crate) lanes: Option<crate::qwen4_dflash2_lanes::Lanes>,
    // Context commit pipes (`taps_f16 [N, n_taps*H]` -> `k_rings`, `v_rings`)
    p_fc_sm: usize,
    p_fc_lg: usize,
    fc_nax_lg: bool,
    fc_rows: u32,
    fc_k: u32,
    p_enc_norm: usize,
    commit_layers: Vec<CommitLayerPipes>,
    // Pre-recorded single-submit `propose_block8` command buffer!
    pub(crate) cmd_propose: RecordedCmd,
    #[cfg(target_os = "macos")]
    pub(crate) propose_head_start: u32,
    #[cfg(target_os = "macos")]
    pub(crate) propose_labels: Vec<&'static str>,
    // Pre-recorded small-N (`1..=8`) verify tap-commit command buffers!
    cmd_commit_small: Vec<Option<RecordedCmd>>,
    // Pre-recorded dynamic-count (`Q4_OP_DF2_KV_COMMIT` flag bit 2) DecodeAhead tap-commit commands (`<=8`, `<=16`).
    #[cfg(target_os = "macos")]
    cmd_da_commit_8: Option<RecordedCmd>,
    #[cfg(target_os = "macos")]
    cmd_da_commit_16: Option<RecordedCmd>,
    // Pre-recorded interleaved commit+propose command buffers (`1..=bs`) on M5+ Metal.
    pub(crate) cmd_propose_commit: Vec<Option<RecordedCmd>>,
    #[cfg(target_os = "macos")]
    cmd_da_commit_propose_8: Option<(RecordedCmd, u32)>,
    #[cfg(target_os = "macos")]
    pub(crate) propose_commit_labels: Vec<Vec<&'static str>>,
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
        let align = if cfg!(target_os = "macos") { 16384 } else { 4096 };
        let dsc = crate::weight_image::open(&dg, gpu, align, sc_tgt.working_set())?;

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
        }
        if let Some(bs_ov) = std::env::var("LUNATIC_DFLASH2_BS").ok().and_then(|s| s.parse::<usize>().ok()) {
            if bs_ov >= 2 && bs_ov <= cfg.block_size {
                cfg.block_size = bs_ov;
            }
        } else if xe_glimmer && gpu.coop_mat_i8_rdna3 && cfg.block_size > 8 {
            // On AMD RDNA 3/3.5 UMA, block_size=8 matches Meta's native-int4 `dflash_n_draft=7`
            // (cuts propose latency AND raises acceptance by avoiding noisy tail positions).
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
            lws.push(Df2LayerW {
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
        // Shortlist rows are copies of the target LM-head rows: 98,304 raises draft acceptance
        // (Arc B390, 5-prompt A-B-A-B: 73 → 69 rounds, 4.53 → 4.80 tokens/round, +4–5 % decode at
        // ~+1 ms propose) for ~0.14 GiB more when the device-local heap has >= 2 GiB of spare room
        // beyond the extra rows; otherwise keep 65,536.
        let sl_row_bytes = ((lm_ent.codes_len + lm_ent.params_len) / lm_ent.rows.max(1)) as u64;
        let sl_extra = 98_304u64.saturating_sub(65_536) * sl_row_bytes;
        let headroom = gpu.device_local_heap_bytes().saturating_sub(gpu.allocated.load(std::sync::atomic::Ordering::Relaxed));
        let default_sl = if headroom > sl_extra + (2u64 << 30) { 98_304usize } else { 65_536usize };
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
        let mut lm_canon = lm_ent.canonical;
        let mut lm_fmt = mm_fmt_df2(lm_canon)?;
        // NVFP4 uses the auxiliary binding for the target's global scale, not the IQ lookup table.
        let lm_aux = if flint && lm_ent.canonical == Canonical::Nvfp4 {
            let scale = crate::flint::read_weight_scale_scalar(g_tgt, "output.weight")?;
            upload_f32(&mut keep, gpu, &[scale])?
        } else { i_tab };
        let can_sl = req_sl >= 4096 && req_sl + 1024 < full_vocab && (codes_row & 3) == 0 && (params_row & 3) == 0;
        let quantize_sl_q4k = can_sl
            && cfg!(target_os = "macos")
            && !flint
            && h % 256 == 0
            && matches!(lm_ent.canonical, Canonical::Q8 | Canonical::Q6K)
            && mm_prefill_nax_supported(gpu, Canonical::Q4K, 0, (req_sl & !63usize).min(full_vocab) as u32, h as u32, 1)
            && !matches!(std::env::var("LUNATIC_DFLASH2_LM_Q4K").ok().as_deref(), Some("0" | "false" | "off"));
        if quantize_sl_q4k {
            lm_canon = Canonical::Q4K;
            lm_fmt = Q4_MM_Q4K;
        }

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

            let (sl_codes_row, sl_params_row, q4k_from, short_codes, short_params) = if quantize_sl_q4k {
                let n_blk = h / 256;
                let cr = n_blk * 128;
                let pr = n_blk * 16;
                let mut sc_buf = vec![0u8; short_cap * cr];
                let mut sp_buf = vec![0u8; (short_cap * pr).max(4)];
                let src_canon = lm_ent.canonical;
                let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 12);
                let chunk = short_cap.div_ceil(n_thr).max(1);
                std::thread::scope(|scope| {
                    let mut c_rest = sc_buf.as_mut_slice();
                    let mut p_rest = sp_buf.as_mut_slice();
                    let mut s0 = 0usize;
                    while s0 < short_cap {
                        let cnt = chunk.min(short_cap - s0);
                        let (cc, ct) = c_rest.split_at_mut(cnt * cr);
                        let (pc, pt) = p_rest.split_at_mut(cnt * pr);
                        c_rest = ct;
                        p_rest = pt;
                        let ids = &d2t[s0..s0 + cnt];
                        s0 += cnt;
                        scope.spawn(move || {
                            let mut fbuf = vec![0.0f32; h];
                            for (i, &tid) in ids.iter().enumerate() {
                                let t = tid as usize;
                                quantize_sidecar_row_to_q4k(
                                    src_canon,
                                    &src_codes[t * codes_row..(t + 1) * codes_row],
                                    &src_params[t * params_row..(t + 1) * params_row],
                                    h,
                                    &mut cc[i * cr..(i + 1) * cr],
                                    &mut pc[i * pr..(i + 1) * pr],
                                    &mut fbuf,
                                );
                            }
                        });
                    }
                });
                (cr, pr, Some((src_canon, codes_row, params_row, h)), sc_buf, sp_buf)
            } else {
                let mut sc_buf = vec![0u8; short_cap * codes_row];
                let mut sp_buf = vec![0u8; (short_cap * params_row).max(4)];
                for (slot, &tid) in d2t.iter().enumerate() {
                    let t = tid as usize;
                    sc_buf[slot * codes_row..(slot + 1) * codes_row]
                        .copy_from_slice(&src_codes[t * codes_row..(t + 1) * codes_row]);
                    if params_row > 0 {
                        sp_buf[slot * params_row..(slot + 1) * params_row]
                            .copy_from_slice(&src_params[t * params_row..(t + 1) * params_row]);
                    }
                }
                (codes_row, params_row, None, sc_buf, sp_buf)
            };
            let i_c = alloc_bytes(&mut keep, gpu, short_codes.len() as u64)?;
            gpu.write_buf(&keep[i_c], &short_codes)?;
            let i_p = alloc_bytes(&mut keep, gpu, short_params.len() as u64)?;
            if sl_params_row > 0 {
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
                    codes_row: sl_codes_row,
                    params_row: sl_params_row,
                    q4k_from,
                    static_len,
                    dyn_cap,
                    dyn_cursor: 0,
                    initial_dyn: d2t[static_len..].to_vec(),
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
        let i_blk_norm_f16 = alloc_bytes(&mut keep, gpu, ((bs + 1) * h * 2) as u64)?;
        let i_blk_norm_prop = {
            let sub = gpu.subview(&keep[i_blk_norm_f16], (h * 2) as u64, (bs * h * 2) as u64)?;
            keep.push(sub);
            keep.len() - 1
        };
        let i_blk_conv_f16 = alloc_bytes(&mut keep, gpu, (bs * h * 2) as u64)?;
        let i_blk_dyn = alloc_f32(&mut keep, gpu, bs * dyn_dim)?;
        let i_blk_q = alloc_f32(&mut keep, gpu, bs * q_dim)?;
        let i_blk_k = alloc_f32(&mut keep, gpu, bs * kv_dim)?;
        let i_blk_v = alloc_f32(&mut keep, gpu, bs * kv_dim)?;
        let i_blk_kv_noise = alloc_bytes(&mut keep, gpu, (2 * bs * kv_dim * 2) as u64)?;
        let i_blk_attn_f16 = alloc_bytes(&mut keep, gpu, (bs * q_dim * 2) as u64)?;
        #[cfg(target_os = "macos")]
        let ring_split_1l: u32 = if df2_nax::ring_split_supported(gpu, nh, nkv, hd, bs, win) && !flint && !xe_glimmer {
            8
        } else {
            0
        };
        #[cfg(not(target_os = "macos"))]
        let ring_split_1l: u32 = 0;
        let i_ring_partials = if ring_split_1l > 0 {
            #[cfg(target_os = "macos")]
            {
                alloc_f32(&mut keep, gpu, df2_nax::ring_partial_floats(nh, nkv, ring_split_1l))?
            }
            #[cfg(not(target_os = "macos"))]
            i_dummy
        } else {
            i_dummy
        };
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
            #[cfg(target_os = "macos")]
            let use_df2_nax = df2_nax::ok(gpu) && !flint && !xe_glimmer;
            #[cfg(not(target_os = "macos"))]
            let use_df2_nax = false;
            if use_df2_nax {
                ((sl_len.div_ceil(512)) as u32).clamp(16, 128)
            } else {
                ((sl_len.div_ceil(2048)) as u32).clamp(16, 128)
            }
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

        let nax_canon = |fmt: u32| -> Option<Canonical> {
            match fmt {
                Q4_MM_Q8 => Some(Canonical::Q8),
                Q4_MM_Q4K => Some(Canonical::Q4K),
                Q4_MM_Q5K => Some(Canonical::Q5K),
                Q4_MM_Q6K => Some(Canonical::Q6K),
                Q4_MM_IQ4XS => Some(Canonical::Iq4Xs),
                Q4_MM_BF16 => Some(Canonical::Bf16),
                Q4_MM_F16 => Some(Canonical::F16),
                Q4_MM_F32 => Some(Canonical::F32),
                _ => None,
            }
        };

        // ---- 1. Context Commit Pipelines (`BN=8` Metal / `BN=16` Vulkan for verify `1..=8`, `BN=64` or NAX for prefill chunks) ----
        let d = &keep[i_dummy];
        let tab_b = &keep[i_tab];
        let bn_commit_sm: u32 = if cfg!(target_os = "macos") { 8 } else { 16 };
        let p_fc_sm = push_pipe(
            &mut pipes,
            pipe_q4_mm(gpu, w_fc.fmt, true, 0, 64, bn_commit_sm, &keep[w_fc.ci], &keep[w_fc.pi], &keep[i_taps_f16], &keep[i_ctx_f32], tab_b, d)?,
        );
        let fc_nax_lg = nax_canon(w_fc.fmt).is_some_and(|c| mm_prefill_nax_supported(gpu, c, 0, w_fc.rows, w_fc.k, 1));
        let p_fc_lg = push_pipe(
            &mut pipes,
            if fc_nax_lg {
                pipe_q4_mm_prefill_nax(gpu, nax_canon(w_fc.fmt).unwrap(), 0, &keep[w_fc.ci], &keep[w_fc.pi], &keep[i_taps_f16], &keep[i_ctx_f32], tab_b, d)?
            } else {
                pipe_q4_mm(gpu, w_fc.fmt, true, 0, 64, 64, &keep[w_fc.ci], &keep[w_fc.pi], &keep[i_taps_f16], &keep[i_ctx_f32], tab_b, d)?
            },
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
            let k_nax_lg = nax_canon(lw.w_k.fmt).is_some_and(|c| mm_prefill_nax_supported(gpu, c, 0, lw.w_k.rows, lw.w_k.k, 1));
            let p_k_lg = push_pipe(
                &mut pipes,
                if k_nax_lg {
                    pipe_q4_mm_prefill_nax(gpu, nax_canon(lw.w_k.fmt).unwrap(), 0, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_ctx_f16], &keep[i_ctx_k], tab_b, d)?
                } else {
                    pipe_q4_mm(gpu, lw.w_k.fmt, true, 0, 64, 64, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_ctx_f16], &keep[i_ctx_k], tab_b, d)?
                },
            );
            let p_v_sm = push_pipe(
                &mut pipes,
                pipe_q4_mm(gpu, lw.w_v.fmt, true, 0, 64, bn_commit_sm, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_ctx_f16], &keep[i_ctx_v], tab_b, d)?,
            );
            let v_nax_lg = nax_canon(lw.w_v.fmt).is_some_and(|c| mm_prefill_nax_supported(gpu, c, 0, lw.w_v.rows, lw.w_v.k, 1));
            let p_v_lg = push_pipe(
                &mut pipes,
                if v_nax_lg {
                    pipe_q4_mm_prefill_nax(gpu, nax_canon(lw.w_v.fmt).unwrap(), 0, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_ctx_f16], &keep[i_ctx_v], tab_b, d)?
                } else {
                    pipe_q4_mm(gpu, lw.w_v.fmt, true, 0, 64, 64, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_ctx_f16], &keep[i_ctx_v], tab_b, d)?
                },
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
                k_nax_lg,
                v_nax_lg,
            });
        }

        // Pre-record `cmd_commit_small` for `n = 1..=bs` (reads `start_pos` from `i_commit_frame[0]`)!
        // When `max_commit >= n_layer * bs`, slice `i_ctx_k`/`i_ctx_v` into non-overlapping per-layer views
        // so all layers' K/V projections run in Wave 0 and all `Q4_OP_DF2_KV_COMMIT`s run in Wave 1 (3 barriers total instead of 12)!
        let parallel_kv_commit = !lws.is_empty() && max_commit >= lws.len() * bs;
        let kv_view_bytes = (bs * kv_dim * 4) as u64;
        let mut ctx_k_views: Vec<Buf> = Vec::new();
        let mut ctx_v_views: Vec<Buf> = Vec::new();
        let mut p_kv_commit_par: Vec<usize> = Vec::new();
        if parallel_kv_commit {
            for (il, lw) in lws.iter().enumerate() {
                let off = il as u64 * kv_view_bytes;
                let vk = gpu.subview(&keep[i_ctx_k], off, kv_view_bytes)?;
                let vv = gpu.subview(&keep[i_ctx_v], off, kv_view_bytes)?;
                let p_c = push_pipe(
                    &mut pipes,
                    pipe_q4_op(
                        gpu,
                        Q4_OP_DF2_KV_COMMIT,
                        1,
                        &vk,
                        &vv,
                        &keep[lw.i_k_norm],
                        &keep[k_ring_idxs[il]],
                        &keep[v_ring_idxs[il]],
                        &keep[i_commit_frame],
                    )?,
                );
                ctx_k_views.push(vk);
                ctx_v_views.push(vv);
                p_kv_commit_par.push(p_c);
            }
        }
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
        // Save per-n KQ fc pipelines (`(p_f16_to_q8, p_fc_kq, nb, rows_per_wg)`) so M5+ interleaved
        // `cmd_propose_commit` can reuse them without duplicate pipeline compiles.
        let mut fc_kq_small: Vec<Option<(usize, usize, u32, u32)>> = vec![None; bs + 1];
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
                fc_kq_small[n] = Some((pq, p, nb, rows_per_wg));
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
                let (dst_k, dst_v) = if parallel_kv_commit {
                    (&ctx_k_views[il], &ctx_v_views[il])
                } else {
                    (&keep[i_ctx_k], &keep[i_ctx_v])
                };
                let kv_bar = !parallel_kv_commit || il == 0;
                if use_metal_kq_kv {
                    let lw = &lws[il];
                    let ck = kq_canon(lw.w_k.fmt).unwrap();
                    let cv = kq_canon(lw.w_v.fmt).unwrap();
                    let nb = lw.w_k.k / 256;
                    let pk = push_pipe(
                        &mut pipes,
                        pipe_kq_contig_m_spec_rows(gpu, ck, n32, nb, false, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_blk_q8], &keep[i_blk_sa], dst_k)?,
                    );
                    let pv = push_pipe(
                        &mut pipes,
                        pipe_kq_contig_m_spec_rows(gpu, cv, n32, nb, false, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_blk_q8], &keep[i_blk_sa], dst_v)?,
                    );
                    let pc_kv = bytemuck::bytes_of(&kernels::PcL4t { n_rows: cl.k_rows, n_blocks: nb }).to_vec();
                    pushes.push(pc_kv.clone());
                    meta.push((pk, cl.k_rows.div_ceil(8), 1, 1, kv_bar));
                    pushes.push(pc_kv);
                    meta.push((pv, cl.k_rows.div_ceil(8), 1, 1, false));
                } else if use_kq_kv {
                    let lw = &lws[il];
                    let (kq_fmt, cb, pb) = kq_layout_c(lw.w_k.fmt).unwrap();
                    let has_asum = u32::from(lw.w_k.fmt == Q4_MM_Q4K);
                    let nb = lw.w_k.k / 256;
                    let bufs_k = [
                        &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_blk_q8], &keep[i_blk_sa],
                        dst_k, dst_k, dst_k, dst_k, dst_k, dst_k, dst_k, dst_k,
                    ];
                    let pk = push_pipe(
                        &mut pipes,
                        gpu.new_pipe_sg(kernels::KQ_SPV, &bufs_k, 8, 256, &[(0, kq_fmt), (1, cb), (2, pb), (3, n32), (4, 1u32), (5, nb), (7, has_asum)], 32)?,
                    );
                    let bufs_v = [
                        &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_blk_q8], &keep[i_blk_sa],
                        dst_v, dst_v, dst_v, dst_v, dst_v, dst_v, dst_v, dst_v,
                    ];
                    let pv = push_pipe(
                        &mut pipes,
                        gpu.new_pipe_sg(kernels::KQ_SPV, &bufs_v, 8, 256, &[(0, kq_fmt), (1, cb), (2, pb), (3, n32), (4, 1u32), (5, nb), (7, has_asum)], 32)?,
                    );
                    let pc_kv = bytemuck::bytes_of(&kernels::PcL4t { n_rows: cl.k_rows, n_blocks: nb }).to_vec();
                    pushes.push(pc_kv.clone());
                    meta.push((pk, cl.k_rows.div_ceil(8), 1, 1, kv_bar));
                    pushes.push(pc_kv);
                    meta.push((pv, cl.k_rows.div_ceil(8), 1, 1, false));
                } else {
                    let pc_kv = PcQ4Mm { m: cl.k_rows, n: n32, k: cl.k_k, split_k: 1, hc: 1 };
                    let (pk, pv) = if parallel_kv_commit {
                        let lw = &lws[il];
                        (
                            push_pipe(&mut pipes, pipe_q4_mm(gpu, lw.w_k.fmt, true, 0, 64, bn_commit_sm, &keep[lw.w_k.ci], &keep[lw.w_k.pi], &keep[i_ctx_f16], dst_k, tab_b, d)?),
                            push_pipe(&mut pipes, pipe_q4_mm(gpu, lw.w_v.fmt, true, 0, 64, bn_commit_sm, &keep[lw.w_v.ci], &keep[lw.w_v.pi], &keep[i_ctx_f16], dst_v, tab_b, d)?),
                        )
                    } else {
                        (cl.p_k_sm, cl.p_v_sm)
                    };
                    pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
                    meta.push((pk, cl.k_rows.div_ceil(64), n32.div_ceil(bn_commit_sm), 1, kv_bar));
                    pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
                    meta.push((pv, cl.k_rows.div_ceil(64), n32.div_ceil(bn_commit_sm), 1, false));
                }
                if !parallel_kv_commit {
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
            }
            if parallel_kv_commit {
                for (il, &p_c) in p_kv_commit_par.iter().enumerate() {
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
                    meta.push((p_c, nkv as u32, n32, 1, il == 0));
                }
            }
            let items: Vec<Item> = meta
                .iter()
                .enumerate()
                .map(|(idx, &(pi, gx, gy, gz, bar))| Item::Dispatch3(&pipes[pi], &pushes[idx], gx, gy, gz, bar))
                .collect();
            cmd_commit_small.push(Some(gpu.record_items(&items)?));
        }
        #[cfg(target_os = "macos")]
        let (cmd_da_commit_8, cmd_da_commit_16) = {
            let build_da_commit = |n_rows: usize| -> Result<Option<RecordedCmd>> {
                if n_rows == 0 || n_rows > max_commit {
                    return Ok(None);
                }
                let n32 = n_rows as u32;
                let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(2 + 3 * lws.len());
                let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(2 + 3 * lws.len());
                let pc_fc = PcQ4Mm { m: w_fc.rows, n: n32, k: w_fc.k, split_k: 1, hc: 1 };
                pushes.push(bytemuck::bytes_of(&pc_fc).to_vec());
                meta.push((p_fc_sm, w_fc.rows.div_ceil(64), n32.div_ceil(bn_commit_sm), 1, false));
                pushes.push(q4_op_push(PF_OP_RMS_NORM_F16, h as u32, 0, 0, 0, 0, cfg.rms_eps, 0.0));
                meta.push((p_enc_norm, 1, n32, 1, true));
                let da_kvc_flags = kv_commit_flags | 4u32;
                for cl in &commit_layers {
                    let pc_kv = PcQ4Mm { m: cl.k_rows, n: n32, k: cl.k_k, split_k: 1, hc: 1 };
                    pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
                    meta.push((cl.p_k_sm, cl.k_rows.div_ceil(64), n32.div_ceil(bn_commit_sm), 1, true));
                    pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
                    meta.push((cl.p_v_sm, cl.k_rows.div_ceil(64), n32.div_ceil(bn_commit_sm), 1, false));
                    pushes.push(q4_op_push(
                        Q4_OP_DF2_KV_COMMIT,
                        da_kvc_flags,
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
                Ok(Some(gpu.record_items(&items)?))
            };
            (build_da_commit(8)?, build_da_commit(16)?)
        };
        let i_ctx_k_views_start = keep.len();
        keep.extend(ctx_k_views);
        let i_ctx_v_views_start = keep.len();
        keep.extend(ctx_v_views);

        // ---- 2. Single-Submit Pre-Recorded `propose_block8` Schedule (`BN=8` Metal, `BN=16` Vulkan CoopMat!) ----
        let enable_single_nax = cfg!(target_os = "macos")
            && !flint
            && !xe_glimmer
            && gpu.has_nax()
            && !matches!(std::env::var("LUNATIC_DFLASH2_SINGLE_NAX").ok().as_deref(), Some("0" | "false" | "off"));
        let mut used_single_nax = false;
        let mut used_fused_nax = false;
        let (cmd_propose, propose_head_start, cmd_propose_commit, cmd_da_commit_propose_8, propose_labels, propose_commit_labels) = {
            let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(96);
            let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(96);
            let mut labels: Vec<&'static str> = Vec::with_capacity(96);
            let bn = bs.next_power_of_two().max(if cfg!(target_os = "macos") { 8 } else { 16 }) as u32;
            // Apple7..9 (M1-M4): `32x8` (`BK=64`) hits the 4-WG/core software-pipelined register-prefetch kernel;
            // Apple10+  (M5+):   64 rows (`SUB_M=16`) unlock hardware NAX `matmul2d` on the LM head (`mm8_tile_rows`
            // picks the tile of the 8-token projections; large `rows >= 4096` projections use `pipe_q4_mm_prefill_nax_opt`).
            let bm_prop = if cfg!(target_os = "macos") && !gpu.has_nax() { 32u32 } else { 64u32 };
            let bs32 = bs as u32;

            let mut last_q8_src: Option<(usize, u32, u32)> = None;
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
                               labels: &mut Vec<&'static str>,
                               label: &'static str,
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
                // the `32x8` `simdgroup_matrix` tile runs directly on F16 inputs with zero `F16_TO_Q8`!
                if cfg!(target_os = "macos") && !gpu.has_nax() && bs32 <= 8 && w.rows <= 1024 && w.k % 256 == 0 {
                    if let Some(canon) = kq_canon(w.fmt) {
                        let need_q8 = bar || last_q8_src != Some((x_idx, w.k, 0));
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
                            labels.push("f16_to_q8");
                            last_q8_src = Some((x_idx, w.k, 0));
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
                        labels.push(label);
                        return Ok(());
                    }
                }
                // On AMD RDNA 3 / 3.5 and Intel Xe2/Xe3, coalesced dp4a `gemv_kq` (M=bs, CONTIG=1) is
                // 3-4x faster than FP16 `qwen4_mm` / `qwen4_mm_wmma` for K-quant (Q4_K etc.) weights!
                if gpu.coop_mat_i8_rdna3 || gpu.coop_mat_i8_xmx {
                    if let Some((kq_fmt, cb, pb)) = kq_layout(w.fmt) {
                        if w.k % 256 == 0 {
                            let has_asum = u32::from(w.fmt == Q4_MM_Q4K);
                            let need_q8 = bar || last_q8_src != Some((x_idx, w.k, has_asum));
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
                                labels.push("f16_to_q8");
                                last_q8_src = Some((x_idx, w.k, has_asum));
                                true
                            } else {
                                false
                            };
                            let nb = w.k / 256;
                            // `nr = 2` wins at the 16-token propose batch on both RDNA and Xe (Arc B390:
                            // propose 28 ms vs 35 ms at nr 1; the 8/16-token verify path in `glimmer_gpu.rs`
                            // defaults to nr 1 on Xe instead, 166 ms vs 188 ms).
                            let nr_max = if gpu.coop_mat_i8_xmx { 16 } else { 8 };
                            let nr = if has_asum == 1 && bs32 <= nr_max && w.rows >= 1024 { 2u32 } else { 1u32 };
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
                            labels.push(label);
                            return Ok(());
                        }
                    } else if gpu.coop_mat_i8_rdna3 && (w.fmt == Q4_MM_Q8 || w.fmt == Q4_MM_IQ4XS) && w.k % 256 == 0 {
                        let need_q8 = bar || last_q8_src != Some((x_idx, w.k, 0));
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
                            labels.push("f16_to_q8");
                            last_q8_src = Some((x_idx, w.k, 0));
                            true
                        } else {
                            false
                        };
                        if w.fmt == Q4_MM_Q8 {
                            let p = push_pipe(
                                pipes,
                                kernels::inkling::pipe_q8_m_rows(
                                    gpu, bs32, false,
                                    &keep[w.ci], &keep[w.pi], &keep[i_blk_q8], &keep[i_blk_sa], &keep[y_idx],
                                )?,
                            );
                            let pc = kernels::inkling::PcQ8 { n_rows: w.rows, n_blocks: w.k / 32, mode: 0 };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((p, w.rows.div_ceil(8), 1, 1, mm_bar));
                        } else {
                            let nb = w.k / 256;
                            let bufs = [
                                &keep[w.ci], &keep[w.pi], &keep[i_blk_q8], &keep[i_blk_sa],
                                &keep[y_idx], &keep[y_idx], &keep[y_idx], &keep[y_idx],
                                &keep[y_idx], &keep[y_idx], &keep[y_idx], &keep[y_idx],
                            ];
                            let p = push_pipe(
                                pipes,
                                gpu.new_pipe_sg(kernels::L4T_SPV, &bufs, 8, 256, &[(0, bs32), (1, 0u32), (2, 1u32)], 32)?,
                            );
                            let pc = kernels::PcL4t { n_rows: w.rows, n_blocks: nb };
                            pushes.push(bytemuck::bytes_of(&pc).to_vec());
                            meta.push((p, w.rows.div_ceil(8), 1, 1, mm_bar));
                        }
                        labels.push(label);
                        return Ok(());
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
                    labels.push(label);
                    return Ok(());
                }
                // On Apple10+ (M5+) Metal, prefer our dedicated K-split `qwen4_df2_nax.metal` (`HEIGHT=8`, `SPLITS=8`,
                // direct device `half` tensor for A, zero K-loop TG barriers) over both `pipe_q4_mm(32x8)` and
                // `pipe_q4_mm_prefill_nax_opt`.
                #[cfg(target_os = "macos")]
                if enable_single_nax
                    && bs32 <= 8
                    && df2_nax::supported(gpu, w.canon, w.rows, w.k)
                {
                    let splits = 8u32;
                    let p = push_pipe(
                        pipes,
                        df2_nax::pipe_mm(
                            gpu,
                            w.canon,
                            8,
                            splits,
                            false,
                            &keep[w.ci],
                            &keep[w.pi],
                            &keep[x_idx],
                            &keep[y_idx],
                            &keep[i_dummy],
                        )?,
                    );
                    let pc = df2_nax::PcDf2Nax::new(w.rows, bs32, w.k, 0, 0);
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((p, w.rows.div_ceil(32), 1, 1, bar));
                    labels.push(label);
                    used_single_nax = true;
                    return Ok(());
                }
                // Fallback on Apple10+ (M5+) Metal when `LUNATIC_DF2_KSPLIT=0`: large-M (`rows >= 4096`) on prefill NAX.
                if enable_single_nax
                    && w.rows >= 4096
                    && mm_prefill_nax_supported(gpu, w.canon, 0, w.rows, w.k, 1)
                {
                    let sgs = 2u32;
                    let p = push_pipe(
                        pipes,
                        pipe_q4_mm_prefill_nax_opt(
                            gpu,
                            w.canon,
                            0,
                            sgs,
                            false,
                            &keep[w.ci],
                            &keep[w.pi],
                            &keep[x_idx],
                            &keep[y_idx],
                            &keep[i_dummy],
                            &keep[i_dummy],
                        )?,
                    );
                    let pc = PcQ4Mm { m: w.rows, n: bs32, k: w.k, split_k: 1, hc: 1 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    meta.push((p, w.rows.div_ceil(sgs * 32), bs32.div_ceil(PREFILL_NAX_TOKENS), 1, bar));
                    labels.push(label);
                    used_single_nax = true;
                    return Ok(());
                }
                let eff_bm = if cfg!(target_os = "macos") && bn == 8 {
                    kernels::qwen4::mm8_tile_rows(gpu, w.rows)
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
                labels.push(label);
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
            labels.push("init_block");
            let idx_after_init = meta.len();
            let mut idx_after_ac_proj = Vec::with_capacity(lws.len());
            let mut idx_after_ac0 = Vec::with_capacity(lws.len());
            let mut idx_after_qkv = Vec::with_capacity(lws.len());
            let mut idx_after_ap = Vec::with_capacity(lws.len());

            for (il, lw) in lws.iter().enumerate() {
                // 2a. attn_conv_proj -> DF2_CONV(side=0)
                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "attn_conv_proj", &lw.w_attn_conv_proj, i_blk_norm_f16, i_blk_dyn, true)?;
                idx_after_ac_proj.push(meta.len());
                #[cfg(target_os = "macos")]
                let fast_conv = enable_single_nax
                    && df2_nax::ok(gpu)
                    && cfg.conv_kernel == 2
                    && cfg.conv_group_size == 16
                    && h % 16 == 0;
                #[cfg(not(target_os = "macos"))]
                let fast_conv = false;
                if fast_conv {
                    #[cfg(target_os = "macos")]
                    {
                        let p_ac0 = push_pipe(
                            &mut pipes,
                            df2_nax::pipe_conv(
                                gpu,
                                0,
                                &keep[i_blk_norm_f16],
                                &keep[lw.i_attn_conv_base],
                                &keep[i_blk_dyn],
                                &keep[i_blk_res],
                                &keep[i_dummy],
                                &keep[i_blk_conv_f16],
                                &keep[i_dummy],
                            )?,
                        );
                        let pc = df2_nax::PcDf2Nax { m: h as u32, n: bs32, k: bs32, a3: 16, a4: 0, f0: cfg.rms_eps, f1: 0.0 };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((p_ac0, bs32, 1, 1, true));
                        labels.push("conv_in");
                    }
                } else {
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
                    labels.push("conv_in");
                }
                idx_after_ac0.push(meta.len());

                // 2b. Q, K, V in parallel -> DF2_ATTN_PREP -> DF2_ATTN_RING -> o_proj -> DF2_CONV(side=1, +res, +ffn_norm)
                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "w_q", &lw.w_q, i_blk_conv_f16, i_blk_q, true)?;
                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "w_k", &lw.w_k, i_blk_conv_f16, i_blk_k, false)?;
                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "w_v", &lw.w_v, i_blk_conv_f16, i_blk_v, false)?;
                idx_after_qkv.push(meta.len());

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
                labels.push("attn_prep");
                idx_after_ap.push(meta.len());

                if ring_split_1l > 0 && enable_single_nax {
                    #[cfg(target_os = "macos")]
                    {
                        let p_rs = push_pipe(
                            &mut pipes,
                            df2_nax::pipe_ring_split(
                                gpu,
                                &keep[i_blk_q],
                                &keep[k_ring_idxs[il]],
                                &keep[v_ring_idxs[il]],
                                &keep[i_blk_kv_noise],
                                &keep[i_ring_partials],
                                &keep[i_propose_frame],
                                &keep[i_dummy],
                            )?,
                        );
                        let pc_rs = df2_nax::PcDf2Nax {
                            m: nh as u32,
                            n: nkv as u32,
                            k: win as u32,
                            a3: bs32,
                            a4: ring_split_1l,
                            f0: if noncausal { 1.0 } else { 0.0 },
                            f1: 0.0,
                        };
                        let q_groups = (nkv * ((nh / nkv) / 4)) as u32;
                        pushes.push(bytemuck::bytes_of(&pc_rs).to_vec());
                        meta.push((p_rs, q_groups, ring_split_1l, 1, true));
                        labels.push("attn_ring_split");

                        let p_rr = push_pipe(
                            &mut pipes,
                            df2_nax::pipe_ring_reduce(
                                gpu,
                                &keep[i_ring_partials],
                                &keep[i_blk_attn_f16],
                                &keep[i_dummy],
                            )?,
                        );
                        pushes.push(bytemuck::bytes_of(&pc_rs).to_vec());
                        meta.push((p_rr, q_groups, 1, 1, true));
                        labels.push("attn_ring_red");
                    }
                } else {
                    let use_ring_nax =
                        kernels::qwen4::df2_attn_ring_nax_supported(gpu, nh as u32, nkv as u32, hd as u32);
                    let split_ring = cfg!(target_os = "macos")
                        || ((flint || xe_glimmer) && cfg!(target_os = "linux") && gpu.coopmat.f16_m == 8);
                    let p_ar = push_pipe(
                        &mut pipes,
                        if use_ring_nax {
                            // Variant 1 (`ROW_TILE=1`) maximizes 1-lane occupancy on 20-core M5 Pro (2.51x faster).
                            kernels::qwen4::pipe_q4_df2_attn_ring_nax_variant(
                                gpu,
                                1,
                                &keep[i_blk_q],
                                &keep[k_ring_idxs[il]],
                                &keep[v_ring_idxs[il]],
                                &keep[i_blk_kv_noise],
                                &keep[i_blk_attn_f16],
                                &keep[i_propose_frame],
                            )?
                        } else {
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
                            )?
                        },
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
                    let (ar_gx, ar_gy) = if use_ring_nax {
                        kernels::qwen4::df2_attn_ring_nax_grid_for(nh as u32, nkv as u32, bs32, 1)
                    } else {
                        ((if split_ring { nh } else { nkv }) as u32, bs32)
                    };
                    meta.push((p_ar, ar_gx, ar_gy, 1, true));
                    labels.push("attn_ring");
                }

                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "w_out", &lw.w_out, i_blk_attn_f16, i_blk_sub_f32, true)?;
                if fast_conv {
                    #[cfg(target_os = "macos")]
                    {
                        let p_ac1 = push_pipe(
                            &mut pipes,
                            df2_nax::pipe_conv(
                                gpu,
                                1,
                                &keep[i_blk_sub_f32],
                                &keep[lw.i_attn_conv_base],
                                &keep[i_blk_dyn],
                                &keep[i_blk_res],
                                &keep[lw.i_ffn_norm],
                                &keep[i_blk_norm_f16],
                                &keep[i_dummy],
                            )?,
                        );
                        let pc = df2_nax::PcDf2Nax { m: h as u32, n: bs32, k: bs32, a3: 16, a4: 0, f0: cfg.rms_eps, f1: 0.0 };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((p_ac1, bs32, 1, 1, true));
                        labels.push("conv_out");
                    }
                } else {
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
                    labels.push("conv_out");
                }

                // 2c. ffn_conv_proj -> DF2_CONV(side=0) -> ffn_gate + ffn_up -> SwiGLU -> ffn_down -> DF2_CONV(side=1, +res, +next_norm)
                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "ffn_conv_proj", &lw.w_ffn_conv_proj, i_blk_norm_f16, i_blk_dyn, true)?;
                if fast_conv {
                    #[cfg(target_os = "macos")]
                    {
                        let p_mc0 = push_pipe(
                            &mut pipes,
                            df2_nax::pipe_conv(
                                gpu,
                                0,
                                &keep[i_blk_norm_f16],
                                &keep[lw.i_ffn_conv_base],
                                &keep[i_blk_dyn],
                                &keep[i_blk_res],
                                &keep[i_dummy],
                                &keep[i_blk_conv_f16],
                                &keep[i_dummy],
                            )?,
                        );
                        let pc = df2_nax::PcDf2Nax { m: h as u32, n: bs32, k: bs32, a3: 16, a4: 0, f0: cfg.rms_eps, f1: 0.0 };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((p_mc0, bs32, 1, 1, true));
                        labels.push("conv_in");
                    }
                } else {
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
                    labels.push("conv_in");
                }

                #[cfg(target_os = "macos")]
                let fused_gu = enable_single_nax
                    && bs32 <= 8
                    && lw.w_gate.canon == lw.w_up.canon
                    && df2_nax::supported(gpu, lw.w_gate.canon, lw.w_gate.rows, lw.w_gate.k);
                #[cfg(not(target_os = "macos"))]
                let fused_gu = false;
                if fused_gu {
                    #[cfg(target_os = "macos")]
                    {
                        let p_gu = push_pipe(
                            &mut pipes,
                            df2_nax::pipe_gate_up_swiglu(
                                gpu,
                                lw.w_gate.canon,
                                8,
                                &keep[lw.w_gate.ci],
                                &keep[lw.w_gate.pi],
                                &keep[lw.w_up.ci],
                                &keep[lw.w_up.pi],
                                &keep[i_blk_conv_f16],
                                &keep[i_blk_mid_f16],
                                &keep[i_dummy],
                            )?,
                        );
                        let pc = df2_nax::PcDf2Nax::new(lw.w_gate.rows, bs32, lw.w_gate.k, 0, 0);
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((p_gu, lw.w_gate.rows.div_ceil(32), 1, 1, true));
                        labels.push("gate_up_swiglu");
                        used_fused_nax = true;
                    }
                } else {
                    add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "w_gate", &lw.w_gate, i_blk_conv_f16, i_blk_gate, true)?;
                    add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "w_up", &lw.w_up, i_blk_conv_f16, i_blk_up, false)?;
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
                    labels.push("swiglu");
                }

                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "w_down", &lw.w_down, i_blk_mid_f16, i_blk_sub_f32, true)?;
                let i_next_norm = if il + 1 < lws.len() { lws[il + 1].i_attn_norm } else { i_out_norm };
                if fast_conv {
                    #[cfg(target_os = "macos")]
                    {
                        let p_mc1 = push_pipe(
                            &mut pipes,
                            df2_nax::pipe_conv(
                                gpu,
                                1,
                                &keep[i_blk_sub_f32],
                                &keep[lw.i_ffn_conv_base],
                                &keep[i_blk_dyn],
                                &keep[i_blk_res],
                                &keep[i_next_norm],
                                &keep[i_blk_norm_f16],
                                &keep[i_dummy],
                            )?,
                        );
                        let pc = df2_nax::PcDf2Nax { m: h as u32, n: bs32, k: bs32, a3: 16, a4: 0, f0: cfg.rms_eps, f1: 0.0 };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((p_mc1, bs32, 1, 1, true));
                        labels.push("conv_out");
                    }
                } else {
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
                    labels.push("conv_out");
                }
            }

            // 3. `selector_hidden` + Shortlist LM head in parallel -> TOPK16 on proposal rows `1..bs`!
            let propose_head_start = meta.len() as u32;
            let metal_q8_lm = cfg!(target_os = "macos")
                && lm_fmt == Q4_MM_Q8
                && bs32 == 8
                && h % 32 == 0
                && sl_len >= 64;
            #[cfg(target_os = "macos")]
            let fused_lm_topk = enable_single_nax
                && !metal_q8_lm
                && bs32 == 8
                && top_k == 16
                && topk_parts > 0
                && df2_nax::supported(gpu, lm_canon, sl_len as u32, h as u32);
            #[cfg(not(target_os = "macos"))]
            let fused_lm_topk = false;

            if fused_lm_topk {
                #[cfg(target_os = "macos")]
                {
                    let p_lm = push_pipe(
                        &mut pipes,
                        df2_nax::pipe_lm_topk(
                            gpu,
                            lm_canon,
                            8,
                            4,
                            &keep[i_lm_codes],
                            &keep[i_lm_params],
                            &keep[i_blk_norm_prop],
                            &keep[i_topk_pvals],
                            &keep[i_topk_pids],
                            &keep[i_dummy],
                        )?,
                    );
                    let pc_lm = df2_nax::PcDf2Nax::new(
                        sl_len as u32,
                        steps as u32,
                        h as u32,
                        topk_parts,
                        steps as u32,
                    );
                    pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                    meta.push((p_lm, topk_parts, 1, 1, true));
                    labels.push("lm_head_topk");
                    used_fused_nax = true;
                }
            } else if metal_q8_lm {
                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "sel_h", &w_sel_h, i_blk_norm_f16, i_sel_h_out, true)?;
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
                    labels.push("lm_f16_to_q8");
                    true
                } else {
                    false
                };
                let (p_lm, lm_gx) = if kernels::qwen4::verify_nax_ok(gpu) {
                    (
                        push_pipe(
                            &mut pipes,
                            kernels::qwen4::pipe_dense_verify_nax(
                                gpu,
                                Canonical::Q8,
                                bs32,
                                32,
                                8,
                                &keep[i_lm_codes],
                                &keep[i_lm_params],
                                &keep[i_blk_q8],
                                &keep[i_blk_sa],
                                &keep[i_logits],
                            )?,
                        ),
                        (sl_len as u32).div_ceil(32),
                    )
                } else {
                    (
                        push_pipe(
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
                        ),
                        (sl_len as u32).div_ceil(64),
                    )
                };
                let pc_lm = PcQ8 {
                    n_rows: sl_len as u32,
                    n_blocks: (h / 32) as u32,
                    mode: 0,
                };
                pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                meta.push((p_lm, lm_gx, 1, 1, lm_bar));
                labels.push("lm_head");
            } else if (gpu.coop_mat_i8_rdna3 || gpu.coop_mat_i8_xmx) && kq_layout(lm_fmt).is_some() && h % 256 == 0 {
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
                labels.push("lm_f16_to_q8");
                let nb = (h / 256) as u32;
                // `nr = 2` wins at the 16-token propose batch on Intel Xe too (same rule as the
                // drafter projections: 2 rows/WG at bs <= 16).
                let nr_max = if gpu.coop_mat_i8_xmx { 16 } else { 8 };
                let nr = if has_asum == 1 && bs32 <= nr_max && sl_len >= 1024 { 2u32 } else { 1u32 };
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
                labels.push("lm_head");
            } else if gpu.coop_mat_i8_rdna3 && (lm_fmt == Q4_MM_Q8 || lm_fmt == Q4_MM_IQ4XS) && h % 256 == 0 {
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
                meta.push((pq, (h / 256) as u32, bs32, 1, true));
                labels.push("lm_f16_to_q8");
                let p_lm = if lm_fmt == Q4_MM_Q8 {
                    let p = push_pipe(
                        &mut pipes,
                        kernels::inkling::pipe_q8_m_rows(
                            gpu, bs32, false,
                            &keep[i_lm_codes], &keep[i_lm_params], &keep[i_blk_q8], &keep[i_blk_sa], &keep[i_logits],
                        )?,
                    );
                    let pc_lm = kernels::inkling::PcQ8 { n_rows: sl_len as u32, n_blocks: (h / 32) as u32, mode: 0 };
                    pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                    p
                } else {
                    let nb = (h / 256) as u32;
                    let bufs = [
                        &keep[i_lm_codes], &keep[i_lm_params], &keep[i_blk_q8], &keep[i_blk_sa],
                        &keep[i_logits], &keep[i_logits], &keep[i_logits], &keep[i_logits],
                        &keep[i_logits], &keep[i_logits], &keep[i_logits], &keep[i_logits],
                    ];
                    let p = push_pipe(
                        &mut pipes,
                        gpu.new_pipe_sg(kernels::L4T_SPV, &bufs, 8, 256, &[(0, bs32), (1, 0u32), (2, 1u32)], 32)?,
                    );
                    let pc_lm = kernels::PcL4t { n_rows: sl_len as u32, n_blocks: nb };
                    pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                    p
                };
                meta.push((p_lm, (sl_len as u32).div_ceil(8), 1, 1, true));
                labels.push("lm_head");
            } else if cfg!(target_os = "macos")
                && !flint
                && mm_prefill_nax_supported(gpu, lm_canon, 0, sl_len as u32, h as u32, 1)
            {
                let p_lm = push_pipe(
                    &mut pipes,
                    pipe_q4_mm_prefill_nax_opt(
                        gpu,
                        lm_canon,
                        0,
                        4,
                        false,
                        &keep[i_lm_codes],
                        &keep[i_lm_params],
                        &keep[i_blk_norm_f16],
                        &keep[i_logits],
                        &keep[i_dummy],
                        &keep[i_dummy],
                    )?,
                );
                let pc_lm = PcQ4Mm { m: sl_len as u32, n: bs32, k: h as u32, split_k: 1, hc: 1 };
                pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                meta.push((p_lm, (sl_len as u32).div_ceil(128), bs32.div_ceil(PREFILL_NAX_TOKENS), 1, true));
                labels.push("lm_head");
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
                labels.push("lm_head");
            }

            if !metal_q8_lm {
                add_mm8(&mut pipes, &mut pushes, &mut meta, &mut labels, "sel_h", &w_sel_h, i_blk_norm_f16, i_sel_h_out, false)?;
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
                if !fused_lm_topk {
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
                    labels.push("topk_stage0");
                }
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
                labels.push("topk_stage1");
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
                labels.push("topk_1stage");
            }

            let items: Vec<Item> = meta
                .iter()
                .enumerate()
                .map(|(idx, &(pi, gx, gy, gz, bar))| Item::Dispatch3(&pipes[pi], &pushes[idx], gx, gy, gz, bar))
                .collect();
            let cmd_propose = gpu.record_items(&items)?;

            // On M5+ Metal, also pre-record interleaved `cmd_propose_commit[1..=bs]` overlapping tap commit
            // with layer 0..N-1 pre-attention phases (zero extra barriers; hides L1..4 K/V commit completely).
            let mut cmd_propose_commit: Vec<Option<RecordedCmd>> = std::iter::repeat_with(|| None).take(bs + 1).collect();
            let mut cmd_da_commit_propose_8: Option<(RecordedCmd, u32)> = None;
            let mut propose_commit_labels: Vec<Vec<&'static str>> = vec![Vec::new(); bs + 1];
            if enable_single_nax && parallel_kv_commit && !lws.is_empty() && bn == 8 {
                #[cfg(target_os = "macos")]
                let commit_ksplit_fc = df2_nax::supported(gpu, w_fc.canon, w_fc.rows, w_fc.k);
                #[cfg(not(target_os = "macos"))]
                let commit_ksplit_fc = false;
                let fc_bm = kernels::qwen4::mm8_tile_rows(gpu, w_fc.rows);
                let p_fc_mm32 = push_pipe(
                    &mut pipes,
                    if commit_ksplit_fc {
                        #[cfg(target_os = "macos")]
                        {
                            df2_nax::pipe_mm(
                                gpu,
                                w_fc.canon,
                                8,
                                8,
                                false,
                                &keep[w_fc.ci],
                                &keep[w_fc.pi],
                                &keep[i_taps_f16],
                                &keep[i_ctx_f32],
                                &keep[i_dummy],
                            )?
                        }
                        #[cfg(not(target_os = "macos"))]
                        unreachable!()
                    } else {
                        pipe_q4_mm(
                            gpu,
                            w_fc.fmt,
                            true,
                            0,
                            fc_bm,
                            8,
                            &keep[w_fc.ci],
                            &keep[w_fc.pi],
                            &keep[i_taps_f16],
                            &keep[i_ctx_f32],
                            &keep[i_tab],
                            &keep[i_dummy],
                        )?
                    },
                );
                let mut kv_mm32: Vec<(usize, usize, u32, bool)> = Vec::with_capacity(lws.len());
                for (il, lw) in lws.iter().enumerate() {
                    #[cfg(target_os = "macos")]
                    let ks_kv = df2_nax::supported(gpu, lw.w_k.canon, lw.w_k.rows, lw.w_k.k)
                        && df2_nax::supported(gpu, lw.w_v.canon, lw.w_v.rows, lw.w_v.k);
                    #[cfg(not(target_os = "macos"))]
                    let ks_kv = false;
                    let kbm = if ks_kv { 32 } else { kernels::qwen4::mm8_tile_rows(gpu, lw.w_k.rows) };
                    let (pk, pv) = if ks_kv {
                        #[cfg(target_os = "macos")]
                        {
                            (
                                push_pipe(
                                    &mut pipes,
                                    df2_nax::pipe_mm(
                                        gpu,
                                        lw.w_k.canon,
                                        8,
                                        8,
                                        false,
                                        &keep[lw.w_k.ci],
                                        &keep[lw.w_k.pi],
                                        &keep[i_ctx_f16],
                                        &keep[i_ctx_k_views_start + il],
                                        &keep[i_dummy],
                                    )?,
                                ),
                                push_pipe(
                                    &mut pipes,
                                    df2_nax::pipe_mm(
                                        gpu,
                                        lw.w_v.canon,
                                        8,
                                        8,
                                        false,
                                        &keep[lw.w_v.ci],
                                        &keep[lw.w_v.pi],
                                        &keep[i_ctx_f16],
                                        &keep[i_ctx_v_views_start + il],
                                        &keep[i_dummy],
                                    )?,
                                ),
                            )
                        }
                        #[cfg(not(target_os = "macos"))]
                        unreachable!()
                    } else {
                        (
                            push_pipe(
                                &mut pipes,
                                pipe_q4_mm(
                                    gpu,
                                    lw.w_k.fmt,
                                    true,
                                    0,
                                    kbm,
                                    8,
                                    &keep[lw.w_k.ci],
                                    &keep[lw.w_k.pi],
                                    &keep[i_ctx_f16],
                                    &keep[i_ctx_k_views_start + il],
                                    &keep[i_tab],
                                    &keep[i_dummy],
                                )?,
                            ),
                            push_pipe(
                                &mut pipes,
                                pipe_q4_mm(
                                    gpu,
                                    lw.w_v.fmt,
                                    true,
                                    0,
                                    kbm,
                                    8,
                                    &keep[lw.w_v.ci],
                                    &keep[lw.w_v.pi],
                                    &keep[i_ctx_f16],
                                    &keep[i_ctx_v_views_start + il],
                                    &keep[i_tab],
                                    &keep[i_dummy],
                                )?,
                            ),
                        )
                    };
                    kv_mm32.push((pk, pv, kbm, ks_kv));
                }
                for n in 1..=bs {
                    let n32 = n as u32;
                    let mut extra: Vec<(usize, (usize, u32, u32, u32, bool), Vec<u8>, &'static str)> = Vec::with_capacity(3 + 3 * lws.len());
                    if commit_ksplit_fc {
                        #[cfg(target_os = "macos")]
                        {
                            let pc_fc = df2_nax::PcDf2Nax::new(w_fc.rows, n32, w_fc.k, 0, 0);
                            extra.push((
                                idx_after_ac_proj[0],
                                (p_fc_mm32, w_fc.rows.div_ceil(32), 1, 1, false),
                                bytemuck::bytes_of(&pc_fc).to_vec(),
                                "commit_fc",
                            ));
                        }
                    } else if let Some((pq, p_fc_kq, nb, rwg)) = fc_kq_small[n] {
                        extra.push((
                            idx_after_init,
                            (pq, w_fc.k / 256, n32, 1, false),
                            q4_op_push(Q4_OP_F16_TO_Q8, w_fc.k, 0, 0, 0, 0, 0.0, 0.0),
                            "commit_fc_q8",
                        ));
                        extra.push((
                            idx_after_ac_proj[0],
                            (p_fc_kq, w_fc.rows.div_ceil(rwg), 1, 1, false),
                            bytemuck::bytes_of(&kernels::PcL4t { n_rows: w_fc.rows, n_blocks: nb }).to_vec(),
                            "commit_fc",
                        ));
                    } else {
                        extra.push((
                            idx_after_ac_proj[0],
                            (p_fc_mm32, w_fc.rows.div_ceil(fc_bm), n32.div_ceil(8), 1, false),
                            bytemuck::bytes_of(&PcQ4Mm { m: w_fc.rows, n: n32, k: w_fc.k, split_k: 1, hc: 1 }).to_vec(),
                            "commit_fc",
                        ));
                    }
                    extra.push((
                        idx_after_ac0[0],
                        (p_enc_norm, 1, n32, 1, false),
                        q4_op_push(PF_OP_RMS_NORM_F16, h as u32, 0, 0, 0, 0, cfg.rms_eps, 0.0),
                        "commit_enc_norm",
                    ));
                    let kvc_push = q4_op_push(
                        Q4_OP_DF2_KV_COMMIT,
                        kv_commit_flags,
                        nkv as u32,
                        hd as u32,
                        win as u32,
                        0,
                        cfg.rms_eps,
                        cfg.rope_base,
                    );
                    for (il, &(pk, pv, kbm, ks_kv)) in kv_mm32.iter().enumerate() {
                        let cl = &commit_layers[il];
                        let pc_kv = if ks_kv {
                            #[cfg(target_os = "macos")]
                            {
                                bytemuck::bytes_of(&df2_nax::PcDf2Nax::new(cl.k_rows, n32, cl.k_k, 0, 0)).to_vec()
                            }
                            #[cfg(not(target_os = "macos"))]
                            unreachable!()
                        } else {
                            bytemuck::bytes_of(&PcQ4Mm { m: cl.k_rows, n: n32, k: cl.k_k, split_k: 1, hc: 1 }).to_vec()
                        };
                        let kv_gy = if ks_kv { 1 } else { n32.div_ceil(8) };
                        let kv_at = if il == 0 { idx_after_qkv[0] } else { idx_after_ac_proj[il] };
                        let cm_at = if il == 0 { idx_after_ap[0] } else { idx_after_qkv[il] };
                        extra.push((kv_at, (pk, cl.k_rows.div_ceil(kbm), kv_gy, 1, false), pc_kv.clone(), "commit_kv_mm"));
                        extra.push((kv_at, (pv, cl.k_rows.div_ceil(kbm), kv_gy, 1, false), pc_kv, "commit_kv_mm"));
                        extra.push((cm_at, (p_kv_commit_par[il], nkv as u32, n32, 1, false), kvc_push.clone(), "commit_kv_ring"));
                    }
                    let mut m_all = Vec::with_capacity(meta.len() + extra.len());
                    let mut p_all = Vec::with_capacity(pushes.len() + extra.len());
                    let mut l_all = Vec::with_capacity(labels.len() + extra.len());
                    for i in 0..meta.len() {
                        m_all.push(meta[i]);
                        p_all.push(pushes[i].clone());
                        l_all.push(labels[i]);
                        let next_i = i + 1;
                        for &(at, ref em, ref ep, el) in &extra {
                            if at == next_i {
                                m_all.push(*em);
                                p_all.push(ep.clone());
                                l_all.push(el);
                            }
                        }
                    }
                    let items_pc: Vec<Item> = m_all
                        .iter()
                        .enumerate()
                        .map(|(idx, &(pi, gx, gy, gz, bar))| Item::Dispatch3(&pipes[pi], &p_all[idx], gx, gy, gz, bar))
                        .collect();
                    cmd_propose_commit[n] = Some(gpu.record_items(&items_pc)?);
                    propose_commit_labels[n] = l_all;
                    #[cfg(target_os = "macos")]
                    if n == bs && bs == 8 {
                        let da_kvc_push = q4_op_push(
                            Q4_OP_DF2_KV_COMMIT,
                            kv_commit_flags | 4u32,
                            nkv as u32,
                            hd as u32,
                            win as u32,
                            0,
                            cfg.rms_eps,
                            cfg.rope_base,
                        );
                        let mut da_p_all = p_all;
                        for (idx, lbl) in propose_commit_labels[n].iter().enumerate() {
                            if *lbl == "commit_kv_ring" {
                                da_p_all[idx] = da_kvc_push.clone();
                            }
                        }
                        let mut da_head_start = 0u32;
                        let mut seen_meta = 0usize;
                        for i in 0..meta.len() {
                            if i == propose_head_start as usize {
                                da_head_start = seen_meta as u32;
                                break;
                            }
                            seen_meta += 1;
                            let next_i = i + 1;
                            for &(at, _, _, _) in &extra {
                                if at == next_i {
                                    seen_meta += 1;
                                }
                            }
                        }
                        let items_da: Vec<Item> = m_all
                            .iter()
                            .enumerate()
                            .map(|(idx, &(pi, gx, gy, gz, bar))| {
                                Item::Dispatch3(&pipes[pi], &da_p_all[idx], gx, gy, gz, bar)
                            })
                            .collect();
                        cmd_da_commit_propose_8 = Some((gpu.record_items(&items_da)?, da_head_start));
                    }
                }
            }
            let _ = &cmd_da_commit_propose_8;
            let _ = propose_head_start;
            (cmd_propose, propose_head_start, cmd_propose_commit, cmd_da_commit_propose_8, labels, propose_commit_labels)
        };
        #[cfg(not(target_os = "macos"))]
        let _ = (propose_head_start, cmd_da_commit_propose_8);
        used_single_nax |= used_fused_nax;

        Ok(Self {
            cfg,
            max_commit,
            sl_len,
            normal_rope,
            single_nax: used_single_nax,
            _sc: dsc,
            pipes,
            #[cfg(target_os = "macos")]
            lane_inputs: Df2LaneInputs {
                dummy: i_dummy,
                fc: w_fc,
                enc_norm: i_enc_norm,
                out_norm: i_out_norm,
                sel_h: w_sel_h,
                lm: Df2W {
                    ci: i_lm_codes,
                    pi: i_lm_params,
                    canon: lm_canon,
                    fmt: lm_fmt,
                    k: h as u32,
                    rows: sl_len as u32,
                },
                sl_ids: shortlist.as_ref().map(|sl| sl.i_sl_ids),
                mask_emb: i_mask_emb,
                layers: lws,
                topk_parts,
                noncausal,
            },
            #[cfg(target_os = "macos")]
            lanes: None,
            keep,
            p_fc_sm,
            p_fc_lg,
            fc_nax_lg,
            fc_rows: w_fc.rows,
            fc_k: w_fc.k,
            p_enc_norm,
            commit_layers,
            cmd_propose,
            #[cfg(target_os = "macos")]
            propose_head_start,
            #[cfg(target_os = "macos")]
            propose_labels,
            cmd_commit_small,
            #[cfg(target_os = "macos")]
            cmd_da_commit_8,
            #[cfg(target_os = "macos")]
            cmd_da_commit_16,
            cmd_propose_commit,
            #[cfg(target_os = "macos")]
            cmd_da_commit_propose_8,
            #[cfg(target_os = "macos")]
            propose_commit_labels,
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

    /// Whether the single-stream `cmd_propose` schedule uses M5+ NAX projections (`pipe_q4_mm_prefill_nax_opt`).
    pub fn uses_single_nax(&self) -> bool {
        self.single_nax
    }

    pub fn taps_buf(&self) -> &Buf {
        &self.keep[self.i_taps_f16]
    }

    #[cfg(target_os = "macos")]
    pub fn commit_frame_buf(&self) -> &Buf {
        &self.keep[self.i_commit_frame]
    }

    #[cfg(target_os = "macos")]
    pub fn propose_frame_buf(&self) -> &Buf {
        &self.keep[self.i_propose_frame]
    }

    #[cfg(target_os = "macos")]
    pub fn has_shortlist(&self) -> bool {
        self.shortlist.is_some()
    }

    /// Runs for single-lane `DecodeAhead` tail (`tap_commit + 5 draft layers`, plus head when `include_head`).
    #[cfg(target_os = "macos")]
    pub fn da_tail_runs(&self, max_n_kept: usize, include_head: bool) -> Option<Vec<vk::Run<'_>>> {
        if max_n_kept <= 8 {
            if let Some((ref cmd, head_start)) = self.cmd_da_commit_propose_8 {
                let count = if include_head { cmd.n_steps() } else { head_start };
                return Some(vec![vk::Run { cmd, first: 0, count, barrier: true }]);
            }
            if let Some(ref c8) = self.cmd_da_commit_8 {
                let count = if include_head { self.cmd_propose.n_steps() } else { self.propose_head_start };
                return Some(vec![
                    vk::Run::whole(c8),
                    vk::Run { cmd: &self.cmd_propose, first: 0, count, barrier: true },
                ]);
            }
            None
        } else if max_n_kept <= 16 {
            let c16 = self.cmd_da_commit_16.as_ref()?;
            let count = if include_head { self.cmd_propose.n_steps() } else { self.propose_head_start };
            Some(vec![
                vk::Run::whole(c16),
                vk::Run { cmd: &self.cmd_propose, first: 0, count, barrier: true },
            ])
        } else {
            None
        }
    }

    /// Run for single-lane `DecodeAhead` tap-commit-only tail (e.g. during copy bursts or final turn).
    #[cfg(target_os = "macos")]
    pub fn da_commit_only_run(&self, max_n_kept: usize) -> Option<vk::Run<'_>> {
        if max_n_kept <= 8 {
            self.cmd_da_commit_8.as_ref().map(vk::Run::whole)
        } else if max_n_kept <= 16 {
            self.cmd_da_commit_16.as_ref().map(vk::Run::whole)
        } else {
            None
        }
    }

    /// Runs for single-lane `DecodeAhead` deferred draft head (`sel_h + lm_head + topk16`) when `tail` ran layers only.
    #[cfg(target_os = "macos")]
    pub fn da_head_runs(&self, max_n_kept: usize) -> Option<Vec<vk::Run<'_>>> {
        if max_n_kept <= 8 {
            if let Some((ref cmd, head_start)) = self.cmd_da_commit_propose_8 {
                let count = cmd.n_steps().saturating_sub(head_start);
                return Some(vec![vk::Run { cmd, first: head_start, count, barrier: true }]);
            }
        }
        let count = self.cmd_propose.n_steps().saturating_sub(self.propose_head_start);
        Some(vec![vk::Run { cmd: &self.cmd_propose, first: self.propose_head_start, count, barrier: true }])
    }

    /// Read back single-lane Top-16 candidates & selector hidden states (after GPU completion) and grow
    /// the rooted draft tree with optional stochastic rejection proposals.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn read_propose_and_grow_tree(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        max_drafts: usize,
        policy: &DraftPolicy,
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        lookup_acc: Option<&LookupAcceptance>,
        lookup_sampled: bool,
        stoch: Option<(&SampleCfg, &mut Rng)>,
        out_tree: &mut Df2DraftTree,
    ) -> Result<()> {
        let steps = self.cfg.block_size.saturating_sub(1).min(7);
        let max_k = if steps == 0 {
            0
        } else if allow_tree {
            max_drafts.min(15)
        } else {
            max_drafts.min(steps)
        };
        out_tree.clear_with_root(anchor_tok);
        if max_k == 0 {
            return Ok(());
        }
        gpu.read_buf(&self.keep[self.i_top_vals], bytemuck::cast_slice_mut(&mut self.top_vals_host))?;
        gpu.read_buf(&self.keep[self.i_top_ids], bytemuck::cast_slice_mut(&mut self.top_ids_host))?;
        gpu.read_buf(&self.keep[self.i_sel_h_out], bytemuck::cast_slice_mut(&mut self.sel_h_host))?;

        let mut lin_block = Vec::with_capacity(self.cfg.block_size);
        let mut lin_probs = Vec::with_capacity(self.cfg.block_size);
        let rows = Proposals { top_vals: &self.top_vals_host, top_ids: &self.top_ids_host, sel_h: &self.sel_h_host };
        self.walk(rows, anchor_tok, &mut lin_block, Some(&mut lin_probs));
        self.grow_tree_with_stoch(
            rows,
            &lin_block,
            &lin_probs,
            max_k,
            policy,
            verify_all,
            allow_tree,
            burst_alt,
            lookup_acc,
            lookup_sampled,
            stoch,
            out_tree,
        );
        Ok(())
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

    pub fn write_kv_snapshot(&self, gpu: &Gpu, bytes: &[u8]) -> Result<()> {
        let rb = self.ring_bytes() as usize;
        anyhow::ensure!(bytes.len() == self.kv_snapshot_bytes() as usize, "DFlash-2 kv snapshot size mismatch");
        for i in 0..self.cfg.n_layer {
            let off = i * 2 * rb;
            gpu.write_buf(&self.keep[self.k_ring_idxs[i]], &bytes[off..off + rb])?;
            gpu.write_buf(&self.keep[self.v_ring_idxs[i]], &bytes[off + rb..off + 2 * rb])?;
        }
        Ok(())
    }

    pub fn reset_state(&self, gpu: &Gpu) -> Result<()> {
        let zeros = vec![0u8; self.ring_bytes() as usize];
        for i in 0..self.cfg.n_layer {
            gpu.write_buf(&self.keep[self.k_ring_idxs[i]], &zeros)?;
            gpu.write_buf(&self.keep[self.v_ring_idxs[i]], &zeros)?;
        }
        Ok(())
    }

    /// Returns `true` if any token in `tokens` is missing from the dynamic shortlist and needs a GPU update.
    /// Callers overlapping async GPU drafting with host work can check this in O(len) with zero GPU touches.
    pub fn needs_observe(&self, tokens: &[u32]) -> bool {
        let Some(sl) = &self.shortlist else {
            return false;
        };
        if sl.dyn_cap == 0 {
            return false;
        }
        tokens.iter().any(|&tok| sl.t2d.get(tok as usize) == Some(&u32::MAX))
    }

    /// Update dynamic UMA shortlist ring for any newly encountered prompt / generated tokens.
    pub fn observe_tokens(&mut self, gpu: &Gpu, sc_tgt: &Sidecar, tokens: &[u32]) -> Result<()> {
        let Some(sl) = &mut self.shortlist else {
            return Ok(());
        };
        if sl.dyn_cap == 0 {
            return Ok(());
        }
        for &tok in tokens {
            if sl.t2d.get(tok as usize) == Some(&u32::MAX) {
                let slot = sl.static_len + sl.dyn_cursor;
                sl.dyn_cursor = (sl.dyn_cursor + 1) % sl.dyn_cap;
                sl.put(gpu, &self.keep, sc_tgt, slot, tok)?;
            }
        }
        Ok(())
    }

    /// Put back the shortlist rows of a fresh load, so that a request drafts the same whatever ran before it.
    /// Rewrites only the slots earlier requests changed (at most `dyn_cap` = 1,024 rows, a few MB).
    pub fn restart_shortlist(&mut self, gpu: &Gpu, sc_tgt: &Sidecar) -> Result<()> {
        let Some(sl) = &mut self.shortlist else {
            return Ok(());
        };
        for i in 0..sl.dyn_cap {
            let (slot, tok) = (sl.static_len + i, sl.initial_dyn[i]);
            if sl.d2t[slot] != tok {
                sl.put(gpu, &self.keep, sc_tgt, slot, tok)?;
            }
        }
        sl.dyn_cursor = 0;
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
        let (fc_bm, fc_bn) = if use_lg && self.fc_nax_lg { (PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS) } else { (64u32, bn) };
        meta.push((
            if use_lg { self.p_fc_lg } else { self.p_fc_sm },
            self.fc_rows.div_ceil(fc_bm),
            n32.div_ceil(fc_bn),
            1,
            false,
        ));
        pushes.push(q4_op_push(PF_OP_RMS_NORM_F16, self.cfg.h as u32, 0, 0, 0, 0, self.cfg.rms_eps, 0.0));
        meta.push((self.p_enc_norm, 1, n32, 1, true));

        for cl in &self.commit_layers {
            let pc_kv = PcQ4Mm { m: cl.k_rows, n: n32, k: cl.k_k, split_k: 1, hc: 1 };
            pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
            let (k_bm, k_bn) = if use_lg && cl.k_nax_lg { (PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS) } else { (64u32, bn) };
            meta.push((
                if use_lg { cl.p_k_lg } else { cl.p_k_sm },
                cl.k_rows.div_ceil(k_bm),
                n32.div_ceil(k_bn),
                1,
                true,
            ));
            pushes.push(bytemuck::bytes_of(&pc_kv).to_vec());
            let (v_bm, v_bn) = if use_lg && cl.v_nax_lg { (PREFILL_NAX_ROWS, PREFILL_NAX_TOKENS) } else { (64u32, bn) };
            meta.push((
                if use_lg { cl.p_v_lg } else { cl.p_v_sm },
                cl.k_rows.div_ceil(v_bm),
                n32.div_ceil(v_bn),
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
        let mut items: Vec<Item> = Vec::with_capacity(meta.len() + 1);
        if row_off > 0 {
            let row_bytes = (self.fc_k as u64) * 2;
            // The GPU may copy in any order, so rows that move by less than their number go in pieces that don't overlap.
            for at in (0..count).step_by(row_off) {
                items.push(Item::Copy(
                    &self.keep[self.i_taps_f16],
                    ((row_off + at) as u64) * row_bytes,
                    &self.keep[self.i_taps_f16],
                    (at as u64) * row_bytes,
                    (row_off.min(count - at) as u64) * row_bytes,
                ));
            }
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
        out_probs: Option<&mut Vec<f32>>,
    ) -> Result<(f64, f32)> {
        let frame = [ctx_pos, anchor_tok, 0, 0];
        gpu.write_buf(&self.keep[self.i_propose_frame], bytemuck::cast_slice(&frame))?;
        let secs = if let Some((state_cmd, n_kept, start_pos)) = pre_commit {
            #[cfg(target_os = "macos")]
            {
                if n_kept > 0 && n_kept < self.cmd_propose_commit.len() {
                    if let Some(ref cmd_pc) = self.cmd_propose_commit[n_kept] {
                        let cframe = [start_pos, n_kept as u32, 0, 0];
                        gpu.write_buf(&self.keep[self.i_commit_frame], bytemuck::cast_slice(&cframe))?;
                        match state_cmd {
                            Some(sc) => gpu.submit_recorded_pair(sc, cmd_pc)?,
                            None => gpu.submit_recorded(cmd_pc)?,
                        }
                    } else {
                        let df2_cmd = self.prepare_commit_staged_taps(gpu, n_kept, start_pos)?;
                        if df2_cmd.is_some() {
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
                } else {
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

        let rows = Proposals { top_vals: &self.top_vals_host, top_ids: &self.top_ids_host, sel_h: &self.sel_h_host };
        Ok((secs, self.walk(rows, anchor_tok, out_block, out_probs)))
    }

    /// The best chain through one block's proposals into `out_block`, after the anchor, and the probability of each of
    /// its tokens. Returns the smallest reranked top-two gap in the first four proposals.
    pub(crate) fn walk(
        &self,
        rows: Proposals<'_>,
        anchor_tok: u32,
        out_block: &mut Vec<u32>,
        mut out_probs: Option<&mut Vec<f32>>,
    ) -> f32 {
        let bs = self.cfg.block_size;
        let steps = bs - 1;
        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k;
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
        let mut q_mat = vec![0.0f32; rank];
        // One dimension of every candidate's query a row: all dot products with a successor then advance together, each
        // in the order of a plain loop and so to the same bits.
        let mut q_by_dim = vec![[0.0f32; MAX_TK]; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut dp = [[f32::NEG_INFINITY; MAX_TK]; MAX_STEPS];
        let mut back = [[0u8; MAX_TK]; MAX_STEPS];
        let mut trans_best = [[f32::NEG_INFINITY; MAX_TK]; MAX_STEPS];

        if eff_steps > 0 && eff_tk > 0 {
            // Step 0: exact transition from committed `anchor_tok` -> `cand[0, k]`
            self.pred_book.decode_row(anchor_tok, &mut pred_vec);
            let h0 = &rows.sel_h[rank..2 * rank];
            for r in 0..rank {
                q_mat[r] = pred_vec[r] * h0[r];
            }
            for k in 0..eff_tk {
                let cand = rows.top_ids[k];
                let unary = rows.top_vals[k];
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
                let h_row = &rows.sel_h[(1 + step) * rank..(2 + step) * rank];
                for p in 0..eff_tk {
                    let p_tok = rows.top_ids[(step - 1) * top_k + p];
                    self.pred_book.decode_row(p_tok, &mut pred_vec);
                    for r in 0..rank {
                        q_by_dim[r][p] = pred_vec[r] * h_row[r];
                    }
                }
                for k in 0..eff_tk {
                    let cand = rows.top_ids[step * top_k + k];
                    let unary = rows.top_vals[step * top_k + k];
                    self.succ_book.decode_row(cand, &mut succ_vec);
                    let mut dots = [0.0f32; MAX_TK];
                    for (q, &s) in q_by_dim.iter().zip(&succ_vec) {
                        for (dot, &q) in dots.iter_mut().zip(q) {
                            *dot += q * s;
                        }
                    }
                    let mut best_prev_total = f32::NEG_INFINITY;
                    let mut best_p = 0u8;
                    for p in 0..eff_tk {
                        let tot = dp[step - 1][p] + unary + dots[p];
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
                let win_tok = rows.top_ids[step * top_k + win_k];
                out_block.push(win_tok);

                // Compute conditional step margin & softmax probability given `prev_tok` along the Viterbi path
                self.pred_book.decode_row(prev_tok, &mut pred_vec);
                let h_row = &rows.sel_h[(1 + step) * rank..(2 + step) * rank];
                let q_row = &mut q_mat[..rank];
                for r in 0..rank {
                    q_row[r] = pred_vec[r] * h_row[r];
                }
                let mut step_scores = [0.0f32; MAX_TK];
                let mut s_best = f32::NEG_INFINITY;
                let mut s_second = f32::NEG_INFINITY;
                for k in 0..eff_tk {
                    let cand = rows.top_ids[step * top_k + k];
                    let unary = rows.top_vals[step * top_k + k];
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
            return margin;
        }
        0.0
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
    /// draft candidate agreement (`0 = Top`, `1 = Candidate`, `2 = Absent`, `3 = Unknown`, e.g.
    /// past DFlash-2's 7 proposal depths). Delegates to [`LookupAcceptance::PRIOR`].
    #[inline]
    fn lookup_prior_rate(match_len: usize, depth: usize, agreement: usize) -> f32 {
        let lb = LookupAcceptance::length_bucket(match_len);
        let db = LookupAcceptance::depth_bucket(depth);
        LookupAcceptance::PRIOR[lb][db][agreement.min(3)]
    }

    #[inline]
    fn lookup_rate(
        lookup_acc: Option<&LookupAcceptance>,
        sampled: bool,
        match_len: usize,
        depth: usize,
        agree: LookupAgreement,
    ) -> f32 {
        match lookup_acc {
            Some(la) => la.rate(sampled, match_len, depth, agree),
            None => Self::lookup_prior_rate(match_len, depth, agree as usize),
        }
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
        policy: &DraftPolicy,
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
            policy,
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
        policy: &DraftPolicy,
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        out_tree: &mut Df2DraftTree,
    ) -> Result<f64> {
        self.propose_tree_with_commit_stoch(
            gpu,
            anchor_tok,
            anchor_emb_f32,
            ctx_pos,
            pre_commit,
            max_drafts,
            policy,
            verify_all,
            allow_tree,
            burst_alt,
            None,
            out_tree,
        )
    }

    /// Submit single-lane `[optional state commit + tap commit + DFlash-2 propose]` asynchronously without blocking
    /// the CPU thread, returning a [`PendingDf2Draft`] handle.
    ///
    /// Callers can overlap CPU post-verify work (SSE emission, BurstEdit updates, `policy.stepped`, PLE prefetch)
    /// behind GPU `commit + draft`, then complete the readback + Markov tree build via [`Self::finish_propose_tree`].
    /// Do NOT mutate the shortlist (`observe_tokens`) or submit another DFlash-2 command before finishing/draining.
    pub fn submit_propose_with_commit_async(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        anchor_emb_f32: &[f32],
        ctx_pos: u32,
        pre_commit: Option<(Option<&RecordedCmd>, usize, u32)>,
    ) -> Result<PendingDf2Draft> {
        gpu.write_buf(self.anchor_buf(), bytemuck::cast_slice(anchor_emb_f32))?;
        let frame = [ctx_pos, anchor_tok, 0, 0];
        gpu.write_buf(&self.keep[self.i_propose_frame], bytemuck::cast_slice(&frame))?;

        let mut sync_secs = 0.0f64;
        let ticket = if let Some((state_cmd, n_kept, start_pos)) = pre_commit {
            #[cfg(target_os = "macos")]
            {
                if n_kept > 0 && n_kept < self.cmd_propose_commit.len() {
                    if let Some(ref cmd_pc) = self.cmd_propose_commit[n_kept] {
                        let cframe = [start_pos, n_kept as u32, 0, 0];
                        gpu.write_buf(&self.keep[self.i_commit_frame], bytemuck::cast_slice(&cframe))?;
                        match state_cmd {
                            Some(sc) => gpu.submit_recorded_pair_async(sc, cmd_pc)?,
                            None => gpu.submit_recorded_async(cmd_pc)?,
                        }
                    } else {
                        let df2_cmd = self.prepare_commit_staged_taps(gpu, n_kept, start_pos)?;
                        if let Some(dc) = df2_cmd {
                            let mut runs = Vec::with_capacity(3);
                            if let Some(sc) = state_cmd {
                                runs.push(vk::Run::whole(sc));
                            }
                            runs.push(vk::Run::whole(dc));
                            runs.push(vk::Run::whole(&self.cmd_propose));
                            gpu.submit_runs_async(&runs)?
                        } else {
                            if let Some(sc) = state_cmd {
                                sync_secs += gpu.submit_recorded(sc)?;
                            }
                            sync_secs += self.commit_staged_taps(gpu, n_kept, start_pos)?;
                            gpu.submit_recorded_async(&self.cmd_propose)?
                        }
                    }
                } else {
                    let df2_cmd = self.prepare_commit_staged_taps(gpu, n_kept, start_pos)?;
                    if df2_cmd.is_some() || n_kept == 0 {
                        let mut runs = Vec::with_capacity(3);
                        if let Some(sc) = state_cmd {
                            runs.push(vk::Run::whole(sc));
                        }
                        if let Some(dc) = df2_cmd {
                            runs.push(vk::Run::whole(dc));
                        }
                        runs.push(vk::Run::whole(&self.cmd_propose));
                        gpu.submit_runs_async(&runs)?
                    } else {
                        if let Some(sc) = state_cmd {
                            sync_secs += gpu.submit_recorded(sc)?;
                        }
                        sync_secs += self.commit_staged_taps(gpu, n_kept, start_pos)?;
                        gpu.submit_recorded_async(&self.cmd_propose)?
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                if let Some(sc) = state_cmd {
                    sync_secs += gpu.submit_recorded(sc)?;
                }
                sync_secs += self.commit_staged_taps(gpu, n_kept, start_pos)?;
                // SAFETY: `self.cmd_propose` and all buffers in `self.keep` live until `finish_propose_tree`/`drain_pending_draft`.
                unsafe { gpu.submit_recorded_async(&self.cmd_propose)? }
            }
        } else {
            #[cfg(target_os = "macos")]
            {
                gpu.submit_recorded_async(&self.cmd_propose)?
            }
            #[cfg(not(target_os = "macos"))]
            {
                // SAFETY: `self.cmd_propose` and all buffers in `self.keep` live until `finish_propose_tree`/`drain_pending_draft`.
                unsafe { gpu.submit_recorded_async(&self.cmd_propose)? }
            }
        };

        Ok(PendingDf2Draft { ticket, sync_secs, anchor_tok })
    }

    /// Wait for an in-flight [`PendingDf2Draft`] without building a tree (for early exit / burst override).
    pub fn drain_pending_draft(&self, gpu: &Gpu, pending: PendingDf2Draft) -> Result<f64> {
        Ok(pending.sync_secs + gpu.wait_cmd(pending.ticket)?)
    }

    /// Wait for an in-flight [`PendingDf2Draft`], read back Top-16 proposals & selector hidden states, and build
    /// the rooted verification tree into `out_tree`. Returns total GPU seconds.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_propose_tree(
        &mut self,
        gpu: &Gpu,
        pending: PendingDf2Draft,
        max_drafts: usize,
        policy: &DraftPolicy,
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        stoch: Option<(&SampleCfg, &mut Rng)>,
        out_tree: &mut Df2DraftTree,
    ) -> Result<f64> {
        self.finish_propose_tree_with_lookup(
            gpu, pending, max_drafts, policy, verify_all, allow_tree, burst_alt, None, false, stoch, out_tree,
        )
    }

    /// Like [`finish_propose_tree`], using an online [`LookupAcceptance`] table for prompt-lookup branches.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_propose_tree_with_lookup(
        &mut self,
        gpu: &Gpu,
        pending: PendingDf2Draft,
        max_drafts: usize,
        policy: &DraftPolicy,
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        lookup_acc: Option<&LookupAcceptance>,
        lookup_sampled: bool,
        stoch: Option<(&SampleCfg, &mut Rng)>,
        out_tree: &mut Df2DraftTree,
    ) -> Result<f64> {
        let secs = pending.sync_secs + gpu.wait_cmd(pending.ticket)?;
        let steps = self.cfg.block_size.saturating_sub(1).min(7);
        let max_k = if steps == 0 {
            0
        } else if allow_tree {
            max_drafts.min(15)
        } else {
            max_drafts.min(steps)
        };
        out_tree.clear_with_root(pending.anchor_tok);
        if max_k == 0 {
            return Ok(secs);
        }

        gpu.read_buf(&self.keep[self.i_top_vals], bytemuck::cast_slice_mut(&mut self.top_vals_host))?;
        gpu.read_buf(&self.keep[self.i_top_ids], bytemuck::cast_slice_mut(&mut self.top_ids_host))?;
        gpu.read_buf(&self.keep[self.i_sel_h_out], bytemuck::cast_slice_mut(&mut self.sel_h_host))?;

        let mut lin_block = Vec::with_capacity(self.cfg.block_size);
        let mut lin_probs = Vec::with_capacity(self.cfg.block_size);
        let rows = Proposals { top_vals: &self.top_vals_host, top_ids: &self.top_ids_host, sel_h: &self.sel_h_host };
        self.walk(rows, pending.anchor_tok, &mut lin_block, Some(&mut lin_probs));
        self.grow_tree_with_stoch(
            rows,
            &lin_block,
            &lin_probs,
            max_k,
            policy,
            verify_all,
            allow_tree,
            burst_alt,
            lookup_acc,
            lookup_sampled,
            stoch,
            out_tree,
        );
        Ok(secs)
    }

    /// Like [`propose_tree_with_commit`], optionally building a stochastic without-replacement tree
    /// with per-node proposal distributions `q(· | u)` for exact multi-child tree rejection sampling
    /// when `stoch` is `Some((cfg, draft_rng))` with `cfg.temp > 0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_with_commit_stoch(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        anchor_emb_f32: &[f32],
        ctx_pos: u32,
        pre_commit: Option<(Option<&RecordedCmd>, usize, u32)>,
        max_drafts: usize,
        policy: &DraftPolicy,
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        stoch: Option<(&SampleCfg, &mut Rng)>,
        out_tree: &mut Df2DraftTree,
    ) -> Result<f64> {
        self.propose_tree_with_commit_stoch_lookup(
            gpu, anchor_tok, anchor_emb_f32, ctx_pos, pre_commit, max_drafts, policy, verify_all, allow_tree, burst_alt, None, false, stoch, out_tree,
        )
    }

    /// Like [`propose_tree_with_commit_stoch`], using an online [`LookupAcceptance`] table for lookup branches.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_with_commit_stoch_lookup(
        &mut self,
        gpu: &Gpu,
        anchor_tok: u32,
        anchor_emb_f32: &[f32],
        ctx_pos: u32,
        pre_commit: Option<(Option<&RecordedCmd>, usize, u32)>,
        max_drafts: usize,
        policy: &DraftPolicy,
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        lookup_acc: Option<&LookupAcceptance>,
        lookup_sampled: bool,
        stoch: Option<(&SampleCfg, &mut Rng)>,
        out_tree: &mut Df2DraftTree,
    ) -> Result<f64> {
        let steps = self.cfg.block_size.saturating_sub(1).min(7);
        let max_k = if steps == 0 {
            0
        } else if allow_tree {
            max_drafts.min(15)
        } else {
            max_drafts.min(steps)
        };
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
        let rows = Proposals { top_vals: &self.top_vals_host, top_ids: &self.top_ids_host, sel_h: &self.sel_h_host };
        self.grow_tree_with_stoch(
            rows,
            &lin_block,
            &lin_probs,
            max_k,
            policy,
            verify_all,
            allow_tree,
            burst_alt,
            lookup_acc,
            lookup_sampled,
            stoch,
            out_tree,
        );
        Ok(secs)
    }

    /// Compute the filtered, normalized drafter proposal distribution `q(· | p_tok)` at proposal depth `d`
    /// using `T_draft = sample_cfg.temp` and `top_k` / `min_p` / `top_p` matching the target sampler.
    fn node_proposal(
        &self,
        rows: Proposals<'_>,
        p_tok: u32,
        d: usize,
        sample_cfg: &SampleCfg,
        pred_vec: &mut [f32],
        q_row: &mut [f32],
        succ_vec: &mut [f32],
    ) -> NodeProposal {
        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k;
        let eff_tk = top_k.min(32);
        if eff_tk == 0 || d >= self.cfg.block_size.saturating_sub(1) {
            return NodeProposal::default();
        }
        self.pred_book.decode_row(p_tok, pred_vec);
        let h_row = &rows.sel_h[(1 + d) * rank..(2 + d) * rank];
        for r in 0..rank {
            q_row[r] = pred_vec[r] * h_row[r];
        }
        let mut scored: Vec<(f32, u32)> = Vec::with_capacity(eff_tk);
        for k in 0..eff_tk {
            let cand = rows.top_ids[d * top_k + k];
            let unary = rows.top_vals[d * top_k + k];
            self.succ_book.decode_row(cand, succ_vec);
            let mut dot = 0.0f32;
            for r in 0..rank {
                dot += q_row[r] * succ_vec[r];
            }
            let sc = unary + dot;
            if sc.is_finite() {
                scored.push((sc, cand));
            }
        }
        if scored.is_empty() {
            return NodeProposal::default();
        }
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        // Deduplicate by token id if the top-k buffer ever repeats an id.
        let mut uniq: Vec<(f32, u32)> = Vec::with_capacity(scored.len());
        for (sc, id) in scored {
            if !uniq.iter().any(|&(_, existing)| existing == id) {
                uniq.push((sc, id));
            }
        }
        if sample_cfg.top_k > 0 {
            uniq.truncate((sample_cfg.top_k as usize).max(1));
        }
        let max_sc = f64::from(uniq[0].0);
        let inv_t = 1.0 / f64::from(sample_cfg.temp.max(1e-6));
        let mut w: Vec<f64> = uniq
            .iter()
            .map(|&(sc, _)| ((f64::from(sc) - max_sc) * inv_t).max(-40.0).exp())
            .collect();
        if sample_cfg.min_p > 0.0 {
            let floor = w[0] * f64::from(sample_cfg.min_p);
            let keep = w.iter().take_while(|&&v| v >= floor).count().max(1);
            w.truncate(keep);
            uniq.truncate(keep);
        }
        let mut sum: f64 = w.iter().sum();
        if sample_cfg.top_p < 1.0 && sum > 0.0 {
            let mut cum = 0.0f64;
            let mut keep = w.len();
            for (j, &v) in w.iter().enumerate() {
                cum += v / sum;
                if cum >= f64::from(sample_cfg.top_p) {
                    keep = j + 1;
                    break;
                }
            }
            let keep = keep.min(w.len()).max(1);
            w.truncate(keep);
            uniq.truncate(keep);
            sum = w.iter().sum();
        }
        let ids: Vec<u32> = uniq.into_iter().map(|(_, id)| id).collect();
        let probs: Vec<f32> = if sum > 0.0 {
            w.into_iter().map(|v| (v / sum) as f32).collect()
        } else {
            let mut p = vec![0.0f32; ids.len()];
            if !p.is_empty() {
                p[0] = 1.0;
            }
            p
        };
        NodeProposal { ids, probs }
    }

    /// Grow `out_tree` (which holds the root alone): deterministic when `stoch` is `None` or `temp <= 0`,
    /// or stochastic without-replacement with per-node proposal distributions `q(· | u)` when `stoch` is `Some`.
    ///
    /// ZERO-BIAS INVARIANT: `out_tree.cum_probs[1..]` and `out_tree.raw_probs[1..]` are computed strictly
    /// from the deterministic pre-draw proposals `rows` BEFORE any random token `C_j` is drawn, so global
    /// prefix truncation (`policy.width` and multi-lane `share_rows`) is completely independent of every
    /// stochastic draw and introduces zero marginal bias.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grow_tree_with_stoch(
        &self,
        rows: Proposals<'_>,
        lin_block: &[u32],
        lin_probs: &[f32],
        max_k: usize,
        policy: &DraftPolicy,
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        lookup_acc: Option<&LookupAcceptance>,
        lookup_sampled: bool,
        stoch: Option<(&SampleCfg, &mut Rng)>,
        out_tree: &mut Df2DraftTree,
    ) {
        let Some((sample_cfg, draft_rng)) = stoch.filter(|(c, _)| c.temp > 0.0) else {
            self.grow_tree(rows, lin_block, lin_probs, max_k, policy, verify_all, allow_tree, burst_alt, lookup_acc, lookup_sampled, out_tree);
            return;
        };

        let root_tok = out_tree.tokens[0];
        let steps = (self.cfg.block_size - 1).min(7);
        let max_k = if allow_tree { max_k.min(15) } else { max_k.min(steps) };
        if max_k == 0 || lin_block.len() <= 1 {
            return;
        }

        // Step A: Compute draw-independent reach & truncation width strictly BEFORE touching `draft_rng`.
        let mut det_tree = Df2DraftTree::default();
        det_tree.clear_with_root(root_tok);
        self.grow_tree(rows, lin_block, lin_probs, max_k, policy, true, allow_tree, burst_alt, lookup_acc, true, &mut det_tree);
        let det_cum: Vec<f32> = (0..max_k)
            .map(|j| det_tree.cum_probs.get(j + 1).copied().unwrap_or(0.0))
            .collect();
        let det_raw: Vec<f32> = (0..max_k)
            .map(|j| det_tree.raw_probs.get(j + 1).copied().unwrap_or(0.0))
            .collect();
        let target_k = if verify_all {
            max_k
        } else {
            policy.width(&det_tree.cum_probs[1..]).min(max_k)
        };
        if target_k == 0 {
            return;
        }

        let rank = self.cfg.selector_rank;
        let mut pred_vec = vec![0.0f32; rank];
        let mut q_row = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];

        let root_prop = self.node_proposal(rows, root_tok, 0, sample_cfg, &mut pred_vec, &mut q_row, &mut succ_vec);
        out_tree.proposals.push(root_prop);
        out_tree.is_deterministic.push(false);

        // Linear chain path (`!allow_tree || target_k <= 1`): stochastic chain with stored proposals.
        if !allow_tree || target_k <= 1 {
            let mut on_chain = burst_alt.is_some();
            for step in 0..target_k {
                let prop = &out_tree.proposals[step];
                if prop.ids.is_empty() {
                    break;
                }
                let tok = draw_from_probs(&prop.ids, &prop.probs, draft_rng);
                let q_tok = prop.ids.iter().zip(&prop.probs).find(|&(&id, _)| id == tok).map_or(f32::NAN, |(_, &p)| p);
                let node_agree = if on_chain {
                    if burst_alt.is_some_and(|(btoks, _)| btoks.get(step) == Some(&tok)) {
                        Some(if prop.ids.first().copied() == Some(tok) {
                            LookupAgreement::Top
                        } else {
                            LookupAgreement::Candidate
                        })
                    } else {
                        on_chain = false;
                        None
                    }
                } else {
                    None
                };
                out_tree.push_with_meta_lookup(tok, step as u8, det_cum[step], det_raw[step], q_tok, 1.0, node_agree);
                out_tree.is_deterministic.push(false);
                let next_prop = if step + 1 < steps {
                    self.node_proposal(rows, tok, step + 1, sample_cfg, &mut pred_vec, &mut q_row, &mut succ_vec)
                } else {
                    NodeProposal::default()
                };
                out_tree.proposals.push(next_prop);
            }
            return;
        }

        // Best-first sequential without-replacement stochastic tree (+ hybrid deterministic ShadowBurst).
        // At every step `m = 1..=target_k`, the parent and candidate kind are chosen purely from
        // `(rows, burst_alt, already-drawn nodes 0..m-1)` — NEVER inspecting the draw `C_m`!
        struct StochMeta {
            slot_reach: f32,
            n_stoch: usize,
            used: Vec<u32>,
            burst_idx: Option<u8>,
            burst_placed: bool,
        }
        let mut metas = Vec::with_capacity(1 + target_k);
        metas.push(StochMeta {
            slot_reach: 1.0,
            n_stoch: 0,
            used: Vec::new(),
            burst_idx: burst_alt.map(|_| 0u8),
            burst_placed: false,
        });

        for m in 1..=target_k {
            let mut best_gain = 0.0f32;
            let mut best_parent = usize::MAX;
            let mut best_det: Option<(u32, u8, LookupAgreement)> = None;

            for u in 0..out_tree.tokens.len() {
                let d = out_tree.depths[u] as usize;
                if d >= max_k {
                    continue;
                }
                let meta = &metas[u];
                let prop = &out_tree.proposals[u];

                // 1. Optional deterministic ShadowBurst child under `u` (extends up to depth `max_k <= 15`
                //    past DFlash-2's `steps = 7` horizon, using `LookupAgreement::Unknown` when `d >= steps`).
                if !meta.burst_placed {
                    if let (Some(bi), Some((btoks, mlen))) = (meta.burst_idx, burst_alt) {
                        if (bi as usize) < btoks.len() {
                            let bt = btoks[bi as usize];
                            if !meta.used.contains(&bt) {
                                let agree = if d >= steps {
                                    LookupAgreement::Unknown
                                } else if prop.ids.first().copied() == Some(bt) {
                                    LookupAgreement::Top
                                } else if prop.ids.contains(&bt) {
                                    LookupAgreement::Candidate
                                } else {
                                    LookupAgreement::Absent
                                };
                                let rate = Self::lookup_rate(lookup_acc, true, mlen, d, agree);
                                if rate >= 0.03 {
                                    let gain = meta.slot_reach * rate;
                                    if gain > best_gain {
                                        best_gain = gain;
                                        best_parent = u;
                                        best_det = Some((bt, bi + 1, agree));
                                    }
                                }
                            }
                        }
                    }
                }

                // 2. Next stochastic child slot `j = meta.n_stoch` under `u` (only within DFlash-2's `steps` depth).
                if d >= steps {
                    continue;
                }
                let max_fanout = 4usize;
                if meta.n_stoch < max_fanout {
                    let mut rem_mass = 0.0f32;
                    let mut p_max = 0.0f32;
                    for (&id, &p) in prop.ids.iter().zip(&prop.probs) {
                        if p > 0.0 && !meta.used.contains(&id) {
                            rem_mass += p;
                            if p > p_max {
                                p_max = p;
                            }
                        }
                    }
                    if rem_mass > 1e-6 {
                        let depth_fac = (1.0 - 0.06 * d as f32).max(0.35);
                        let step_acc = if meta.n_stoch == 0 {
                            (0.55 + 0.42 * p_max) * depth_fac
                        } else {
                            rem_mass * 0.75f32.powi(meta.n_stoch as i32) * depth_fac
                        };
                        let gain = meta.slot_reach * step_acc;
                        if gain > best_gain {
                            best_gain = gain;
                            best_parent = u;
                            best_det = None;
                        }
                    }
                }
            }

            if best_parent == usize::MAX {
                break;
            }

            let (tok, is_det, burst_next, node_q, node_cap, node_agree) = if let Some((bt, bn, agree)) = best_det {
                metas[best_parent].burst_placed = true;
                (bt, true, Some(bn), f32::NAN, 1.0f32, Some(agree))
            } else {
                let prop = &out_tree.proposals[best_parent];
                let used = &metas[best_parent].used;
                let mut rem_ids = Vec::with_capacity(prop.ids.len());
                let mut rem_probs = Vec::with_capacity(prop.probs.len());
                let mut rem_mass = 0.0f32;
                for (&id, &p) in prop.ids.iter().zip(&prop.probs) {
                    if p > 0.0 && !used.contains(&id) {
                        rem_ids.push(id);
                        rem_probs.push(p);
                        rem_mass += p;
                    }
                }
                if rem_ids.is_empty() {
                    break;
                }
                let drawn = draw_from_probs(&rem_ids, &rem_probs, draft_rng);
                let q_drawn = rem_ids.iter().zip(&rem_probs).find(|&(&id, _)| id == drawn).map_or(f32::NAN, |(_, &p)| p);
                metas[best_parent].n_stoch += 1;
                let (bn, agree) = match (metas[best_parent].burst_idx, burst_alt) {
                    (Some(bi), Some((btoks, _))) if btoks.get(bi as usize) == Some(&drawn) => {
                        metas[best_parent].burst_placed = true;
                        let ag = if prop.ids.first().copied() == Some(drawn) {
                            LookupAgreement::Top
                        } else {
                            LookupAgreement::Candidate
                        };
                        (Some(bi + 1), Some(ag))
                    }
                    _ => (None, None),
                };
                (drawn, false, bn, q_drawn, rem_mass.clamp(0.0, 1.0), agree)
            };

            metas[best_parent].used.push(tok);
            out_tree.push_with_meta_lookup(tok, best_parent as u8, det_cum[m - 1], det_raw[m - 1], node_q, node_cap, node_agree);
            out_tree.is_deterministic.push(is_det);
            let nd = out_tree.depths[m] as usize;
            let next_prop = if nd < steps {
                self.node_proposal(rows, tok, nd, sample_cfg, &mut pred_vec, &mut q_row, &mut succ_vec)
            } else {
                NodeProposal::default()
            };
            out_tree.proposals.push(next_prop);
            metas.push(StochMeta {
                slot_reach: best_gain,
                n_stoch: 0,
                used: Vec::new(),
                burst_idx: burst_next,
                burst_placed: false,
            });
        }
    }

    /// Grow `out_tree`, which holds the root alone, from one block's proposals and the chain `walk` found in them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grow_tree(
        &self,
        rows: Proposals<'_>,
        lin_block: &[u32],
        lin_probs: &[f32],
        max_k: usize,
        policy: &DraftPolicy,
        verify_all: bool,
        allow_tree: bool,
        burst_alt: Option<(&[u32], usize)>,
        lookup_acc: Option<&LookupAcceptance>,
        sampled: bool,
        out_tree: &mut Df2DraftTree,
    ) {
        let df_toks = if lin_block.len() > 1 { &lin_block[1..] } else { &[] };
        if df_toks.is_empty() {
            return;
        }

        if !allow_tree || max_k <= 1 {
            let avail_k = df_toks.len().min(max_k);
            let take = if verify_all || lin_probs.len() < avail_k {
                avail_k
            } else {
                let mut survive = 1.0f32;
                let reach: Vec<f32> = (0..avail_k)
                    .map(|j| {
                        survive *= policy.step_prob(lin_probs[j], j);
                        survive
                    })
                    .collect();
                policy.width(&reach)
            };
            let mut surv = 1.0f32;
            let mut prior_sum = 0.0f32;
            let mut prior_surv = 1.0f32;
            for j in 0..take {
                let p_raw = lin_probs.get(j).copied().unwrap_or(0.5);
                prior_surv *= policy.prior_step_prob(p_raw, j);
                prior_sum += prior_surv;
                surv *= policy.step_prob(p_raw, j);
                out_tree.push_with_meta(df_toks[j], j as u8, surv, prior_surv, p_raw, 1.0);
            }
            out_tree.raw_pred_acc = prior_sum;
            out_tree.is_linear = true;
            return;
        }

        // Best-First Hybrid `DFlash-2 + ShadowBurst` Tree Construction (`<= 16` nodes, depth `<= steps`)
        let steps = (self.cfg.block_size - 1).min(7);
        let max_k = max_k.min(15);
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
            node_raw_q: f32,
            node_cap: f32,
            parent: u8,
            tok: u32,
            on_vit: bool,
            burst_next: Option<u8>,
            lookup_agree: Option<LookupAgreement>,
        }

        let mut node_meta = Vec::with_capacity(1 + max_k);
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
            let p_cal_cum = tree.cum_probs[n_idx];
            let p_meta = metas[n_idx];
            if d >= steps {
                // Past DFlash-2's proposal depth (`steps = 7`), keep extending a live `ShadowBurst`
                // prompt-lookup chain up to `max_k` (15) using the `Unknown` agreement rate.
                if d < max_k {
                    if let (Some(bi), Some((btoks, mlen))) = (p_meta.burst_idx, burst_alt) {
                        if (bi as usize) < btoks.len() {
                            let rate = Self::lookup_rate(lookup_acc, sampled, mlen, d, LookupAgreement::Unknown);
                            if rate >= 0.03 {
                                let cal_cum = p_cal_cum * rate;
                                cands_out.push(Cand {
                                    score: cal_cum.min(p_meta.score - 1e-5),
                                    cal_cum,
                                    raw_cum: p_meta.raw_cum * rate,
                                    node_raw_q: f32::NAN,
                                    node_cap: 1.0,
                                    parent: n_idx as u8,
                                    tok: btoks[bi as usize],
                                    on_vit: false,
                                    burst_next: Some(bi + 1),
                                    lookup_agree: Some(LookupAgreement::Unknown),
                                });
                            }
                        }
                    }
                }
                return;
            }
            let p_tok = tree.tokens[n_idx];

            self.pred_book.decode_row(p_tok, &mut pred_vec);
            let h_row = &rows.sel_h[(1 + d) * rank..(2 + d) * rank];
            for r in 0..rank {
                q_row[r] = pred_vec[r] * h_row[r];
            }
            let mut step_sc = [(f32::NEG_INFINITY, 0u32); 32];
            let mut s_best = f32::NEG_INFINITY;
            for k in 0..eff_tk {
                let cand = rows.top_ids[d * top_k + k];
                let unary = rows.top_vals[d * top_k + k];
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
                        LookupAgreement::Top
                    } else if (0..eff_tk).any(|i| step_sc[i].1 == bt) {
                        LookupAgreement::Candidate
                    } else {
                        LookupAgreement::Absent
                    };
                    let rate = Self::lookup_rate(lookup_acc, sampled, mlen, d, agree);
                    Some((bt, bi + 1, rate, agree))
                }
                _ => None,
            };
            let chain_rate = burst_match.map_or(0.0f32, |(_, _, r, _)| r);
            let mut reserved = chain_rate;
            let mut left = (1.0 - chain_rate).max(0.0);
            let mut prev_own = 1.0f32;
            let mut prev_prior_own = 1.0f32;
            let mut left_prior = (1.0 - chain_rate).max(0.0);
            let mut reserved_prior = chain_rate;
            let mut burst_covered = false;
            let fanout = 4usize.min(eff_tk);
            for &k in &order[..fanout] {
                let cand_tok = step_sc[k].1;
                let p_raw = (exps[k] * inv_sum).clamp(0.0, 1.0);
                let is_vit = p_meta.on_vit && (Some(cand_tok) == vit_tok);
                let joins_chain = burst_match.is_some_and(|(bt, _, _, _)| cand_tok == bt);
                let (b_next, b_agree) = if joins_chain {
                    burst_covered = true;
                    (burst_match.map(|(_, bn, _, _)| bn), burst_match.map(|(_, _, _, ag)| ag))
                } else {
                    (None, None)
                };

                let cap = if joins_chain { left + reserved } else { left };
                let est_cal = policy.step_prob(p_raw, d);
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
                let est_pr = policy.prior_step_prob(p_raw, d);
                let raw_own_pr = if joins_chain { est_pr.max(reserved_prior) } else { est_pr };
                let own_pr = raw_own_pr.min(cap_pr).min(if joins_chain { 1.0 } else { prev_prior_own });
                if joins_chain {
                    left_prior = (cap_pr - own_pr).max(0.0);
                    reserved_prior = 0.0;
                } else {
                    left_prior = (left_prior - own_pr).max(0.0);
                    prev_prior_own = own_pr;
                }

                // Prune very low-probability off-Viterbi noise; let DraftPolicy::width / share_rows decide globally.
                if !is_vit && !joins_chain && own < 0.02 {
                    continue;
                }
                let cal_cum = p_cal_cum * own;
                let raw_cum = p_meta.raw_cum * own_pr;
                let score = cal_cum.min(p_meta.score - 1e-5);
                cands_out.push(Cand {
                    score,
                    cal_cum,
                    raw_cum,
                    node_raw_q: p_raw,
                    node_cap: cap.clamp(0.0, 1.0),
                    parent: n_idx as u8,
                    tok: cand_tok,
                    on_vit: is_vit,
                    burst_next: b_next,
                    lookup_agree: b_agree,
                });
            }
            // Make sure the Viterbi primary child is always considered even if outside top `fanout`
            if p_meta.on_vit {
                if let Some(vt) = vit_tok {
                    if !cands_out.iter().any(|c| c.parent == n_idx as u8 && c.tok == vt) {
                        if let Some(vk) = (0..eff_tk).find(|&k| step_sc[k].1 == vt) {
                            let p_raw = (exps[vk] * inv_sum).clamp(0.0, 1.0);
                            let joins_chain = burst_match.is_some_and(|(bt, _, _, _)| vt == bt);
                            let cap = if joins_chain { left + reserved } else { left };
                            let est_cal = policy.step_prob(p_raw, d);
                            let p_cal = if joins_chain { est_cal.max(reserved) } else { est_cal }.min(cap);
                            let cap_pr = if joins_chain { left_prior + reserved_prior } else { left_prior };
                            let est_pr = policy.prior_step_prob(p_raw, d);
                            let p_pr = if joins_chain { est_pr.max(reserved_prior) } else { est_pr }.min(cap_pr);
                            if p_cal > 0.01 {
                                let (b_next, b_agree) = if joins_chain {
                                    burst_covered = true;
                                    (burst_match.map(|(_, bn, _, _)| bn), burst_match.map(|(_, _, _, ag)| ag))
                                } else {
                                    (None, None)
                                };
                                let cal_cum = p_cal_cum * p_cal;
                                cands_out.push(Cand {
                                    score: cal_cum.min(p_meta.score - 1e-5),
                                    cal_cum,
                                    raw_cum: p_meta.raw_cum * p_pr,
                                    node_raw_q: p_raw,
                                    node_cap: cap.clamp(0.0, 1.0),
                                    parent: n_idx as u8,
                                    tok: vt,
                                    on_vit: true,
                                    burst_next: b_next,
                                    lookup_agree: b_agree,
                                });
                            }
                        }
                    }
                }
            }
            // Inject diverging `ShadowBurst` Prompt-Lookup branch into the same tree!
            if !burst_covered {
                if let Some((bt, bn, rate, agree)) = burst_match {
                    if rate >= 0.03 {
                        let cal_cum = p_cal_cum * rate;
                        cands_out.push(Cand {
                            score: cal_cum.min(p_meta.score - 1e-5),
                            cal_cum,
                            raw_cum: p_meta.raw_cum * rate,
                            node_raw_q: f32::NAN,
                            node_cap: 1.0,
                            parent: n_idx as u8,
                            tok: bt,
                            on_vit: false,
                            burst_next: Some(bn),
                            lookup_agree: Some(agree),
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
            out_tree.push_with_meta_lookup(
                chosen.tok,
                chosen.parent,
                chosen.cal_cum,
                chosen.raw_cum,
                chosen.node_raw_q,
                chosen.node_cap,
                chosen.lookup_agree,
            );
            node_meta.push(NodeMeta {
                score: chosen.score,
                raw_cum: chosen.raw_cum,
                on_vit: chosen.on_vit,
                burst_idx: chosen.burst_next,
            });
            expand_node(new_idx, out_tree, &node_meta, &mut cands);
        }

        let built_k = out_tree.tokens.len() - 1;
        let best_take = if verify_all { built_k } else { policy.width(&out_tree.cum_probs[1..]) };
        out_tree.truncate(1 + best_take);
    }
}

#[cfg(test)]
mod lookup_prior_tests {
    use super::Qwen4DFlash2Gpu;

    #[test]
    fn lookup_prior_rate_supports_unknown_agreement_past_df2_depth() {
        // Past DFlash-2's 7 proposal depths (d >= 7), agreement=3 (Unknown) must return the
        // Splash LookupAcceptance prior rather than clamping to agreement=2 (Absent).
        for &(mlen, want_d8) in &[(3usize, 0.856f32), (6, 0.906), (12, 0.933), (24, 0.955), (48, 0.979), (80, 0.998)] {
            let r_unk = Qwen4DFlash2Gpu::lookup_prior_rate(mlen, 8, 3);
            let r_abs = Qwen4DFlash2Gpu::lookup_prior_rate(mlen, 8, 2);
            assert!((r_unk - want_d8).abs() < 1e-6, "mlen={mlen}: got {r_unk}, want {want_d8}");
            assert!(r_unk > r_abs, "mlen={mlen}: Unknown ({r_unk}) must exceed Absent ({r_abs}) at d=8");
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod df2_nax_probe_tests {
    use super::df2_nax;
    use anyhow::Result;
    use half::f16;
    use quant::Canonical;
    use vk::{Gpu, Item};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f32_sym(&mut self, amp: f32) -> f32 {
            (((self.next() >> 40) as f32 / ((1u32 << 23) as f32)) - 1.0) * amp
        }
    }

    /// Encode FP32 `[M, K]` into canonical sidecar `(codes, params)` and decode exact dequantized FP32 reference.
    fn encode_canonical(canon: Canonical, rows: usize, k: usize, w: &[f32]) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        assert_eq!(w.len(), rows * k);
        assert_eq!(k % 256, 0);
        let blks = k / 256;
        let mut codes = Vec::new();
        let mut params = Vec::new();
        let mut deq = vec![0.0f32; rows * k];
        match canon {
            Canonical::Bf16 => {
                codes.reserve(rows * k * 2);
                for (i, &v) in w.iter().enumerate() {
                    let b = half::bf16::from_f32(v);
                    codes.extend_from_slice(&b.to_bits().to_le_bytes());
                    deq[i] = b.to_f32();
                }
                params.resize(16, 0);
            }
            Canonical::F16 => {
                codes.reserve(rows * k * 2);
                for (i, &v) in w.iter().enumerate() {
                    let h = f16::from_f32(v);
                    codes.extend_from_slice(&h.to_bits().to_le_bytes());
                    deq[i] = h.to_f32();
                }
                params.resize(16, 0);
            }
            Canonical::F32 => {
                codes.extend_from_slice(bytemuck::cast_slice(w));
                deq.copy_from_slice(w);
                params.resize(16, 0);
            }
            Canonical::Q8 => {
                codes.reserve(rows * blks * 256);
                params.reserve(rows * blks * 16);
                for r in 0..rows {
                    for b in 0..blks {
                        for sb in 0..8 {
                            let off = r * k + b * 256 + sb * 32;
                            let amax = w[off..off + 32].iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                            let d = f16::from_f32(amax / 127.0);
                            let df = d.to_f32();
                            params.extend_from_slice(&d.to_bits().to_le_bytes());
                            let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
                            for e in 0..32 {
                                let q = (w[off + e] * inv).round().clamp(-127.0, 127.0) as i8;
                                codes.push(q as u8);
                                deq[off + e] = f32::from(q) * df;
                            }
                        }
                    }
                }
            }
            Canonical::Q4K | Canonical::Q5K | Canonical::Q6K | Canonical::Iq4Xs => {
                let mut ggml_row = Vec::new();
                let mut row_c = Vec::new();
                let mut row_p = Vec::new();
                for r in 0..rows {
                    ggml_row.clear();
                    for b in 0..blks {
                        let off = r * k + b * 256;
                        match canon {
                            Canonical::Q4K => {
                                let d = f16::from_f32(0.02);
                                let dmin = f16::from_f32(0.01);
                                ggml_row.extend_from_slice(&d.to_bits().to_le_bytes());
                                ggml_row.extend_from_slice(&dmin.to_bits().to_le_bytes());
                                let mut sc_b = [0u8; 12];
                                for j in 0..4 {
                                    sc_b[j] = 10 + ((r + b + j) % 20) as u8;
                                    sc_b[4 + j] = 5 + ((r + b + j) % 15) as u8;
                                    sc_b[8 + j] = (12 + ((r + b + j) % 3)) as u8 | (((6 + (j % 4)) as u8) << 4);
                                }
                                ggml_row.extend_from_slice(&sc_b);
                                for i in 0..128 {
                                    let q0 = ((w[off + i].abs() * 10.0) as u8) & 0xF;
                                    let q1 = ((w[off + 128 + i].abs() * 10.0) as u8) & 0xF;
                                    ggml_row.push(q0 | (q1 << 4));
                                }
                            }
                            Canonical::Q5K => {
                                let d = f16::from_f32(0.01);
                                let dmin = f16::from_f32(0.005);
                                ggml_row.extend_from_slice(&d.to_bits().to_le_bytes());
                                ggml_row.extend_from_slice(&dmin.to_bits().to_le_bytes());
                                let mut sc_b = [0u8; 12];
                                for j in 0..4 {
                                    sc_b[j] = 8 + ((r + b + j) % 16) as u8;
                                    sc_b[4 + j] = 4 + ((r + b + j) % 12) as u8;
                                    sc_b[8 + j] = (9 + (j % 4)) as u8 | (((5 + (j % 4)) as u8) << 4);
                                }
                                ggml_row.extend_from_slice(&sc_b);
                                for i in 0..32 { ggml_row.push(((r + b + i * 7) & 0xFF) as u8); }
                                for i in 0..128 { ggml_row.push(((r * 3 + b + i * 11) & 0xFF) as u8); }
                            }
                            Canonical::Q6K => {
                                for i in 0..128 { ggml_row.push(((r * 5 + b + i * 13) & 0xFF) as u8); }
                                for i in 0..64 { ggml_row.push(((r * 3 + b + i * 17) & 0xFF) as u8); }
                                for i in 0..16 { ggml_row.push((((r + b + i) % 25) as i8 - 12) as u8); }
                                ggml_row.extend_from_slice(&f16::from_f32(0.004).to_bits().to_le_bytes());
                            }
                            Canonical::Iq4Xs => {
                                ggml_row.extend_from_slice(&f16::from_f32(0.002).to_bits().to_le_bytes());
                                ggml_row.extend_from_slice(&(((r + b) as u16) & 0xFFFF).to_le_bytes());
                                for i in 0..4 { ggml_row.push(((r * 7 + b + i * 19) & 0xFF) as u8); }
                                for i in 0..128 { ggml_row.push(((r * 11 + b + i * 23) & 0xFF) as u8); }
                            }
                            _ => unreachable!(),
                        }
                    }
                    quant::dequant_row(canon, &ggml_row, &mut deq[r * k..(r + 1) * k]);
                    let blk_bytes = canon.block_bytes() as usize;
                    let segs = quant::segments(canon);
                    row_c.clear();
                    row_p.clear();
                    for blk in ggml_row.chunks_exact(blk_bytes) {
                        for &(stream, off, len) in segs {
                            let s = &blk[off as usize..(off + len) as usize];
                            if stream == quant::STREAM_CODES {
                                row_c.extend_from_slice(s);
                            } else {
                                row_p.extend_from_slice(s);
                            }
                        }
                    }
                    codes.extend_from_slice(&row_c);
                    params.extend_from_slice(&row_p);
                }
            }
            _ => unreachable!(),
        }
        (codes, params, deq)
    }

    #[test]
    fn probe_df2_nax_all_formats_heights_and_tails() -> Result<()> {
        let Ok(gpu) = Gpu::new() else { return Ok(()) };
        if !df2_nax::ok(&gpu) {
            eprintln!("SKIPPING: no M5+ df2_nax GPU");
            return Ok(());
        }
        let mut rng = Rng(0xDF2_0001_2026);
        let k = 512usize;
        let formats = [
            Canonical::Iq4Xs,
            Canonical::Q4K,
            Canonical::Q5K,
            Canonical::Q6K,
            Canonical::Q8,
            Canonical::Bf16,
            Canonical::F16,
            Canonical::F32,
        ];
        let dummy = gpu.alloc(16)?;

        // 1. Test KIND 0 (pipe_mm) across ALL 8 formats, M=50 (non-multiple of 32!), N=7/14/21/28, SPLITS=4/8!
        for &canon in &formats {
            for &(m, n, splits, out_f16) in &[(64usize, 7usize, 8u32, false), (50, 14, 4, true), (50, 21, 8, false), (64, 28, 8, false)] {
                let height = df2_nax::height_for(&gpu, n as u32);
                let w_raw: Vec<f32> = (0..m * k).map(|_| rng.f32_sym(0.5)).collect();
                let (codes, params, w_deq) = encode_canonical(canon, m, k, &w_raw);
                let mut x_f16 = vec![0u16; height as usize * k];
                let mut x_f32 = vec![0.0f32; n * k];
                for i in 0..n * k {
                    let h = f16::from_f32(rng.f32_sym(0.8));
                    x_f16[i] = h.to_bits();
                    x_f32[i] = h.to_f32();
                }

                let b_c = gpu.alloc(codes.len().max(16) as u64)?;
                gpu.write_buf(&b_c, &codes)?;
                let b_p = gpu.alloc(params.len().max(16) as u64)?;
                gpu.write_buf(&b_p, &params)?;
                let b_x = gpu.alloc((x_f16.len() * 2) as u64)?;
                gpu.write_buf(&b_x, bytemuck::cast_slice(&x_f16))?;
                let out_bytes = (n * m * if out_f16 { 2 } else { 4 }) as u64;
                let b_out = gpu.alloc_readback(out_bytes)?;

                let pipe = df2_nax::pipe_mm(&gpu, canon, height, splits, out_f16, &b_c, &b_p, &b_x, &b_out, &dummy)?;
                let pc = df2_nax::PcDf2Nax::new(m as u32, n as u32, k as u32, 0, 0);
                gpu.run_items(&[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), (m as u32).div_ceil(32), 1, 1, false)], 1)?;

                let got: Vec<f32> = if out_f16 {
                    let mut raw = vec![0u16; n * m];
                    gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut raw))?;
                    raw.into_iter().map(|b| f16::from_bits(b).to_f32()).collect()
                } else {
                    let mut raw = vec![0.0f32; n * m];
                    gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut raw))?;
                    raw
                };
                let mut max_err = 0.0f32;
                let mut max_ref = 0.0f32;
                for r in 0..n {
                    for c in 0..m {
                        let mut acc = 0.0f32;
                        for j in 0..k { acc += x_f32[r * k + j] * w_deq[c * k + j]; }
                        let exp_v = if out_f16 { f16::from_f32(acc.clamp(-65504.0, 65504.0)).to_f32() } else { acc };
                        max_err = max_err.max((got[r * m + c] - exp_v).abs());
                        max_ref = max_ref.max(exp_v.abs());
                    }
                }
                let rel = max_err / max_ref.max(1.0);
                if m == 64 && n == 7 {
                    eprintln!("KIND 0 {canon:?} h={height:2} splits={splits} f16={out_f16}: max_err={max_err:.5} max_ref={max_ref:.2} rel={rel:.6}");
                }
                let tol = if out_f16 { 5e-3 } else { 2e-3 };
                assert!(rel < tol, "KIND 0 {canon:?} m={m} n={n} h={height} splits={splits} f16={out_f16}: max_err={max_err} max_ref={max_ref} rel={rel}");
            }
        }

        // 2. Test KIND 1 (pipe_gate_up_swiglu) across ALL 8 formats with M=50, N=7!
        for &canon in &formats {
            let (m, n) = (50usize, 7usize);
            let height = df2_nax::height_for(&gpu, n as u32);
            let wg: Vec<f32> = (0..m * k).map(|_| rng.f32_sym(0.4)).collect();
            let wu: Vec<f32> = (0..m * k).map(|_| rng.f32_sym(0.4)).collect();
            let (gc, gp, gd) = encode_canonical(canon, m, k, &wg);
            let (uc, up, ud) = encode_canonical(canon, m, k, &wu);
            let mut x_f16 = vec![0u16; height as usize * k];
            let mut x_f32 = vec![0.0f32; n * k];
            for i in 0..n * k {
                let h = f16::from_f32(rng.f32_sym(0.5));
                x_f16[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let (b_gc, b_gp) = (gpu.alloc(gc.len().max(16) as u64)?, gpu.alloc(gp.len().max(16) as u64)?);
            let (b_uc, b_up) = (gpu.alloc(uc.len().max(16) as u64)?, gpu.alloc(up.len().max(16) as u64)?);
            gpu.write_buf(&b_gc, &gc)?; gpu.write_buf(&b_gp, &gp)?;
            gpu.write_buf(&b_uc, &uc)?; gpu.write_buf(&b_up, &up)?;
            let b_x = gpu.alloc((x_f16.len() * 2) as u64)?;
            gpu.write_buf(&b_x, bytemuck::cast_slice(&x_f16))?;
            let b_out = gpu.alloc_readback((n * m * 2) as u64)?;
            let pipe = df2_nax::pipe_gate_up_swiglu(&gpu, canon, height, &b_gc, &b_gp, &b_uc, &b_up, &b_x, &b_out, &dummy)?;
            let pc = df2_nax::PcDf2Nax::new(m as u32, n as u32, k as u32, 0, 0);
            gpu.run_items(&[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), (m as u32).div_ceil(32), 1, 1, false)], 1)?;
            let mut raw = vec![0u16; n * m];
            gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut raw))?;
            let mut max_err = 0.0f32;
            let mut max_ref = 0.0f32;
            for r in 0..n {
                for c in 0..m {
                    let mut g_v = 0.0f32;
                    let mut u_v = 0.0f32;
                    for j in 0..k {
                        g_v += x_f32[r * k + j] * gd[c * k + j];
                        u_v += x_f32[r * k + j] * ud[c * k + j];
                    }
                    let exp_v = f16::from_f32(((g_v / (1.0 + (-g_v).exp())) * u_v).clamp(-65504.0, 65504.0)).to_f32();
                    let got_v = f16::from_bits(raw[r * m + c]).to_f32();
                    max_err = max_err.max((got_v - exp_v).abs());
                    max_ref = max_ref.max(exp_v.abs());
                }
            }
            let rel = max_err / max_ref.max(1.0);
            eprintln!("KIND 1 {canon:?} m={m} n={n} h={height}: max_err={max_err:.5} max_ref={max_ref:.2} rel={rel:.6}");
            assert!(rel < 5e-3, "KIND 1 {canon:?}: max_err={max_err} max_ref={max_ref} rel={rel}");
        }

        // 3. Test KIND 2 (pipe_lm_topk) with non-multiple-of-32 vocab=4113, ties across tiles, Q4K/Q6K/BF16!
        for &canon in &[Canonical::Q4K, Canonical::Q6K, Canonical::Bf16] {
            let (vocab, n, n_parts) = (4113usize, 7usize, 32u32);
            let height = df2_nax::height_for(&gpu, n as u32);
            let mut w_raw: Vec<f32> = (0..vocab * k).map(|_| rng.f32_sym(0.15)).collect();
            if canon == Canonical::Bf16 {
                for j in 0..k {
                    w_raw[5 * k + j] = 0.25;
                    w_raw[4100 * k + j] = 0.25;
                }
            }
            let (codes, params, w_deq) = encode_canonical(canon, vocab, k, &w_raw);
            let mut x_f16 = vec![0u16; height as usize * k];
            let mut x_f32 = vec![0.0f32; n * k];
            for r in 0..n {
                for j in 0..k {
                    let h = f16::from_f32(if r == 0 { 0.5 } else { rng.f32_sym(0.8) });
                    x_f16[r * k + j] = h.to_bits();
                    x_f32[r * k + j] = h.to_f32();
                }
            }
            let b_c = gpu.alloc(codes.len().max(16) as u64)?;
            gpu.write_buf(&b_c, &codes)?;
            let b_p = gpu.alloc(params.len().max(16) as u64)?;
            gpu.write_buf(&b_p, &params)?;
            let b_x = gpu.alloc((x_f16.len() * 2) as u64)?;
            gpu.write_buf(&b_x, bytemuck::cast_slice(&x_f16))?;
            let b_pv = gpu.alloc_readback((n * n_parts as usize * 16 * 4) as u64)?;
            let b_pi = gpu.alloc_readback((n * n_parts as usize * 16 * 4) as u64)?;

            let pipe = df2_nax::pipe_lm_topk(&gpu, canon, height, 4, &b_c, &b_p, &b_x, &b_pv, &b_pi, &dummy)?;
            let pc = df2_nax::PcDf2Nax::new(vocab as u32, n as u32, k as u32, n_parts, n as u32);
            gpu.run_items(&[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), n_parts, 1, 1, false)], 1)?;

            let mut pv = vec![0.0f32; n * n_parts as usize * 16];
            let mut pi = vec![0u32; n * n_parts as usize * 16];
            gpu.read_buf(&b_pv, bytemuck::cast_slice_mut(&mut pv))?;
            gpu.read_buf(&b_pi, bytemuck::cast_slice_mut(&mut pi))?;

            for r in 0..n {
                let mut merged: Vec<(u32, f32)> = Vec::new();
                for p in 0..n_parts as usize {
                    for j in 0..16 {
                        let idx = (r * n_parts as usize + p) * 16 + j;
                        if pi[idx] != u32::MAX {
                            assert!(pi[idx] < vocab as u32, "OOB token id {} >= {vocab}", pi[idx]);
                            merged.push((pi[idx], pv[idx]));
                        }
                    }
                }
                merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut ids_only: Vec<u32> = merged.iter().map(|x| x.0).collect();
                ids_only.sort_unstable();
                let before = ids_only.len();
                ids_only.dedup();
                assert_eq!(ids_only.len(), before, "duplicate token IDs across partitions in KIND 2 ({canon:?} r={r})");

                let mut full: Vec<(u32, f32)> = (0..vocab)
                    .map(|c| {
                        let mut acc = 0.0f32;
                        for j in 0..k { acc += x_f32[r * k + j] * w_deq[c * k + j]; }
                        (c as u32, acc)
                    })
                    .collect();
                full.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                assert_eq!(merged[0].0, full[0].0, "KIND 2 top-1 mismatch {canon:?} r={r}: got {:?} want {:?}", merged[0], full[0]);
                assert!((merged[0].1 - full[0].1).abs() < 0.02, "KIND 2 top-1 val diff {canon:?} r={r}");
            }
        }

        // 4. Test KIND 2 (pipe_lm_topk) with NaN activation row: must terminate cleanly (no GPU hang!) and ignore NaN logits.
        {
            let (vocab, n, n_parts) = (128usize, 2usize, 2u32);
            let height = 8u32;
            let w_raw = vec![0.25f32; vocab * k];
            let (codes, params, _) = encode_canonical(Canonical::F16, vocab, k, &w_raw);
            let mut x_f16 = vec![f16::from_f32(0.5).to_bits(); height as usize * k];
            // Row 0 contains NaN -> all 32 lanes of every tile produce NaN!
            x_f16[0] = f16::NAN.to_bits();
            let b_c = gpu.alloc(codes.len() as u64)?; gpu.write_buf(&b_c, &codes)?;
            let b_p = gpu.alloc(params.len() as u64)?; gpu.write_buf(&b_p, &params)?;
            let b_x = gpu.alloc((x_f16.len() * 2) as u64)?; gpu.write_buf(&b_x, bytemuck::cast_slice(&x_f16))?;
            let b_pv = gpu.alloc_readback((n * n_parts as usize * 16 * 4) as u64)?;
            let b_pi = gpu.alloc_readback((n * n_parts as usize * 16 * 4) as u64)?;
            let pipe = df2_nax::pipe_lm_topk(&gpu, Canonical::F16, height, 4, &b_c, &b_p, &b_x, &b_pv, &b_pi, &dummy)?;
            let pc = df2_nax::PcDf2Nax::new(vocab as u32, n as u32, k as u32, n_parts, n as u32);
            gpu.run_items(&[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), n_parts, 1, 1, false)], 1)?;
            let mut pi = vec![0u32; n * n_parts as usize * 16];
            gpu.read_buf(&b_pi, bytemuck::cast_slice_mut(&mut pi))?;
            // Row 0 (all NaN) emits empty sentinel 0xFFFFFFFF; Row 1 (finite) still finds valid IDs!
            assert!(pi[..n_parts as usize * 16].iter().all(|&id| id == u32::MAX), "NaN row should emit sentinel IDs");
            assert!(pi[n_parts as usize * 16..].iter().any(|&id| id < vocab as u32), "finite row 1 should still produce valid top-k");
        }
        Ok(())
    }

    #[test]
    fn probe_df2_nax_ring_split_wrap_and_conv() -> Result<()> {
        let Ok(gpu) = Gpu::new() else { return Ok(()) };
        if !df2_nax::ok(&gpu) {
            eprintln!("SKIPPING: no M5+ df2_nax GPU");
            return Ok(());
        }
        let mut rng = Rng(0xDF2_6780_2026);
        let dummy = gpu.alloc(16)?;

        // Test KIND 6 + KIND 7 ring split-K attention across wrap-around boundaries & causal/noncausal!
        let (nh, nkv, hd, bs, win) = (8usize, 2usize, 128usize, 8usize, 128usize);
        let q_groups = (nkv * ((nh / nkv) / 4)) as u32;
        let q: Vec<f32> = (0..bs * nh * hd).map(|_| rng.f32_sym(0.5)).collect();
        let k_ring_f16: Vec<u16> = (0..win * nkv * hd).map(|_| f16::from_f32(rng.f32_sym(0.5)).to_bits()).collect();
        let v_ring_f16: Vec<u16> = (0..win * nkv * hd).map(|_| f16::from_f32(rng.f32_sym(0.5)).to_bits()).collect();
        let noise_f16: Vec<u16> = (0..2 * bs * nkv * hd).map(|_| f16::from_f32(rng.f32_sym(0.5)).to_bits()).collect();

        let b_q = gpu.alloc((q.len() * 4) as u64)?; gpu.write_buf(&b_q, bytemuck::cast_slice(&q))?;
        let b_kr = gpu.alloc((k_ring_f16.len() * 2) as u64)?; gpu.write_buf(&b_kr, bytemuck::cast_slice(&k_ring_f16))?;
        let b_vr = gpu.alloc((v_ring_f16.len() * 2) as u64)?; gpu.write_buf(&b_vr, bytemuck::cast_slice(&v_ring_f16))?;
        let b_ns = gpu.alloc((noise_f16.len() * 2) as u64)?; gpu.write_buf(&b_ns, bytemuck::cast_slice(&noise_f16))?;
        let b_fr = gpu.alloc(16)?;
        let b_out = gpu.alloc_readback((bs * nh * hd * 2) as u64)?;

        for &splits in &[1u32, 4, 8] {
            let b_part = gpu.alloc((df2_nax::ring_partial_floats(nh, nkv, splits) * 4) as u64)?;
            let p_sp = df2_nax::pipe_ring_split(&gpu, &b_q, &b_kr, &b_vr, &b_ns, &b_part, &b_fr, &dummy)?;
            let p_rd = df2_nax::pipe_ring_reduce(&gpu, &b_part, &b_out, &dummy)?;
            for &noncausal in &[false, true] {
                for &ctx_len in &[0usize, 1, 7, 63, 64, 65, 127, 128, 129, 191, 192, 193, 300] {
                    gpu.write_buf(&b_fr, bytemuck::cast_slice(&[ctx_len as u32, 0, 0, 0]))?;
                    let pc = df2_nax::PcDf2Nax {
                        m: nh as u32, n: nkv as u32, k: win as u32, a3: bs as u32, a4: splits,
                        f0: if noncausal { 1.0 } else { 0.0 }, f1: 0.0,
                    };
                    gpu.run_items(&[
                        Item::Dispatch3(&p_sp, bytemuck::bytes_of(&pc), q_groups, splits, 1, false),
                        Item::Dispatch3(&p_rd, bytemuck::bytes_of(&pc), q_groups, 1, 1, true),
                    ], 1)?;
                    let mut raw = vec![0u16; bs * nh * hd];
                    gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut raw))?;

                    let scale = 1.0f32 / (hd as f32).sqrt();
                    let mut max_err = 0.0f32;
                    for r in 0..bs {
                        let q_pos = ctx_len + r;
                        let win_lo = (q_pos + 1).saturating_sub(win);
                        for qh in 0..nh {
                            let kh = qh / (nh / nkv);
                            let qv = &q[(r * nh + qh) * hd..][..hd];
                            let mut scores = Vec::new();
                            let mut vals: Vec<Vec<f32>> = Vec::new();
                            for p in win_lo..ctx_len {
                                let sl = p % win;
                                let off = (sl * nkv + kh) * hd;
                                let s: f32 = (0..hd).map(|d| qv[d] * f16::from_bits(k_ring_f16[off + d]).to_f32()).sum::<f32>() * scale;
                                scores.push(s);
                                vals.push((0..hd).map(|d| f16::from_bits(v_ring_f16[off + d]).to_f32()).collect());
                            }
                            let vis = if noncausal { bs } else { r + 1 };
                            for j in 0..vis {
                                let off = (j * nkv + kh) * hd;
                                let s: f32 = (0..hd).map(|d| qv[d] * f16::from_bits(noise_f16[off + d]).to_f32()).sum::<f32>() * scale;
                                scores.push(s);
                                let voff = bs * nkv * hd + off;
                                vals.push((0..hd).map(|d| f16::from_bits(noise_f16[voff + d]).to_f32()).collect());
                            }
                            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                            let inv = 1.0 / exps.iter().sum::<f32>();
                            for d in 0..hd {
                                let want: f32 = exps.iter().zip(&vals).map(|(&e, v)| e * inv * v[d]).sum();
                                let got = f16::from_bits(raw[(r * nh + qh) * hd + d]).to_f32();
                                max_err = max_err.max((got - want).abs());
                            }
                        }
                    }
                    assert!(max_err < 3e-3, "KIND 6/7 ring split={splits} noncausal={noncausal} ctx={ctx_len}: max_err={max_err}");
                }
            }
        }

        // Test KIND 8 (pipe_conv side 0 & side 1) on multi-lane (3 lanes x bs=8)
        let (h, n_lanes) = (256usize, 3usize);
        let nr = n_lanes * bs;
        let ng = h / 16;
        let conv_base: Vec<f32> = (0..4 * h).map(|_| rng.f32_sym(0.5)).collect();
        let dyn_k: Vec<f32> = (0..nr * 4 * ng).map(|_| rng.f32_sym(0.5)).collect();
        let x0_f16: Vec<u16> = (0..nr * h).map(|_| f16::from_f32(rng.f32_sym(1.0)).to_bits()).collect();
        let x1_f32: Vec<f32> = (0..nr * h).map(|_| rng.f32_sym(1.0)).collect();
        let res_init: Vec<f32> = (0..nr * h).map(|_| rng.f32_sym(1.0)).collect();
        let norm_w: Vec<f32> = (0..h).map(|_| 1.0 + rng.f32_sym(0.3)).collect();

        let b_cb = gpu.alloc((conv_base.len() * 4) as u64)?; gpu.write_buf(&b_cb, bytemuck::cast_slice(&conv_base))?;
        let b_dk = gpu.alloc((dyn_k.len() * 4) as u64)?; gpu.write_buf(&b_dk, bytemuck::cast_slice(&dyn_k))?;
        let b_x0 = gpu.alloc((x0_f16.len() * 2) as u64)?; gpu.write_buf(&b_x0, bytemuck::cast_slice(&x0_f16))?;
        let b_x1 = gpu.alloc((x1_f32.len() * 4) as u64)?; gpu.write_buf(&b_x1, bytemuck::cast_slice(&x1_f32))?;
        let b_res = gpu.alloc_readback((res_init.len() * 4) as u64)?; gpu.write_buf(&b_res, bytemuck::cast_slice(&res_init))?;
        let b_nw = gpu.alloc((norm_w.len() * 4) as u64)?; gpu.write_buf(&b_nw, bytemuck::cast_slice(&norm_w))?;
        let b_o0 = gpu.alloc_readback((nr * h * 2) as u64)?;
        let b_o1 = gpu.alloc_readback((nr * h * 2) as u64)?;

        let p_c0 = df2_nax::pipe_conv(&gpu, 0, &b_x0, &b_cb, &b_dk, &b_res, &dummy, &b_o0, &dummy)?;
        let p_c1 = df2_nax::pipe_conv(&gpu, 1, &b_x1, &b_cb, &b_dk, &b_res, &b_nw, &b_o1, &dummy)?;
        let pc_c = df2_nax::PcDf2Nax { m: h as u32, n: nr as u32, k: bs as u32, a3: 16, a4: 0, f0: 1e-6, f1: 0.0 };
        gpu.run_items(&[
            Item::Dispatch3(&p_c0, bytemuck::bytes_of(&pc_c), nr as u32, 1, 1, false),
            Item::Dispatch3(&p_c1, bytemuck::bytes_of(&pc_c), nr as u32, 1, 1, true),
        ], 1)?;

        let mut o0 = vec![0u16; nr * h]; gpu.read_buf(&b_o0, bytemuck::cast_slice_mut(&mut o0))?;
        let mut o1 = vec![0u16; nr * h]; gpu.read_buf(&b_o1, bytemuck::cast_slice_mut(&mut o1))?;
        let mut res_got = vec![0.0f32; nr * h]; gpu.read_buf(&b_res, bytemuck::cast_slice_mut(&mut res_got))?;
        for tok in 0..nr {
            let til = tok % bs;
            let mut want_res = vec![0.0f32; h];
            let mut ss = 0.0f32;
            for c in 0..h {
                let grp = c / 16;
                let mut v0 = f16::from_bits(x0_f16[tok * h + c]).to_f32() * (conv_base[c] + dyn_k[tok * 4 * ng + grp]);
                if til > 0 { v0 += f16::from_bits(x0_f16[(tok - 1) * h + c]).to_f32() * (conv_base[h + c] + dyn_k[tok * 4 * ng + ng + grp]); }
                assert!((f16::from_bits(o0[tok * h + c]).to_f32() - f16::from_f32(v0).to_f32()).abs() < 2e-3, "conv side=0 tok={tok} c={c}");

                let mut v1 = x1_f32[tok * h + c] * (conv_base[2 * h + c] + dyn_k[tok * 4 * ng + 2 * ng + grp]);
                if til > 0 { v1 += x1_f32[(tok - 1) * h + c] * (conv_base[3 * h + c] + dyn_k[tok * 4 * ng + 3 * ng + grp]); }
                let rv = v1 + res_init[tok * h + c];
                want_res[c] = rv;
                ss += rv * rv;
                assert!((res_got[tok * h + c] - rv).abs() < 1e-4, "conv side=1 res tok={tok} c={c}");
            }
            let rrms = 1.0 / (ss / h as f32 + 1e-6).sqrt();
            for c in 0..h {
                let want_o1 = f16::from_f32(want_res[c] * rrms * norm_w[c]).to_f32();
                assert!((f16::from_bits(o1[tok * h + c]).to_f32() - want_o1).abs() < 2e-3, "conv side=1 out tok={tok} c={c}");
            }
        }
        Ok(())
    }
}
