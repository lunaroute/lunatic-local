//! RecursiveSI Flint (`flint`, 39.8B / 2.5B active MoE) Vulkan compute engine for Intel Arc B390.
//!
//! Features:
//! - Bandwidth-saturated NVFP4 dp4a decode (`gemv_nvfp4_id` with fused `.scale` & routing weights),
//!   fused residual+RMSNorm+quant and MoE+ShExp+residual+norm ops (~600 static dispatches/tok)
//! - Split-K GQA-8 XMX decode attention (`hd=128`, learned `attn_sinks`, compact SWA-513 ring + global NoPE)
//! - XMX Cooperative Matrix (`8x16x16` SIMD16) batched prefill (`PF_CHUNK = 2048` / `1024` at 128K)
//!   with native NVFP4 dense & grouped MoE GEMMs + SWA-513/NoPE Causal FA2 with learned sinks
//! - Auto `Q8_0` KV cache (`14.9 KiB/tok` global + `18.6 MiB` fixed SWA-513 ring -> fits 128K on 32 GB UMA)
//! - GPU-resident multi-turn prefix cache (~0.2 ms SWA-513 ring save/restore, zero global KV copy).

use crate::flint::{read_expert_scales, read_weight_scale_scalar, FlintConfig};
use crate::sample::{sample_penalized, PresencePenalty, Rng, SampleCfg};
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::flint::*;
use kernels::inkling::*;
use kernels::qwen4::*;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

fn fl_kv_snapshot_ident(path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(path).ok();
    let name = path.file_name().map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [prefix_cache::fnv1a64(name), md.as_ref().map_or(0, |m| m.len()), mtime]
}

const PF_MAX_SEGS: usize = 256;

struct FlStep(usize, Vec<u8>, u32, u32, bool);

use crate::suffix::SuffixDrafter;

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

fn upload_u32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[u32]) -> Result<usize> {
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

fn upload_sidecar_tensor(
    gpu: &Gpu,
    sc: &Sidecar,
    keep: &mut Vec<Buf>,
    i_dummy: usize,
    name: &str,
) -> Result<(usize, usize, Canonical, Vec<u64>)> {
    let e = sc.tensor(name).with_context(|| format!("no tensor {name} in sidecar"))?;
    let cb = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
    keep.push(cb);
    let ci = keep.len() - 1;

    let pi = if e.params_len > 0 {
        let pb = kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?;
        keep.push(pb);
        keep.len() - 1
    } else {
        i_dummy
    };

    sc.advise_dontneed(e);
    Ok((ci, pi, e.canonical, e.dims.clone()))
}

struct FlDenseW {
    ci: usize,
    pi: usize,
    i_ws: usize, // 1-element f32 weight scale buffer
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl FlDenseW {
    fn upload(gpu: &Gpu, g: &Gguf, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims.get(1).copied().unwrap_or(1) as u32;
        let scale = read_weight_scale_scalar(g, name)?;
        let i_ws = upload_f32(keep, gpu, &[scale])?;
        Ok(Self { ci, pi, i_ws, canon, k, rows })
    }

    fn upload_f32_as_f16(gpu: &Gpu, g: &Gguf, keep: &mut Vec<Buf>, i_dummy: usize, name: &str) -> Result<Self> {
        let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
        let k = t.dims[0] as u32;
        let rows = t.dims.get(1).copied().unwrap_or(1) as u32;
        let vals = dequant_gguf_f32(g, name)?;
        let f16v: Vec<u16> = vals.into_iter().map(|v| half::f16::from_f32(v).to_bits()).collect();
        let bytes: &[u8] = bytemuck::cast_slice(&f16v);
        let cb = gpu.alloc((bytes.len() as u64).next_multiple_of(4).max(4))?;
        gpu.write_buf(&cb, bytes)?;
        keep.push(cb);
        let i_ws = upload_f32(keep, gpu, &[1.0])?;
        Ok(Self { ci: keep.len() - 2, pi: i_dummy, i_ws, canon: Canonical::F16, k, rows })
    }

    /// Decode GEMV (`M = 1`): NVFP4 via `gemv_nvfp4_id` (slot=0, eid=0), Q8/KQ/F16/BF16/F32/id_misc covering all 23 canonical formats.
    #[allow(clippy::too_many_arguments)]
    fn pipe_decode(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        x_f32: usize,
        q8: usize,
        sa: usize,
        out: usize,
        i_zero_id: usize,
        i_one_f32: usize,
        i_dummy: usize,
        i_tab: usize,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        match self.canon {
            Canonical::Nvfp4 => {
                // Zero-SLM/zero-barrier SWAR wins for K<=2048; 256-entry pair_tab wins for K>=4096.
                // TWO_ROWS=1 doubles MLP and halves activation loads on AMD RDNA 3.5!
                let use_swar = self.k <= 2048;
                let two_rows = gpu.coopmat.f16_m == 16 && self.rows >= 65536;
                let p = pipe_nvfp4_id_m_opt(
                    gpu,
                    1,
                    use_swar,
                    two_rows,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[i_zero_id],
                    &keep[self.i_ws],
                    &keep[i_one_f32],
                    &keep[out],
                )?;
                let pc = PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: 0,
                    sa_stride: 0,
                    apply_rw: 0,
                };
                let rows_per_wg = if two_rows { 16 } else { 8 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(rows_per_wg), 1))
            }
            Canonical::Q8 => {
                let one_row = self.rows <= 512 && self.k >= 2048;
                let p = pipe_q8_m_opt(gpu, 1, one_row, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                #[cfg(target_os = "macos")]
                if self.canon == Canonical::Q4K && matches!(self.k, 1024 | 2048 | 4096) {
                    let (p, gx) = pipe_flint_q4k(gpu, &pc, [
                        &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out],
                    ])?;
                    return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1));
                }
                let p = pipe_kq_contig_m(gpu, self.canon, 1, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::F16 | Canonical::Bf16 if x_f32 != i_dummy => {
                let d = &keep[i_dummy];
                let one_row = self.rows <= 256 && self.k >= 1024;
                let is_f16 = u32::from(self.canon == Canonical::F16);
                let p = pipe_q4_op(gpu, Q4_OP_GEMV_BF16, 1, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let push = q4_op_push(Q4_OP_GEMV_BF16, self.rows, self.k, one_row as u32, is_f16, 0, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            Canonical::F32 if x_f32 != i_dummy => {
                let d = &keep[i_dummy];
                let p = pipe_ink_op_m(gpu, OP_GEMV_F32, 1, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let one_row = self.rows <= 128;
                let push = ink_op_push(OP_GEMV_F32, self.rows, self.k, 0, one_row as u32, self.k, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            other if canonical_misc_fmt(other).is_some() || other == Canonical::F32 => {
                let fmt = canonical_misc_fmt(other).unwrap_or(MISC_F32);
                let nb = if matches!(other, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                    self.k / 32
                } else {
                    self.k / other.block_elems() as u32
                };
                let p = pipe_id_misc_m_tab(
                    gpu,
                    fmt,
                    1,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[i_zero_id],
                    &keep[i_one_f32],
                    &keep[out],
                    &keep[i_tab],
                )?;
                let pc = PcIdMisc {
                    n_rows: self.rows,
                    n_blocks: nb,
                    act_stride_u32: 0,
                    sa_stride: 0,
                    apply_rw: 0,
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            other => bail!("FlDenseW::pipe_decode unsupported quant {other:?}"),
        }
    }

    fn mm_fmt(&self) -> Result<u32> {
        Ok(canonical_mm_fmt(self.canon))
    }
}

struct FlExpsW {
    ci: usize,
    pi: usize,
    i_ws: usize, // [n_expert] f32 scales
    canon: Canonical,
    k: u32,
    rows: u32,
}

impl FlExpsW {
    fn upload(gpu: &Gpu, g: &Gguf, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str, n_exp: usize) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims[1] as u32;
        let scales = read_expert_scales(g, name, n_exp)?;
        let i_ws = upload_f32(keep, gpu, &scales)?;
        if canon == Canonical::F32 {
            // Convert rare F32 MoE experts to BF16 so both decode `gemv_id_misc` and prefill `qwen4_moe_mm` work natively!
            let e = sc.tensor(name).with_context(|| format!("missing sidecar tensor {name}"))?;
            let raw = sc.codes(e);
            let mut bf = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                let bits = ((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) as u16;
                bf.extend_from_slice(&bits.to_le_bytes());
            }
            let b = gpu.alloc(bf.len().max(4) as u64)?;
            gpu.write_buf(&b, &bf)?;
            keep[ci] = b;
            return Ok(Self { ci, pi: i_dummy, i_ws, canon: Canonical::Bf16, k, rows });
        }
        Ok(Self { ci, pi, i_ws, canon, k, rows })
    }

    #[allow(clippy::too_many_arguments)]
    fn pipe_decode(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        q8: usize,
        sa: usize,
        ids: usize,
        rw: usize,
        out: usize,
        apply_rw: u32,
        k_exp: u32,
        i_tab: usize,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        match self.canon {
            Canonical::Nvfp4 => {
                // 2 rows/warp doubles MLP on 1-iter K=512 (moe_down); 1 row/warp maximizes occupancy on K>=2048.
                let two_rows = self.k <= 512 && self.rows * k_exp >= 2048;
                let p = pipe_nvfp4_id_m_opt(
                    gpu,
                    1,
                    true,
                    two_rows,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[ids],
                    &keep[self.i_ws],
                    &keep[rw],
                    &keep[out],
                )?;
                let pc = PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: if apply_rw != 0 { self.k / 4 } else { 0 },
                    sa_stride: if apply_rw != 0 { self.k / 32 } else { 0 },
                    apply_rw,
                };
                let gx = if two_rows { self.rows.div_ceil(16) } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, k_exp))
            }
            other if canonical_misc_fmt(other).is_some() => {
                let fmt = canonical_misc_fmt(other).unwrap();
                let nb = if matches!(other, Canonical::Bf16 | Canonical::F16) {
                    self.k / 32
                } else {
                    self.k / other.block_elems() as u32
                };
                let pc = PcIdMisc {
                    n_rows: self.rows,
                    n_blocks: nb,
                    act_stride_u32: if apply_rw != 0 { self.k / 4 } else { 0 },
                    sa_stride: if apply_rw != 0 { self.k / 32 } else { 0 },
                    apply_rw,
                };
                #[cfg(target_os = "macos")]
                if other == Canonical::Iq2Xxs && matches!(nb, 2 | 8) {
                    let (p, gx) = pipe_flint_iq2xxs(gpu, &pc, [
                        &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa],
                        &keep[ids], &keep[rw], &keep[out], &keep[i_tab],
                    ])?;
                    return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, k_exp));
                }
                let p = pipe_id_misc_m_tab(
                    gpu, fmt, 1, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa],
                    &keep[ids], &keep[rw], &keep[out], &keep[i_tab],
                )?;
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), k_exp))
            }
            other => bail!("FlExpsW unsupported quant {other:?}"),
        }
    }

    fn moe_fmt(&self) -> Result<u32> {
        Ok(canonical_moe_fmt(self.canon))
    }
}

enum FlFfnW {
    Dense {
        w_gate: FlDenseW,
        w_up: FlDenseW,
        w_down: FlDenseW,
    },
    Moe {
        w_router: FlDenseW,
        w_gate_exps: FlExpsW,
        w_up_exps: FlExpsW,
        w_down_exps: FlExpsW,
        w_sh_gate: FlDenseW,
        w_sh_up: FlDenseW,
        w_sh_down: FlDenseW,
    },
}

struct FlLayerW {
    is_swa: bool,
    use_rope: bool,
    kv_slot: u32, // index inside SWA pool (0..35) or global pool (0..14)
    i_attn_norm: usize,
    w_q: FlDenseW,
    w_k: FlDenseW,
    w_v: FlDenseW,
    i_qk_norms: usize, // [q_norm(128) | k_norm(128)]
    i_sinks: usize,    // [n_head(32)]
    w_o: FlDenseW,
    i_ffn_norm: usize,
    ffn: FlFfnW,
}

enum FlPfStep {
    Mm { pi: usize, pi_lg: usize, pi_b16: usize, m: u32, k: u32, bm: u32, bn: u32, bm_lg: u32, bn_lg: u32, bar: bool },
    Moe { pi32: usize, pi64: usize, m: u32, k: u32, k_exp: u32, bar: bool },
    Attn { pi: usize, b_p0: usize, b_p1: usize, kv_slot: u32, kv_len: u32, n_swa: u32, #[allow(dead_code)] n_pool: u32, bar: bool },
    Op { pi: usize, push: Vec<u8>, gx: u32, gy_is_n: bool, bar: bool },
    MoeSort { pi: usize, k_exp: u32, n_exp: u32, bar: bool },
    CopyLast { pi: usize, n_embd: u32, bar: bool },
}

struct FlPrefill {
    pipes: Vec<Pipe>,
    bufs: Vec<Buf>,
    steps: Vec<FlPfStep>,
    n_cap: usize,
    chunk_override: Option<usize>,
    cached_n: usize,
    cached_seg: (u32, u32),
    cached_cmd: Option<RecordedCmd>,
    i_pf_h: usize,
    i_pf_frame: usize,
    n_head: u32,
    n_kv: u32,
    hd: u32,
    attn_bq: u32,
    // One greedy argmax per verifier input, in 32-row LM-head tiles.
    ver_cap: usize,
    ver_norm_pi: usize,
    ver_out_pi: usize,
    ver_am_pi: usize,
    ver_vocab: u32,
    ver_embd: u32,
    ver_eps: f32,
    i_ver_argmax: usize,
    ver_cmds: std::collections::HashMap<usize, RecordedCmd>,
    batch_cmds: std::collections::HashMap<usize, RecordedCmd>,
    batch_sk: u32,
    n_swa_layers: u32,
    n_glob_layers: u32,
}

struct FlPrefixSlot {
    tokens: Vec<u32>,
    kind: prefix_cache::AnchorKind,
    last_used_tick: u64,
    i_swa_kv_copy: usize,
}

/// Greedy prompt-lookup statistics for the last generate_stream request.
#[derive(Default, Clone, Copy, Debug)]
pub struct FlintSpecStats {
    pub passes: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub widest: usize,
}

/// Bounds every `step_batch` argument against the engine's allocation: the batched shaders index
/// slot pools, the KV position and the token embedding with no clamp of their own, so an
/// out-of-range value writes another slot's KV or past the pool instead of failing.
fn check_batch_bounds(
    n_slots: usize,
    ctx: u32,
    vocab: usize,
    slot_ids: &[usize],
    toks: &[u32],
    positions: &[u32],
) -> Result<()> {
    let b = slot_ids.len();
    if b == 0 || b > 16 || toks.len() != b || positions.len() != b {
        bail!("invalid step_batch size {b}");
    }
    if b > n_slots {
        bail!("step_batch b={b} exceeds n_slots={n_slots}");
    }
    for k in 0..b {
        if slot_ids[k] >= n_slots {
            bail!("step_batch slot_id {} >= n_slots {n_slots}", slot_ids[k]);
        }
        if positions[k] >= ctx {
            bail!("step_batch pos {} >= ctx {ctx}", positions[k]);
        }
        if toks[k] as usize >= vocab {
            bail!("step_batch token {} >= vocab {vocab}", toks[k]);
        }
    }
    // The batched attention shader decides `is_batched` from `grid.z > 1`, so a single-row batch
    // reads slot 0's pool and position frame even when the writer packs another slot id.
    if b == 1 && slot_ids[0] != 0 {
        bail!("step_batch b=1 must target slot 0, got {}", slot_ids[0]);
    }
    Ok(())
}

pub struct FlintGpu {
    pub last_spec: FlintSpecStats,
    pub cfg: FlintConfig,
    pub ctx: u32,
    pub kv_q8: bool,
    pub last_prefix_hit: usize,
    prompt_hints: prefix_cache::PromptHints,
    last_prefix_report: prefix_cache::PrefixReport,
    pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    verify_width: u32,
    adaptive: bool,
    verify_pipes: std::collections::HashMap<usize, Pipe>,
    steps_m1: Vec<FlStep>,
    layer_starts: Vec<usize>,
    cmd_m1: RecordedCmd,
    cmd_out_head: RecordedCmd,
    cmd_out_logits_m1: RecordedCmd,
    prefill: Option<FlPrefill>,
    swa_ring_len: usize,
    i_h: usize,
    i_frame: usize,
    i_kv_swa: usize,
    i_kv_glob: usize,
    swa_kv_bytes: usize,
    kv_slot_bytes: usize,
    n_slots: usize,
    i_logits: usize,
    i_argmax: usize,
    emb_bytes: Vec<u8>,
    emb_canon: Canonical,
    emb_row_bytes: usize,
    tok_hist: Vec<u32>,
    gpu_kv_tokens: Vec<u32>,
    prefix_slots: Vec<FlPrefixSlot>,
    prefix_tick: u64,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
    prediction_tokens: Option<Vec<u32>>,
    shadow_views: Vec<Vec<u32>>,
    // Must drop after every buffer importing the overlay's mapped weights.
    _dense_sc: Option<Sidecar>,
}

// Require both a cumulative loss and a recent loss in native-token equivalents.
fn stop_drafting(rounds: usize, total_loss: f64, recent_loss: f64) -> bool {
    rounds >= 24 && total_loss > 4.0 && recent_loss > 2.0
}

#[test]
fn fallback_boundary() {
    assert!(!stop_drafting(8, 6.0, 6.0)); // one slow start
    assert!(!stop_drafting(16, 18.0, 9.0)); // a slow prefix can precede a long match
    assert!(!stop_drafting(24, 6.0, 0.5)); // recovering
    assert!(!stop_drafting(24, -5.0, 6.0)); // still ahead
    assert!(stop_drafting(24, 12.0, 6.0));
}

impl FlintGpu {
    pub fn suffix_enabled(gpu: &Gpu) -> bool {
        // Xe's FP16 prefill verifier diverges from Q8-activation scalar decode.
        if cfg!(target_os = "linux") && gpu.coopmat.supported && gpu.coopmat.f16_m == 8 {
            return std::env::var("LUNATIC_SUFFIX").as_deref() == Ok("1");
        }
        crate::suffix::suffix_enabled()
    }

    pub fn new(g: &Gguf, cfg: &FlintConfig, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        Self::new_with_dense(g, cfg, sc, gpu, ctx, None)
    }

    /// Mix dense weights from a second quant of the same Flint checkpoint.
    /// Norms, routers and routed experts always come from the base model.
    pub fn new_with_dense(
        g: &Gguf, cfg: &FlintConfig, sc: &Sidecar, gpu: &Gpu, ctx: u32,
        dense_path: Option<&std::path::Path>,
    ) -> Result<Self> {
        Self::build(g, cfg, sc, gpu, ctx, dense_path, 1)
    }

    pub fn new_pair_probe(g: &Gguf, cfg: &FlintConfig, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        Self::new_verify_probe(g, cfg, sc, gpu, ctx, 2, false)
    }

    pub fn new_verify_probe(g: &Gguf, cfg: &FlintConfig, sc: &Sidecar, gpu: &Gpu, ctx: u32, width: u32, adaptive: bool) -> Result<Self> {
        anyhow::ensure!(matches!(width, 2 | 4), "expected two or four verification rows");
        anyhow::ensure!(cfg!(target_os = "linux") && gpu.coopmat.supported && gpu.coopmat.f16_m == 8
            && cfg.n_expert_used == 6 && cfg.n_embd == 2048 && cfg.n_layer == 49
            && std::env::var_os("FLINT_DENSE_OVERRIDE").is_none(), "batched verification requires Flint v1.1 on Xe");
        let mut probe = Self::build(g, cfg, sc, gpu, ctx, None, width)?;
        probe.adaptive = adaptive;
        Ok(probe)
    }

    fn build(g: &Gguf, cfg: &FlintConfig, sc: &Sidecar, gpu: &Gpu, ctx: u32,
        dense_path: Option<&std::path::Path>, verify_width: u32) -> Result<Self> {
        let env_path = std::env::var_os("FLINT_DENSE_OVERRIDE").map(std::path::PathBuf::from);
        let overlay = if let Some(path) = dense_path.or(env_path.as_deref()) {
            let alt = Gguf::open(path).context("opening Flint dense override")?;
            let alt_cfg = FlintConfig::from_gguf(&alt)?;
            if alt_cfg.n_layer != cfg.n_layer || alt.vocab.tokens != g.vocab.tokens {
                bail!("Flint dense override must match the base layer count and vocabulary");
            }
            // Validate before building a potentially large cache. Missing dense
            // tensors are rejected by upload_fl_dense, never silently substituted.
            for t in &alt.tensors {
                if let Some(base) = g.tensors.iter().find(|x| x.name == t.name) {
                    if base.dims != t.dims {
                        bail!("Flint dense override: shape mismatch for {}", t.name);
                    }
                }
            }
            let cache = path.with_extension("qsc");
            if cache == g.path.with_extension("qsc") || cache == path {
                bail!("Flint dense override needs its own GGUF and sidecar path");
            }
            let align = if cfg!(target_os = "macos") { 16384 } else { 4096 };
            let alt_sc = crate::weight_image::open(&alt, gpu, align, sc.working_set())?;
            Some((alt, alt_sc))
        } else {
            None
        };
        let (dense_g, dense_sc) = overlay.as_ref().map(|(g, sc)| (g, sc)).unwrap_or((g, sc));
        let e = cfg.n_embd as usize;
        let nh = cfg.n_head as usize;
        let nkv = cfg.n_kv as usize;
        let hd = cfg.head_dim as usize;
        let n_layer = cfg.n_layer as usize;
        let n_dense = cfg.n_layer_dense_lead as usize;
        let n_ff = cfg.n_ff as usize;
        let n_exp = cfg.n_expert as usize;
        let k_exp = cfg.n_expert_used as usize;
        let n_ff_exp = cfg.n_ff_exp as usize;
        let n_ff_sh = cfg.n_ff_shexp as usize;
        let n_swa_win = cfg.n_swa as usize;
        let n_swa_layers = cfg.n_swa_layers();
        let n_glob_layers = cfg.n_global_layers();
        let vocab = cfg.vocab_size as usize;
        let eps = cfg.rms_eps;
        let ctx_aligned = ctx.next_multiple_of(32).max(64);

        // Default Q8_0 KV (exact parity with llama.cpp -ctk q8_0 -ctv q8_0; fits 128K on 32 GB UMA!).
        let kv_q8 = match std::env::var("FLINT_KV_Q8").ok().as_deref() {
            Some("0") | Some("false") => false,
            _ => true,
        };

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let i_dummy = alloc_f32(&mut keep, gpu, 4)?;
        let i_zero_id = upload_u32(&mut keep, gpu, &[0u32; 8])?;
        let i_one_f32 = upload_f32(&mut keep, gpu, &[1.0f32; 8])?;
        let i_tab = upload_u32(&mut keep, gpu, &kernels::tables_u32())?;
        let upload_fl_dense = |keep: &mut Vec<Buf>, name: &str| -> Result<FlDenseW> {
            let (g, sc) = (dense_g, dense_sc);
            let w = FlDenseW::upload(gpu, g, sc, keep, i_dummy, name)?;
            if w.canon == Canonical::F32 {
                // Convert rare F32 dense projections to F16 so q8-only decode slots (`w_o`, `w_down`, post-MoE layers) work natively.
                FlDenseW::upload_f32_as_f16(gpu, g, keep, i_dummy, name)
            } else {
                Ok(w)
            }
        };

        // ---- Upload all 49 layers ----
        let mut layers = Vec::with_capacity(n_layer);
        let mut swa_idx = 0u32;
        let mut glob_idx = 0u32;
        for il in 0..n_layer {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let is_swa = cfg.is_swa[il];
            let use_rope = cfg.use_rope[il];
            let kv_slot = if is_swa { let s = swa_idx; swa_idx += 1; s } else { let s = glob_idx; glob_idx += 1; s };
            let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let w_q = upload_fl_dense(&mut keep, &pfx("attn_q.weight"))?;
            let w_k = upload_fl_dense(&mut keep, &pfx("attn_k.weight"))?;
            let w_v = upload_fl_dense(&mut keep, &pfx("attn_v.weight"))?;
            let mut qkn = dequant_gguf_f32(g, &pfx("attn_q_norm.weight"))?;
            qkn.extend(dequant_gguf_f32(g, &pfx("attn_k_norm.weight"))?);
            let i_qk_norms = upload_f32(&mut keep, gpu, &qkn)?;
            let i_sinks = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_sinks.weight"))?)?;
            let w_o = upload_fl_dense(&mut keep, &pfx("attn_output.weight"))?;
            let i_ffn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ffn_norm.weight"))?)?;

            let ffn = if il < n_dense {
                let w_gate = upload_fl_dense(&mut keep, &pfx("ffn_gate.weight"))?;
                let w_up = upload_fl_dense(&mut keep, &pfx("ffn_up.weight"))?;
                let w_down = upload_fl_dense(&mut keep, &pfx("ffn_down.weight"))?;
                FlFfnW::Dense { w_gate, w_up, w_down }
            } else {
                let w_router = FlDenseW::upload_f32_as_f16(gpu, g, &mut keep, i_dummy, &pfx("ffn_gate_inp.weight"))?;
                let w_gate_exps = FlExpsW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_gate_exps.weight"), n_exp)?;
                let w_up_exps = FlExpsW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_up_exps.weight"), n_exp)?;
                let w_down_exps = FlExpsW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ffn_down_exps.weight"), n_exp)?;
                let w_sh_gate = upload_fl_dense(&mut keep, &pfx("ffn_gate_shexp.weight"))?;
                let w_sh_up = upload_fl_dense(&mut keep, &pfx("ffn_up_shexp.weight"))?;
                let w_sh_down = upload_fl_dense(&mut keep, &pfx("ffn_down_shexp.weight"))?;
                FlFfnW::Moe { w_router, w_gate_exps, w_up_exps, w_down_exps, w_sh_gate, w_sh_up, w_sh_down }
            };
            layers.push(FlLayerW {
                is_swa, use_rope, kv_slot, i_attn_norm, w_q, w_k, w_v, i_qk_norms, i_sinks, w_o, i_ffn_norm, ffn,
            });
        }

        let i_out_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let w_output = upload_fl_dense(&mut keep, "output.weight")?;

        // Pin token_embd on host RAM (~327 MB) and immediately release GGUF/sidecar page cache!
        let te = dense_g.tensors.iter().find(|t| t.name == "token_embd.weight").context("missing token_embd")?;
        let emb_canon = Canonical::from_ggml(te.ty.context("unknown emb type")?).context("unmapped emb type")?;
        let emb_row_bytes = (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = dense_g.tensor_bytes("token_embd.weight")?.to_vec();
        if overlay.is_some() {
            dense_g.advise_dontneed();
            dense_sc.advise_dontneed_all();
        }
        g.advise_dontneed();
        sc.advise_dontneed_all();

        // ---- Allocate KV pools (collision-free SWA ring `513 + n_cap` + global NoPE pool) ----
        // SWA ring MUST hold `n_swa + n_cap` slots so a batched prefill chunk of `n_cap` tokens
        // never overwrites live keys from `[pos0 - n_swa + 1 .. pos0 + n_cap - 1]` before attention reads them!
        let pf_n_cap = if gpu.coopmat.supported {
            (if ctx_aligned > 65536 { 1024usize } else { 2048usize }).min(ctx_aligned as usize)
        } else {
            1usize
        };
        let n_slots: usize = std::env::var("LUNATIC_SLOTS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1)
            .clamp(1, 16);
        let swa_ring_len = n_swa_win + pf_n_cap;
        let kv_head_u32 = if kv_q8 { 34usize } else { hd / 2 };
        let swa_kv_bytes = n_swa_layers * swa_ring_len * 2 * nkv * kv_head_u32 * 4;
        let glob_kv_bytes = n_glob_layers * ctx_aligned as usize * 2 * nkv * kv_head_u32 * 4;
        let i_kv_swa = alloc_bytes(&mut keep, gpu, (n_slots * swa_kv_bytes) as u64)?;
        let i_kv_glob = alloc_bytes(&mut keep, gpu, (n_slots * glob_kv_bytes) as u64)?;

        // GPU-resident SWA ring snapshots for ~0.5 ms multi-turn prefix caching (1 slot keeps 128K safely under 23 GiB).
        let n_prefix_slots = if ctx_aligned <= 32768 { 2 } else { 1 };
        let mut prefix_slots = Vec::with_capacity(n_prefix_slots);
        for _ in 0..n_prefix_slots {
            let i_swa_kv_copy = alloc_bytes(&mut keep, gpu, swa_kv_bytes as u64)?;
            prefix_slots.push(FlPrefixSlot {
                tokens: Vec::new(),
                kind: prefix_cache::AnchorKind::GenEnd,
                last_used_tick: 0,
                i_swa_kv_copy,
            });
        }

        // A rejected second input must not evict a live sliding-window entry.
        let width = verify_width as usize;
        let batched = width > 1;
        anyhow::ensure!(!batched || pf_n_cap >= width, "insufficient SWA ring padding");
        let alloc_f32 = |keep: &mut Vec<Buf>, gpu: &Gpu, n: usize| alloc_f32(keep, gpu, n * width);
        let alloc_bytes = |keep: &mut Vec<Buf>, gpu: &Gpu, n: u64| alloc_bytes(keep, gpu, n * width as u64);
        // ---- Decode activation scratch (~4 MiB) ----
        let i_frame = alloc_f32(&mut keep, gpu, 4)?;
        let i_h = alloc_f32(&mut keep, gpu, e)?;
        let i_xn = alloc_f32(&mut keep, gpu, e)?;
        let i_xn_q8 = alloc_bytes(&mut keep, gpu, e as u64)?;
        let i_xn_sa = alloc_f32(&mut keep, gpu, e / 32)?;

        let i_q = alloc_f32(&mut keep, gpu, nh * hd)?;
        let i_k = alloc_f32(&mut keep, gpu, nkv * hd)?;
        let i_v = alloc_f32(&mut keep, gpu, nkv * hd)?;
        let max_sk: usize = std::env::var("FLINT_SK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8)
            // flint_attn.metal's partial reducer has eight entries per head.
            .clamp(1, if cfg!(target_os = "macos") { 8 } else { 16 });
        let i_part_o = alloc_f32(&mut keep, gpu, max_sk * nh * hd)?;
        let i_part_ml = alloc_f32(&mut keep, gpu, max_sk * nh * 2)?;
        let i_attn_q8 = alloc_bytes(&mut keep, gpu, (nh * hd) as u64)?;
        let i_attn_sa = alloc_f32(&mut keep, gpu, nh * hd / 32)?;
        let i_attn_out = alloc_f32(&mut keep, gpu, e)?;

        let i_ffn_gate = alloc_f32(&mut keep, gpu, n_ff.max(k_exp * n_ff_exp))?;
        let i_ffn_up = alloc_f32(&mut keep, gpu, n_ff.max(k_exp * n_ff_exp))?;
        let i_ffn_q8 = alloc_bytes(&mut keep, gpu, n_ff.max(k_exp * n_ff_exp) as u64)?;
        let i_ffn_sa = alloc_f32(&mut keep, gpu, n_ff.max(k_exp * n_ff_exp) / 32)?;
        let i_ffn_down = alloc_f32(&mut keep, gpu, k_exp * e)?;

        let i_router = alloc_f32(&mut keep, gpu, n_exp)?;
        let i_exp_ids = alloc_f32(&mut keep, gpu, k_exp)?;
        let i_exp_rw = alloc_f32(&mut keep, gpu, k_exp)?;
        let i_sh_gate = alloc_f32(&mut keep, gpu, n_ff_sh)?;
        let i_sh_up = alloc_f32(&mut keep, gpu, n_ff_sh)?;
        let i_sh_q8 = alloc_bytes(&mut keep, gpu, n_ff_sh as u64)?;
        let i_sh_sa = alloc_f32(&mut keep, gpu, n_ff_sh / 32)?;
        let i_sh_down = alloc_f32(&mut keep, gpu, e)?;

        // The diagnostic pair/four verifiers need width-scaled GPU scratch, not scalar readback.
        let i_logits = if batched {
            alloc_f32(&mut keep, gpu, vocab)?
        } else {
            keep.push(gpu.alloc_readback((vocab.max(1) * 4) as u64)?);
            keep.len() - 1
        };
        let i_am_vals = alloc_f32(&mut keep, gpu, 64)?;
        let i_am_idxs = alloc_f32(&mut keep, gpu, 64)?;
        let i_argmax = alloc_f32(&mut keep, gpu, 4)?;

        // ---- Build static M=1 decode command buffer (~600 dispatches!) ----
        let d = &keep[i_dummy];
        let mut steps_m1: Vec<FlStep> = Vec::with_capacity(700);
        anyhow::ensure!(!batched || max_sk <= 8, "Xe split-K reduction supports at most 8 splits");
        let mut verify_pipes = std::collections::HashMap::new();
        let mut dense = |w: &FlDenseW, pipes: &mut Vec<Pipe>, xf, q8, sa, out| -> Result<_> {
            let step = w.pipe_decode(gpu, &keep, pipes, xf, q8, sa, out, i_zero_id, i_one_f32, i_dummy, i_tab)?;
            if batched {
                let pipe = match w.canon {
                    Canonical::Nvfp4 => gpu.new_pipe_sg(GEMV_NVFP4_ID_SPV,
                        &[&keep[w.ci], &keep[w.pi], &keep[q8], &keep[sa], &keep[i_zero_id], &keep[w.i_ws], &keep[i_one_f32], &keep[out]],
                        20, 256, &[(0, 1), (1, (w.k <= 2048) as u32), (2, 0), (3, verify_width - 1)], 32)?,
                    Canonical::F16 if out == i_router => pipe_q4_op(gpu, Q4_OP_GEMV_BF16, verify_width, &keep[w.ci], &keep[xf], &keep[out], d, d, d)?,
                    _ => bail!("batched verification requires NVFP4 projections and F16 routers"),
                };
                verify_pipes.insert(step.0, pipe);
            }
            Ok(step)
        };
        // Layer 0 initial RMSNorm_Q (`pc.a1 = 1` populates `i_xn` alongside `i_xn_q8/sa` for F32/F16/BF16 QKV!)
        {
            let p = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RMSNORM_Q, kv_q8, &keep[i_h], &keep[layers[0].i_attn_norm], d, &keep[i_xn], &keep[i_xn_q8], &keep[i_xn_sa], d, d)?);
            steps_m1.push(FlStep(p, q4_op_push(FL_OP_RMSNORM_Q, e as u32, 1, 0, 0, 0, eps, 0.0), 1, 1, false));
        }

        let mut layer_starts = Vec::with_capacity(n_layer);
        for (il, lyr) in layers.iter().enumerate() {
            layer_starts.push(steps_m1.len());
            // Q, K, V in parallel (post-MoE layers only populate `i_xn_q8/sa`, so pass `i_dummy` when prev layer was MoE)
            let prev_was_moe = il > 0 && matches!(layers[il - 1].ffn, FlFfnW::Moe { .. });
            let qkv_xf32 = if !prev_was_moe { i_xn } else { i_dummy };
            let (pq, pushq, gqx, gqy) = dense(&lyr.w_q, &mut pipes, qkv_xf32, i_xn_q8, i_xn_sa, i_q)?;
            let (pk, pushk, gkx, gky) = dense(&lyr.w_k, &mut pipes, qkv_xf32, i_xn_q8, i_xn_sa, i_k)?;
            let (pv, pushv, gvx, gvy) = dense(&lyr.w_v, &mut pipes, qkv_xf32, i_xn_q8, i_xn_sa, i_v)?;
            steps_m1.push(FlStep(pq, pushq, gqx, gqy, true));
            steps_m1.push(FlStep(pk, pushk, gkx, gky, false));
            steps_m1.push(FlStep(pv, pushv, gvx, gvy, false));

            let kv_buf = if lyr.is_swa { i_kv_swa } else { i_kv_glob };
            let kv_len = if lyr.is_swa { swa_ring_len as u32 } else { ctx_aligned };
            let p_qkr = push_pipe(
                &mut pipes,
                pipe_flint_op(gpu, FL_OP_QK_NORM_ROPE_KV, kv_q8, &keep[i_q], &keep[i_k], &keep[i_v], &keep[lyr.i_qk_norms], &keep[kv_buf], &keep[i_frame], d, d)?,
            );
            steps_m1.push(FlStep(
                p_qkr,
                q4_op_push(FL_OP_QK_NORM_ROPE_KV, lyr.kv_slot, kv_len, nh as u32, nkv as u32, u32::from(lyr.use_rope), eps, cfg.rope_base),
                ((nh + nkv) as u32).div_ceil(2),
                1,
                true,
            ));

            // Split-K GQA-8 XMX attention (SK=8 for BOTH SWA-513 & global -> 32 WGs saturating all 12 Xe3 cores!)
            let sk = max_sk as u32;
            let p_a0 = push_pipe(&mut pipes, pipe_flint_attn(gpu, 0, kv_q8, &keep[i_q], &keep[kv_buf], &keep[i_part_o], &keep[i_part_ml], &keep[i_frame])?);
            let p_a1 = push_pipe(&mut pipes, pipe_flint_attn(gpu, 1, kv_q8, &keep[lyr.i_sinks], &keep[i_part_o], &keep[i_part_ml], &keep[i_attn_q8], &keep[i_attn_sa])?);
            let pc_a = PcFlintAttn {
                layer: lyr.kv_slot,
                kv_len,
                n_head: nh as u32,
                n_kv: nkv as u32,
                n_swa: if lyr.is_swa { n_swa_win as u32 } else { 0 },
                split_k: sk,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            steps_m1.push(FlStep(p_a0, bytemuck::bytes_of(&pc_a).to_vec(), sk, nkv as u32, true));
            steps_m1.push(FlStep(p_a1, bytemuck::bytes_of(&pc_a).to_vec(), nh as u32, 1, true));

            let (po, pusho, gox, goy) = dense(&lyr.w_o, &mut pipes, i_dummy, i_attn_q8, i_attn_sa, i_attn_out)?;
            steps_m1.push(FlStep(po, pusho, gox, goy, true));

            // Fused residual add `h += attn_out` + FFN RMSNorm -> q8, sa (+ xn_f32 for MoE router!)
            let need_f32 = matches!(lyr.ffn, FlFfnW::Moe { .. });
            let p_rn = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_Q, kv_q8, &keep[i_h], &keep[i_attn_out], &keep[lyr.i_ffn_norm], &keep[i_xn], &keep[i_xn_q8], &keep[i_xn_sa], d, d)?);
            steps_m1.push(FlStep(p_rn, q4_op_push(FL_OP_RES_ADD_RMSNORM_Q, e as u32, u32::from(need_f32), 0, 0, 0, eps, 0.0), 1, 1, true));

            let next_norm_buf = if il + 1 < n_layer { layers[il + 1].i_attn_norm } else { i_out_norm };
            match &lyr.ffn {
                FlFfnW::Dense { w_gate, w_up, w_down } => {
                    let (pg, pushg, ggx, ggy) = dense(w_gate, &mut pipes, i_dummy, i_xn_q8, i_xn_sa, i_ffn_gate)?;
                    let (pu, pushu, gux, guy) = dense(w_up, &mut pipes, i_dummy, i_xn_q8, i_xn_sa, i_ffn_up)?;
                    steps_m1.push(FlStep(pg, pushg, ggx, ggy, true));
                    steps_m1.push(FlStep(pu, pushu, gux, guy, false));
                    let p_sw = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_SWIGLU_Q, kv_q8, &keep[i_ffn_gate], &keep[i_ffn_up], d, d, &keep[i_ffn_q8], &keep[i_ffn_sa], d, d)?);
                    steps_m1.push(FlStep(p_sw, q4_op_push(FL_OP_SWIGLU_Q, n_ff as u32, (n_ff / 32) as u32, 0, 0, 0, 0.0, 0.0), ((n_ff / 32) as u32).div_ceil(8), 1, true));
                    let (pd, pushd, gdx, gdy) = dense(w_down, &mut pipes, i_dummy, i_ffn_q8, i_ffn_sa, i_attn_out)?;
                    steps_m1.push(FlStep(pd, pushd, gdx, gdy, true));
                    let p_r2 = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_Q, kv_q8, &keep[i_h], &keep[i_attn_out], &keep[next_norm_buf], &keep[i_xn], &keep[i_xn_q8], &keep[i_xn_sa], d, d)?);
                    steps_m1.push(FlStep(p_r2, q4_op_push(FL_OP_RES_ADD_RMSNORM_Q, e as u32, 1, 0, 0, 0, eps, 0.0), 1, 1, true));
                }
                FlFfnW::Moe { w_router, w_gate_exps, w_up_exps, w_down_exps, w_sh_gate, w_sh_up, w_sh_down } => {
                    let (prt, pushrt, grtx, grty) = dense(w_router, &mut pipes, i_xn, i_xn_q8, i_xn_sa, i_router)?;
                    let (psg, pushsg, gsgx, gsgy) = dense(w_sh_gate, &mut pipes, i_xn, i_xn_q8, i_xn_sa, i_sh_gate)?;
                    let (psu, pushsu, gsux, gsuy) = dense(w_sh_up, &mut pipes, i_xn, i_xn_q8, i_xn_sa, i_sh_up)?;
                    steps_m1.push(FlStep(prt, pushrt, grtx, grty, true));
                    steps_m1.push(FlStep(psg, pushsg, gsgx, gsgy, false));
                    steps_m1.push(FlStep(psu, pushsu, gsux, gsuy, false));

                    let p_top = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_ROUTER_SIGMOID_TOP6, kv_q8, &keep[i_router], d, d, &keep[i_exp_ids], &keep[i_exp_rw], d, d, d)?);
                    steps_m1.push(FlStep(p_top, q4_op_push(FL_OP_ROUTER_SIGMOID_TOP6, n_exp as u32, k_exp as u32, 0, 0, 0, cfg.expert_weights_scale, 0.0), 1, 1, true));
                    let p_shsw = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_SWIGLU_Q, kv_q8, &keep[i_sh_gate], &keep[i_sh_up], d, d, &keep[i_sh_q8], &keep[i_sh_sa], d, d)?);
                    steps_m1.push(FlStep(p_shsw, q4_op_push(FL_OP_SWIGLU_Q, n_ff_sh as u32, (n_ff_sh / 32) as u32, 0, 0, 0, 0.0, 0.0), ((n_ff_sh / 32) as u32).div_ceil(8), 1, false));

                    anyhow::ensure!(!batched || [w_gate_exps, w_up_exps, w_down_exps].iter().all(|w| w.canon == Canonical::Nvfp4)
                        && n_ff_exp == 512, "batched verification requires Flint NVFP4 experts");
                    let gate_mode = if batched { 2 } else { 0 };
                    let (peg, pusheg, gegx, gegy) = w_gate_exps.pipe_decode(gpu, &keep, &mut pipes, i_xn_q8, i_xn_sa, i_exp_ids, i_exp_rw, i_ffn_gate, gate_mode, k_exp as u32, i_tab)?;
                    let (peu, pusheu, geux, geuy) = w_up_exps.pipe_decode(gpu, &keep, &mut pipes, i_xn_q8, i_xn_sa, i_exp_ids, i_exp_rw, i_ffn_up, gate_mode, k_exp as u32, i_tab)?;
                    let (psd, pushsd, gsdx, gsdy) = dense(w_sh_down, &mut pipes, i_dummy, i_sh_q8, i_sh_sa, i_sh_down)?;
                    steps_m1.push(FlStep(peg, pusheg, gegx, gegy, true));
                    steps_m1.push(FlStep(peu, pusheu, geux, geuy, false));
                    steps_m1.push(FlStep(psd, pushsd, gsdx, gsdy, false));

                    let p_esw = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_SWIGLU_Q, kv_q8, &keep[i_ffn_gate], &keep[i_ffn_up], d, d, &keep[i_ffn_q8], &keep[i_ffn_sa], d, d)?);
                    steps_m1.push(FlStep(p_esw, q4_op_push(FL_OP_SWIGLU_Q, n_ff_exp as u32, (n_ff_exp / 32) as u32, 0, 0, 0, 0.0, 0.0), ((n_ff_exp / 32) as u32).div_ceil(8), k_exp as u32, true));

                    let (ped, pushed, gedx, gedy) = w_down_exps.pipe_decode(gpu, &keep, &mut pipes, i_ffn_q8, i_ffn_sa, i_exp_ids, i_exp_rw, i_ffn_down, 1, k_exp as u32, i_tab)?;
                    steps_m1.push(FlStep(ped, pushed, gedx, gedy, true));

                    let p_mc = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_MOE_SHEXP_ADD_NORM_Q, kv_q8, &keep[i_ffn_down], &keep[i_sh_down], &keep[i_h], &keep[next_norm_buf], d, d, &keep[i_xn_q8], &keep[i_xn_sa])?);
                    steps_m1.push(FlStep(p_mc, q4_op_push(FL_OP_MOE_SHEXP_ADD_NORM_Q, e as u32, k_exp as u32, 1, 0, 0, eps, 0.0), 1, 1, true));
                }
            }
        }

        // LM head (`output.weight`) + 2-stage argmax (note: final layer already computed `output_norm -> i_xn_q8, i_xn_sa`!)
        let (plm, pushlm, glmx, glmy) = dense(&w_output, &mut pipes, i_dummy, i_xn_q8, i_xn_sa, i_logits)?;
        let p_am1 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
        let p_am2 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[i_argmax], d)?);
        let push_am1 = ink_op_push(OP_SOFTCAP_ARGMAX, vocab as u32, 0, vocab as u32, 0, 0, 0.0, 0.0);
        let push_am2 = ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0);
        steps_m1.push(FlStep(plm, pushlm.clone(), glmx, glmy, true));
        steps_m1.push(FlStep(p_am1, push_am1.clone(), 64, 1, true));
        steps_m1.push(FlStep(p_am2, push_am2.clone(), 1, 1, true));

        let record_fl = |steps: &[FlStep], pipes: &[Pipe]| -> Result<RecordedCmd> {
            let items: Vec<Item> = steps.iter().map(|FlStep(pi, push, gx, gy, bar)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar)).collect();
            gpu.record_items(&items)
        };
        let cmd_m1 = record_fl(&steps_m1, &pipes)?;

        // Standalone output head after batched prefill (`RMSNorm(h, output_norm) -> output.weight -> argmax`)
        let (cmd_out_head, cmd_out_logits_m1) = {
            let p_on = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RMSNORM_Q, kv_q8, &keep[i_h], &keep[i_out_norm], d, &keep[i_xn], &keep[i_xn_q8], &keep[i_xn_sa], d, d)?);
            let oh = vec![
                FlStep(p_on, q4_op_push(FL_OP_RMSNORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 1, false),
                FlStep(plm, pushlm.clone(), glmx, glmy, true),
                FlStep(p_am1, push_am1, 64, 1, true),
                FlStep(p_am2, push_am2, 1, 1, true),
            ];
            let oh_logits = vec![
                FlStep(p_on, q4_op_push(FL_OP_RMSNORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 1, false),
                FlStep(plm, pushlm, glmx, glmy, true),
            ];
            (record_fl(&oh, &pipes)?, record_fl(&oh_logits, &pipes)?)
        };

        // ---- Build XMX CoopMat Prefill Engine (`PF_CHUNK = 2048` when ctx <= 65K, `1024` at 128K!) ----
        let prefill = if gpu.coopmat.supported {
            Some(Self::build_prefill(cfg, gpu, &keep, &layers, ctx_aligned, swa_ring_len as u32, kv_q8, pf_n_cap, i_dummy, i_tab, i_h, i_kv_swa, i_kv_glob, i_out_norm, &w_output, vocab)?)
        } else {
            None
        };

        // Flint dispatches all layers in one submission. Metal GPU addresses
        // outside the residency set can silently read as zeros, including the head.
        #[cfg(target_os = "macos")]
        {
            let missing = gpu.nonresident_import_bytes();
            if missing != 0 {
                bail!("Flint: {} MiB of imports outside Metal residency; reduce --ctx or slots, remove LUNATIC_GPU_WS_MB, or use a smaller quant", missing.div_ceil(1 << 20));
            }
        }

        Ok(Self {
            cfg: cfg.clone(),
            ctx: ctx_aligned,
            kv_q8,
            last_prefix_hit: 0,
            prompt_hints: prefix_cache::PromptHints::default(),
            last_prefix_report: prefix_cache::PrefixReport::default(),
            last_spec: FlintSpecStats::default(),
            pipes,
            keep,
            verify_width,
            adaptive: false,
            verify_pipes,
            steps_m1,
            layer_starts,
            cmd_m1,
            cmd_out_head,
            cmd_out_logits_m1,
            prefill,
            swa_ring_len,
            i_h,
            i_frame,
            i_kv_swa,
            i_kv_glob,
            swa_kv_bytes,
            kv_slot_bytes: 2 * nkv * kv_head_u32 * 4,
            n_slots,
            i_logits,
            i_argmax,
            emb_bytes,
            emb_canon,
            emb_row_bytes,
            tok_hist: Vec::new(),
            gpu_kv_tokens: Vec::new(),
            prefix_slots,
            prefix_tick: 0,
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), fl_kv_snapshot_ident(&g.path))),
            prediction_tokens: None,
            shadow_views: Vec::new(),
            _dense_sc: overlay.map(|(_, sc)| sc),
        })
    }

    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, fl_kv_snapshot_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> Vec<u8> {
        const MAGIC: u32 = u32::from_le_bytes(*b"FLKS");
        const VERSION: u32 = 1;
        let mut w = Vec::with_capacity(8 * 12);
        let mut put = |v: u64| w.extend_from_slice(&v.to_le_bytes());
        put(MAGIC as u64 | ((VERSION as u64) << 32));
        for v in ident.into_iter().chain([
            self.ctx as u64,
            self.swa_ring_len as u64,
            self.kv_q8 as u64,
            self.cfg.n_swa_layers() as u64,
            self.cfg.n_global_layers() as u64,
            self.kv_slot_bytes as u64,
            self.n_slots as u64,
        ]) {
            put(v);
        }
        w
    }

    /// Persist live SWA + Global KV and populated SWA prefix-cache slots atomically to `<path>`.
    pub fn save_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        if self.n_slots != 1 {
            eprintln!("Flint: kv snapshot skipped: only single-slot configs are supported");
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        if self.tok_hist.len() >= prefix_cache::MIN_ANCHOR_LEN
            && self.gpu_kv_tokens.len() >= self.tok_hist.len()
        {
            let _ = self.save_prefix_ckpt(gpu);
        }
        let kv_len = self.gpu_kv_tokens.len();
        let populated_slots: Vec<usize> = self
            .prefix_slots
            .iter()
            .enumerate()
            .filter(|(_, ps)| {
                ps.tokens.len() >= prefix_cache::MIN_ANCHOR_LEN
                    && ps.tokens.len() <= kv_len
                    && self.gpu_kv_tokens[..ps.tokens.len()] == ps.tokens[..]
            })
            .map(|(i, _)| i)
            .collect();
        if kv_len < prefix_cache::MIN_ANCHOR_LEN || populated_slots.is_empty() {
            eprintln!("Flint: kv snapshot skipped: no reusable prefix slot is populated");
            return Ok(false);
        }
        let n_glob = self.cfg.n_global_layers() as u64;
        let glob_stride = self.ctx as u64 * self.kv_slot_bytes as u64;
        let glob_layer_bytes = kv_len as u64 * self.kv_slot_bytes as u64;
        let swa_bytes = self.swa_kv_bytes as u64;
        let stage_bytes = swa_bytes.max(glob_layer_bytes).max(16);
        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        out.write_all(&self.kv_snapshot_header(ident))?;
        let hist_len = self.tok_hist.len().min(kv_len);
        for v in [self.prefix_tick, kv_len as u64, hist_len as u64] {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(bytemuck::cast_slice(&self.gpu_kv_tokens[..kv_len]))?;
        out.write_all(bytemuck::cast_slice(&self.tok_hist[..hist_len]))?;

        gpu.run_items(&[Item::Copy(&self.keep[self.i_kv_swa], 0, &stage, 0, swa_bytes)], 1)?;
        gpu.read_buf_at(&stage, 0, &mut buf[..swa_bytes as usize])?;
        out.write_all(&buf[..swa_bytes as usize])?;

        for l in 0..n_glob {
            gpu.run_items(&[Item::Copy(&self.keep[self.i_kv_glob], l * glob_stride, &stage, 0, glob_layer_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..glob_layer_bytes as usize])?;
            out.write_all(&buf[..glob_layer_bytes as usize])?;
        }

        out.write_all(&(populated_slots.len() as u64).to_le_bytes())?;
        for &si in &populated_slots {
            let ps = &self.prefix_slots[si];
            for v in [ps.kind as u64, ps.last_used_tick, ps.tokens.len() as u64] {
                out.write_all(&v.to_le_bytes())?;
            }
            out.write_all(bytemuck::cast_slice(&ps.tokens))?;
            gpu.run_items(&[Item::Copy(&self.keep[ps.i_swa_kv_copy], 0, &stage, 0, swa_bytes)], 1)?;
            gpu.read_buf_at(&stage, 0, &mut buf[..swa_bytes as usize])?;
            out.write_all(&buf[..swa_bytes as usize])?;
        }
        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "Flint: wrote kv snapshot {} ({kv_len} tokens, {} slots, {:.1} MiB) in {:.1} ms",
            path.display(),
            populated_slots.len(),
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a KV + SWA prefix-slot snapshot saved by the previous process.
    pub fn restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        if self.n_slots != 1 {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        let Ok(bytes) = std::fs::read(&path) else {
            return Ok(false);
        };
        let header = self.kv_snapshot_header(ident);
        let res = (|| -> Result<(usize, usize)> {
            use prefix_cache::AnchorKind;
            let mut pos = 0usize;
            let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
                let s = bytes.get(*pos..pos.saturating_add(n)).context("truncated snapshot")?;
                *pos += n;
                Ok(s)
            };
            ensure!(
                take(&mut pos, header.len())? == header.as_slice(),
                "written for a different model, context, slots or KV geometry"
            );
            let read_u64 = |pos: &mut usize| -> Result<u64> {
                Ok(u64::from_le_bytes(take(pos, 8)?.try_into()?))
            };
            let tick = read_u64(&mut pos)?;
            let kv_len = read_u64(&mut pos)? as usize;
            let hist_len = read_u64(&mut pos)? as usize;
            ensure!(
                kv_len >= prefix_cache::MIN_ANCHOR_LEN
                    && kv_len <= self.ctx as usize
                    && hist_len <= kv_len,
                "invalid bounds kv_len={kv_len} hist_len={hist_len} (ctx {})",
                self.ctx
            );
            let gpu_kv_tokens: Vec<u32> = take(&mut pos, kv_len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let tok_hist: Vec<u32> = take(&mut pos, hist_len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let swa_live = take(&mut pos, self.swa_kv_bytes)?;
            let n_glob = self.cfg.n_global_layers();
            let glob_layer_bytes = kv_len * self.kv_slot_bytes;
            let mut glob_slices = Vec::with_capacity(n_glob);
            for _ in 0..n_glob {
                glob_slices.push(take(&mut pos, glob_layer_bytes)?);
            }
            let n_saved = read_u64(&mut pos)? as usize;
            ensure!(n_saved >= 1 && n_saved <= self.prefix_slots.len(), "{n_saved} slots");
            struct ParsedSlot<'a> {
                kind: AnchorKind,
                tick: u64,
                tokens: Vec<u32>,
                swa_copy: &'a [u8],
            }
            let mut parsed = Vec::with_capacity(n_saved);
            for _ in 0..n_saved {
                let kind = match read_u64(&mut pos)? {
                    0 => AnchorKind::GenEnd,
                    1 => AnchorKind::Periodic,
                    2 => AnchorKind::Structural,
                    3 => AnchorKind::PromptEnd,
                    4 => AnchorKind::PinnedBase,
                    k => bail!("anchor kind {k}"),
                };
                let s_tick = read_u64(&mut pos)?;
                let s_len = read_u64(&mut pos)? as usize;
                ensure!(
                    s_len >= prefix_cache::MIN_ANCHOR_LEN && s_len <= kv_len,
                    "slot len {s_len} > {kv_len}"
                );
                let tokens: Vec<u32> = take(&mut pos, s_len * 4)?
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let swa_copy = take(&mut pos, self.swa_kv_bytes)?;
                parsed.push(ParsedSlot { kind, tick: s_tick, tokens, swa_copy });
            }
            ensure!(pos == bytes.len(), "{} trailing bytes", bytes.len() - pos);

            gpu.write_buf(&self.keep[self.i_kv_swa], swa_live)?;
            let glob_stride = self.ctx as u64 * self.kv_slot_bytes as u64;
            for (l, data) in glob_slices.iter().enumerate() {
                gpu.write_buf_at(&self.keep[self.i_kv_glob], l as u64 * glob_stride, data)?;
            }
            for ps in &mut self.prefix_slots {
                ps.tokens.clear();
                ps.last_used_tick = 0;
            }
            for (i, ps_in) in parsed.into_iter().enumerate() {
                let dst = self.prefix_slots[i].i_swa_kv_copy;
                gpu.write_buf(&self.keep[dst], ps_in.swa_copy)?;
                let ps = &mut self.prefix_slots[i];
                ps.tokens = ps_in.tokens;
                ps.kind = ps_in.kind;
                ps.last_used_tick = ps_in.tick;
            }
            self.gpu_kv_tokens = gpu_kv_tokens;
            self.tok_hist = tok_hist;
            self.prefix_tick = tick;
            Ok((kv_len, n_saved))
        })();

        match res {
            Ok((kv_len, n_saved)) => {
                eprintln!(
                    "Flint: restored kv snapshot {} ({kv_len} tokens, {n_saved} slots, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / (1u64 << 20) as f64,
                    t0.elapsed().as_secs_f64() * 1e3
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Flint: kv snapshot {} ignored: {e:#}", path.display());
                Ok(false)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_prefill(
        cfg: &FlintConfig,
        gpu: &Gpu,
        keep: &[Buf],
        layers: &[FlLayerW],
        ctx: u32,
        swa_ring_len: u32,
        kv_q8: bool,
        n_cap: usize,
        i_dummy: usize,
        i_tab: usize,
        i_h_m1: usize,
        i_kv_swa: usize,
        i_kv_glob: usize,
        i_out_norm: usize,
        w_out: &FlDenseW,
        vocab: usize,
    ) -> Result<FlPrefill> {
        let e = cfg.n_embd as usize;
        let nh = cfg.n_head as usize;
        let nkv = cfg.n_kv as usize;
        let hd = cfg.head_dim as usize;
        let n_ff = cfg.n_ff as usize;
        let n_exp = cfg.n_expert as usize;
        let k_exp = cfg.n_expert_used as usize;
        let n_ff_exp = cfg.n_ff_exp as usize;
        let n_ff_sh = cfg.n_ff_shexp as usize;
        let n_swa_win = cfg.n_swa as usize;
        let eps = cfg.rms_eps;
        let d = &keep[i_dummy];

        let mut bufs: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let i_pf_frame = alloc_f32(&mut bufs, gpu, (8 + n_cap + PF_MAX_SEGS * 4).max(36))?;
        let batch_sk = 4u32;
        let i_b_part_o = alloc_f32(&mut bufs, gpu, 16 * batch_sk as usize * nh * hd)?;
        let i_b_part_ml = alloc_f32(&mut bufs, gpu, 16 * batch_sk as usize * nh * 2)?;
        let i_pf_h = alloc_f32(&mut bufs, gpu, n_cap * e)?;
        let i_pf_xn_f16 = alloc_bytes(&mut bufs, gpu, (n_cap * e * 2) as u64)?;
        let i_pf_q = alloc_f32(&mut bufs, gpu, n_cap * nh * hd)?;
        let i_pf_k = alloc_f32(&mut bufs, gpu, n_cap * (nkv * hd).max(n_ff_sh))?;
        let i_pf_v = alloc_f32(&mut bufs, gpu, n_cap * (nkv * hd).max(n_ff_sh))?;
        let i_pf_sub = alloc_f32(&mut bufs, gpu, n_cap * e)?; // attn_out / dense_down / sh_down
        // Unioned scratch:
        // The last FFN finishes before the verification head. Reuse its scratch
        // rather than pinning a separate [window, vocab] logits allocation.
        let ver_cap = std::env::var("FLINT_SPEC_WINDOW").ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32).clamp(32, 256).min(n_cap);
        let ffn_words = (n_cap * n_ff).max(n_cap * k_exp * e / 2);
        let i_big0 = alloc_f32(&mut bufs, gpu, ffn_words.max(ver_cap * vocab))?;
        // big1: dense up [n_cap, 6144] f32 | moe_gate_f16 [n_cap*6, 512] f16
        let i_big1 = alloc_f32(&mut bufs, gpu, (n_cap * n_ff).max(n_cap * k_exp * n_ff_exp / 2))?;
        // med0: attn_f16 [n_cap, 4096] f16 | dense_mid_f16 [n_cap, 6144] f16 | moe_mid_f16 [n_cap*6, 512] f16
        let i_med0 = alloc_bytes(&mut bufs, gpu, (n_cap * (nh * hd).max(n_ff).max(k_exp * n_ff_exp) * 2) as u64)?;
        let i_sh_mid_f16 = alloc_bytes(&mut bufs, gpu, (n_cap * n_ff_sh * 2) as u64)?;
        let i_router = alloc_f32(&mut bufs, gpu, n_cap * n_exp)?;
        let i_exp_ids = alloc_f32(&mut bufs, gpu, n_cap * k_exp)?;
        let i_exp_rw = alloc_f32(&mut bufs, gpu, n_cap * k_exp)?;
        let i_sslots = alloc_f32(&mut bufs, gpu, n_cap * k_exp)?;
        let i_inv_slots = alloc_f32(&mut bufs, gpu, n_cap * k_exp)?;
        let max_tiles_cap = n_exp + (n_cap * k_exp) / 32 + 1;
        let i_ttab = alloc_f32(&mut bufs, gpu, 1 + max_tiles_cap * 3)?;

        let mut steps = Vec::with_capacity(600);
        let is_rdna3 = gpu.coopmat.f16_m == 16;
        let add_mm = |steps: &mut Vec<FlPfStep>,
                      pipes: &mut Vec<Pipe>,
                      w: &FlDenseW,
                      x_buf: &Buf,
                      y_buf: &Buf,
                      bm: u32,
                      bn: u32,
                      bm_lg: u32,
                      bn_lg: u32,
                      bar: bool|
         -> Result<()> {
            let (bm, bn, bm_lg, bn_lg) = if cfg!(target_os = "macos") {
                // On Apple Silicon, 64x64 (WG=128, 10 KiB SLM) runs 3-4 staggered WGs/core,
                // hiding dequantization barriers to reach 93-96% of hardware matrix clock peak!
                (bm.min(64), bn.min(64), bm_lg.min(64), bn_lg.min(64))
            } else {
                (bm, bn, bm_lg, bn_lg)
            };
            let fmt = w.mm_fmt()?;
            let ws_buf = if w.canon == Canonical::Nvfp4 { &keep[w.i_ws] } else { &keep[i_tab] };
            // Use 2x-throughput hardware FP16 accumulators on NVFP4 (prescaled w_scale*32) and F16!
            let f16_acc = matches!(w.canon, Canonical::Nvfp4 | Canonical::F16);
            let pi = push_pipe(pipes, pipe_q4_mm_acc(gpu, fmt, true, 0, bm, bn, f16_acc, &keep[w.ci], &keep[w.pi], x_buf, y_buf, ws_buf, d)?);
            let pi_lg = if bm_lg != bm || bn_lg != bn {
                push_pipe(pipes, pipe_q4_mm_acc(gpu, fmt, true, 0, bm_lg, bn_lg, f16_acc, &keep[w.ci], &keep[w.pi], x_buf, y_buf, ws_buf, d)?)
            } else {
                pi
            };
            // Ultra-light `BM=64, BN=16` Wave32 WMMA tile (`RM=1, CN=1` = 8 VGPRs, max occupancy!) for `c=2..16` batched decode!
            let pi_b16 = if is_rdna3 {
                push_pipe(pipes, pipe_q4_mm_acc(gpu, fmt, true, 0, 64, 16, false, &keep[w.ci], &keep[w.pi], x_buf, y_buf, ws_buf, d)?)
            } else {
                pi
            };
            steps.push(FlPfStep::Mm { pi, pi_lg, pi_b16, m: w.rows, k: w.k, bm, bn, bm_lg, bn_lg, bar });
            Ok(())
        };

        // Initial layer 0 RMSNorm -> xn_f16
        {
            let p = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RMSNORM_F16, kv_q8, &bufs[i_pf_h], &keep[layers[0].i_attn_norm], &bufs[i_pf_xn_f16], d, d, d, d, d)?);
            steps.push(FlPfStep::Op { pi: p, push: q4_op_push(FL_OP_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0), gx: 1, gy_is_n: true, bar: false });
        }

        for (il, lyr) in layers.iter().enumerate() {
            add_mm(&mut steps, &mut pipes, &lyr.w_q, &bufs[i_pf_xn_f16], &bufs[i_pf_q], 128, 256, 128, 256, true)?;
            add_mm(&mut steps, &mut pipes, &lyr.w_k, &bufs[i_pf_xn_f16], &bufs[i_pf_k], 64, 64, 64, 128, false)?;
            add_mm(&mut steps, &mut pipes, &lyr.w_v, &bufs[i_pf_xn_f16], &bufs[i_pf_v], 64, 64, 64, 128, false)?;

            let kv_buf = if lyr.is_swa { i_kv_swa } else { i_kv_glob };
            let kv_len = if lyr.is_swa { swa_ring_len } else { ctx };
            let p_qkr = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_QK_NORM_ROPE_KV, kv_q8, &bufs[i_pf_q], &bufs[i_pf_k], &bufs[i_pf_v], &keep[lyr.i_qk_norms], &keep[kv_buf], &bufs[i_pf_frame], d, d)?);
            steps.push(FlPfStep::Op {
                pi: p_qkr,
                push: q4_op_push(FL_OP_QK_NORM_ROPE_KV, lyr.kv_slot, kv_len, nh as u32, nkv as u32, u32::from(lyr.use_rope), eps, cfg.rope_base),
                gx: ((nh + nkv) as u32).div_ceil(2),
                gy_is_n: true,
                bar: true,
            });

            let p_fa = push_pipe(&mut pipes, pipe_flint_attn(gpu, 2, kv_q8, &bufs[i_pf_q], &keep[kv_buf], &keep[lyr.i_sinks], &bufs[i_med0], &bufs[i_pf_frame])?);
            let b_p0 = push_pipe(&mut pipes, pipe_flint_attn(gpu, 0, kv_q8, &bufs[i_pf_q], &keep[kv_buf], &bufs[i_b_part_o], &bufs[i_b_part_ml], &bufs[i_pf_frame])?);
            let b_p1 = push_pipe(&mut pipes, pipe_flint_attn(gpu, 3, kv_q8, &keep[lyr.i_sinks], &bufs[i_b_part_o], &bufs[i_b_part_ml], &bufs[i_med0], d)?);
            let n_pool = if lyr.is_swa { cfg.n_swa_layers() as u32 } else { cfg.n_global_layers() as u32 };
            steps.push(FlPfStep::Attn { pi: p_fa, b_p0, b_p1, kv_slot: lyr.kv_slot, kv_len, n_swa: if lyr.is_swa { n_swa_win as u32 } else { 0 }, n_pool, bar: true });

            add_mm(&mut steps, &mut pipes, &lyr.w_o, &bufs[i_med0], &bufs[i_pf_sub], 128, 256, 128, 256, true)?;

            let p_rn = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_F16, kv_q8, &bufs[i_pf_h], &bufs[i_pf_sub], &keep[lyr.i_ffn_norm], &bufs[i_pf_xn_f16], d, d, d, d)?);
            steps.push(FlPfStep::Op { pi: p_rn, push: q4_op_push(FL_OP_RES_ADD_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0), gx: 1, gy_is_n: true, bar: true });

            let has_next = il + 1 < layers.len();
            let next_norm = if has_next { &keep[layers[il + 1].i_attn_norm] } else { d };
            match &lyr.ffn {
                FlFfnW::Dense { w_gate, w_up, w_down } => {
                    add_mm(&mut steps, &mut pipes, w_gate, &bufs[i_pf_xn_f16], &bufs[i_big0], 128, 256, 128, 256, true)?;
                    add_mm(&mut steps, &mut pipes, w_up, &bufs[i_pf_xn_f16], &bufs[i_big1], 128, 256, 128, 256, false)?;
                    let p_sw = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_SWIGLU_F16, kv_q8, &bufs[i_big0], &bufs[i_big1], &bufs[i_med0], d, d, d, d, d)?);
                    steps.push(FlPfStep::Op { pi: p_sw, push: q4_op_push(FL_OP_SWIGLU_F16, n_ff as u32, 0, 0, 0, 0, 0.0, 0.0), gx: ((n_ff / 2) as u32).div_ceil(256), gy_is_n: true, bar: true });
                    add_mm(&mut steps, &mut pipes, w_down, &bufs[i_med0], &bufs[i_pf_sub], 128, 256, 128, 256, true)?;
                    if has_next {
                        let p_r2 = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RES_ADD_RMSNORM_F16, kv_q8, &bufs[i_pf_h], &bufs[i_pf_sub], next_norm, &bufs[i_pf_xn_f16], d, d, d, d)?);
                        steps.push(FlPfStep::Op { pi: p_r2, push: q4_op_push(FL_OP_RES_ADD_RMSNORM_F16, e as u32, 0, 0, 0, 0, eps, 0.0), gx: 1, gy_is_n: true, bar: true });
                    }
                }
                FlFfnW::Moe { w_router, w_gate_exps, w_up_exps, w_down_exps, w_sh_gate, w_sh_up, w_sh_down } => {
                    add_mm(&mut steps, &mut pipes, w_router, &bufs[i_pf_xn_f16], &bufs[i_router], 64, 64, 64, 128, true)?;
                    add_mm(&mut steps, &mut pipes, w_sh_gate, &bufs[i_pf_xn_f16], &bufs[i_pf_k], 64, 64, 64, 128, false)?;
                    add_mm(&mut steps, &mut pipes, w_sh_up, &bufs[i_pf_xn_f16], &bufs[i_pf_v], 64, 64, 64, 128, false)?;

                    let p_top = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_ROUTER_SIGMOID_TOP6, kv_q8, &bufs[i_router], d, d, &bufs[i_exp_ids], &bufs[i_exp_rw], d, d, d)?);
                    steps.push(FlPfStep::Op { pi: p_top, push: q4_op_push(FL_OP_ROUTER_SIGMOID_TOP6, n_exp as u32, k_exp as u32, 0, 0, 0, cfg.expert_weights_scale, 0.0), gx: 1, gy_is_n: true, bar: true });
                    let p_shsw = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_SWIGLU_F16, kv_q8, &bufs[i_pf_k], &bufs[i_pf_v], &bufs[i_sh_mid_f16], d, d, d, d, d)?);
                    steps.push(FlPfStep::Op { pi: p_shsw, push: q4_op_push(FL_OP_SWIGLU_F16, n_ff_sh as u32, 0, 0, 0, 0, 0.0, 0.0), gx: ((n_ff_sh / 2) as u32).div_ceil(256), gy_is_n: true, bar: false });

                    let p_sort = push_pipe(&mut pipes, pipe_q4_pf_op(gpu, PF_OP_MOE_SORT_TILES, &bufs[i_exp_ids], &bufs[i_sslots], &bufs[i_inv_slots], &bufs[i_ttab], d, d)?);
                    steps.push(FlPfStep::MoeSort { pi: p_sort, k_exp: k_exp as u32, n_exp: n_exp as u32, bar: true });
                    add_mm(&mut steps, &mut pipes, w_sh_down, &bufs[i_sh_mid_f16], &bufs[i_pf_sub], 64, 64, 64, 256, false)?;

                    // FP32 accumulators beat F16_ACC by 17.5 ms on weight-dequant-bound MoE (zero epilogue barrier!)
                    let moe_f16 = false;
                    let ws_g = if w_gate_exps.canon == Canonical::Nvfp4 { &keep[w_gate_exps.i_ws] } else { &keep[i_tab] };
                    let ws_u = if w_up_exps.canon == Canonical::Nvfp4 { &keep[w_up_exps.i_ws] } else { &keep[i_tab] };
                    let ws_d = if w_down_exps.canon == Canonical::Nvfp4 { &keep[w_down_exps.i_ws] } else { &keep[i_tab] };
                    let pg32 = push_pipe(&mut pipes, pipe_q4_moe_mm_ws_acc(gpu, 0, w_gate_exps.moe_fmt()?, 32, true, moe_f16, &keep[w_gate_exps.ci], &keep[w_gate_exps.pi], &bufs[i_pf_xn_f16], &bufs[i_sslots], &bufs[i_ttab], d, &bufs[i_big1], ws_g)?);
                    let pg64 = push_pipe(&mut pipes, pipe_q4_moe_mm_ws_acc(gpu, 0, w_gate_exps.moe_fmt()?, 64, true, moe_f16, &keep[w_gate_exps.ci], &keep[w_gate_exps.pi], &bufs[i_pf_xn_f16], &bufs[i_sslots], &bufs[i_ttab], d, &bufs[i_big1], ws_g)?);
                    let pu32 = push_pipe(&mut pipes, pipe_q4_moe_mm_ws_acc(gpu, 1, w_up_exps.moe_fmt()?, 32, true, moe_f16, &keep[w_up_exps.ci], &keep[w_up_exps.pi], &bufs[i_pf_xn_f16], &bufs[i_sslots], &bufs[i_ttab], &bufs[i_big1], &bufs[i_med0], ws_u)?);
                    let pu64 = push_pipe(&mut pipes, pipe_q4_moe_mm_ws_acc(gpu, 1, w_up_exps.moe_fmt()?, 64, true, moe_f16, &keep[w_up_exps.ci], &keep[w_up_exps.pi], &bufs[i_pf_xn_f16], &bufs[i_sslots], &bufs[i_ttab], &bufs[i_big1], &bufs[i_med0], ws_u)?);
                    let pd32 = push_pipe(&mut pipes, pipe_q4_moe_mm_ws_acc(gpu, 2, w_down_exps.moe_fmt()?, 32, true, moe_f16, &keep[w_down_exps.ci], &keep[w_down_exps.pi], &bufs[i_med0], &bufs[i_sslots], &bufs[i_ttab], &bufs[i_exp_rw], &bufs[i_big0], ws_d)?);
                    let pd64 = push_pipe(&mut pipes, pipe_q4_moe_mm_ws_acc(gpu, 2, w_down_exps.moe_fmt()?, 64, true, moe_f16, &keep[w_down_exps.ci], &keep[w_down_exps.pi], &bufs[i_med0], &bufs[i_sslots], &bufs[i_ttab], &bufs[i_exp_rw], &bufs[i_big0], ws_d)?);
                    steps.push(FlPfStep::Moe { pi32: pg32, pi64: pg64, m: n_ff_exp as u32, k: e as u32, k_exp: k_exp as u32, bar: true });
                    steps.push(FlPfStep::Moe { pi32: pu32, pi64: pu64, m: n_ff_exp as u32, k: e as u32, k_exp: k_exp as u32, bar: true });
                    steps.push(FlPfStep::Moe { pi32: pd32, pi64: pd64, m: e as u32, k: n_ff_exp as u32, k_exp: k_exp as u32, bar: true });

                    let p_mc = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_MOE_SHEXP_COMBINE_NORM_F16, kv_q8, &bufs[i_big0], &bufs[i_pf_sub], &bufs[i_inv_slots], &bufs[i_pf_h], next_norm, &bufs[i_pf_xn_f16], d, d)?);
                    steps.push(FlPfStep::Op { pi: p_mc, push: q4_op_push(FL_OP_MOE_SHEXP_COMBINE_NORM_F16, e as u32, k_exp as u32, u32::from(has_next), 0, 0, eps, 0.0), gx: 1, gy_is_n: true, bar: true });
                }
            }
        }

        let p_cp = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_COPY_LAST, kv_q8, &bufs[i_pf_h], &keep[i_h_m1], d, d, d, d, d, d)?);
        steps.push(FlPfStep::CopyLast { pi: p_cp, n_embd: e as u32, bar: true });

        // Burst verification head: final RMSNorm_F16 + tiled LM head + multi-row argmax.
        let i_ver_logits = i_big0;
        let i_ver_argmax = alloc_f32(&mut bufs, gpu, ver_cap)?;
        let ver_norm_pi = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_RMSNORM_F16, kv_q8, &bufs[i_pf_h], &keep[i_out_norm], &bufs[i_pf_xn_f16], d, d, d, d, d)?);
        let ver_out_ws = if w_out.canon == Canonical::Nvfp4 { &keep[w_out.i_ws] } else { &keep[i_tab] };
        let ver_out_pi = push_pipe(&mut pipes, pipe_q4_mm_acc(gpu, w_out.mm_fmt()?, true, 0, 128, 32, false, &keep[w_out.ci], &keep[w_out.pi], &bufs[i_pf_xn_f16], &bufs[i_ver_logits], ver_out_ws, d)?);
        let ver_am_pi = push_pipe(&mut pipes, pipe_flint_op(gpu, FL_OP_ARGMAX_ROWS, kv_q8, &bufs[i_ver_logits], d, d, &bufs[i_ver_argmax], d, d, d, d)?);

        let attn_bq = if !cfg!(target_os = "macos")
            && (gpu.coopmat.f16_m == 16 || (gpu.coopmat.f16_m != 8 && gpu.subgroup.0 >= 32))
        {
            64u32
        } else {
            32u32
        };
        Ok(FlPrefill {
            pipes,
            bufs,
            steps,
            n_cap,
            chunk_override: None,
            cached_n: 0,
            cached_seg: (0, 0),
            cached_cmd: None,
            i_pf_h,
            i_pf_frame,
            n_head: nh as u32,
            n_kv: nkv as u32,
            hd: hd as u32,
            attn_bq,
            ver_cap,
            ver_norm_pi,
            ver_out_pi,
            ver_am_pi,
            ver_vocab: vocab as u32,
            ver_embd: e as u32,
            ver_eps: eps,
            i_ver_argmax,
            ver_cmds: std::collections::HashMap::new(),
            batch_cmds: std::collections::HashMap::new(),
            batch_sk,
            n_swa_layers: cfg.n_swa_layers() as u32,
            n_glob_layers: cfg.n_global_layers() as u32,
        })
    }

    pub fn num_steps(&self) -> usize {
        self.steps_m1.len()
    }

    fn embed_token(&self, tok: u32, out: &mut [f32]) {
        let row = &self.emb_bytes[tok as usize * self.emb_row_bytes..(tok as usize + 1) * self.emb_row_bytes];
        dequant_row(self.emb_canon, row, out);
    }

    pub fn reset_state(&mut self) {
        self.clear_live_state();
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.kind = prefix_cache::AnchorKind::GenEnd;
            ps.last_used_tick = 0;
        }
    }

    /// Drop the live sequence shadows, keeping `prefix_slots[].tokens` so the next miss report
    /// can still attribute against the anchors this engine saved.
    fn clear_live_state(&mut self) {
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.last_prefix_hit = 0;
    }

    fn record_kv_written(&mut self, pos0: usize, toks: &[u32]) {
        if self.gpu_kv_tokens.len() > pos0 {
            self.gpu_kv_tokens.truncate(pos0);
        }
        if self.gpu_kv_tokens.len() == pos0 {
            self.gpu_kv_tokens.extend_from_slice(toks);
        }
    }

    fn has_valid_pre_gen_end(&self, total_end: usize) -> bool {
        self.prompt_hints
            .pre_gen_end
            .is_some_and(|p| p >= prefix_cache::MIN_ANCHOR_LEN && p < total_end)
    }

    /// Snapshot the 18.6 MiB SWA-513 ring (~0.2 ms GPU->GPU copy) so multi-turn prefix reuse is 100% exact.
    pub fn save_prefix_ckpt(&mut self, gpu: &Gpu) -> Result<()> {
        self.save_prefix_ckpt_with_kind(gpu, prefix_cache::AnchorKind::PromptEnd)
    }

    fn save_prefix_ckpt_with_kind(&mut self, gpu: &Gpu, kind: prefix_cache::AnchorKind) -> Result<()> {
        let Some(slot_idx) = choose_flint_prefix_slot(
            &self.prefix_slots,
            &self.gpu_kv_tokens,
            &self.tok_hist,
            kind,
        ) else {
            return Ok(());
        };
        let exact_same = self.prefix_slots[slot_idx].tokens == self.tok_hist;
        if !exact_same {
            let dst_buf = self.prefix_slots[slot_idx].i_swa_kv_copy;
            gpu.run_items(&[Item::Copy(&self.keep[self.i_kv_swa], 0, &self.keep[dst_buf], 0, self.swa_kv_bytes as u64)], 1)?;
        }
        self.prefix_tick = self.prefix_tick.wrapping_add(1);
        let ps = &mut self.prefix_slots[slot_idx];
        if !exact_same {
            ps.tokens.clear();
            ps.tokens.extend_from_slice(&self.tok_hist);
            ps.kind = kind;
        } else {
            ps.kind = ps.kind.max(kind);
        }
        ps.last_used_tick = self.prefix_tick;
        Ok(())
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    pub fn reusable_prefix_len(&self, prompt: &[u32]) -> usize {
        self.prefix_slots
            .iter()
            .filter(|ps| {
                let l = ps.tokens.len();
                l > 0
                    && l < prompt.len()
                    && prompt[..l] == ps.tokens[..l]
                    && self.gpu_kv_tokens.len() >= l
                    && self.gpu_kv_tokens[..l] == ps.tokens[..l]
            })
            .map(|ps| ps.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Restore longest matching prefix `< prompt.len()` (~0.2 ms), or cold-reset. Returns matched length `L`.
    pub fn restore_prefix_or_reset(&mut self, gpu: &Gpu, prompt: &[u32]) -> Result<usize> {
        self.restore_prefix_or_reset_ex(gpu, prompt, false)
    }

    pub fn restore_prefix_or_reset_ex(&mut self, gpu: &Gpu, prompt: &[u32], allow_exact_state_only: bool) -> Result<usize> {
        let mut best: Option<(usize, usize)> = None;
        let mut had_kv_evicted = false;
        for (si, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || if allow_exact_state_only { l > prompt.len() } else { l >= prompt.len() } { continue; }
            if prompt[..l] != ps.tokens[..l] { continue; }
            if self.gpu_kv_tokens.len() < l || self.gpu_kv_tokens[..l] != ps.tokens[..l] {
                had_kv_evicted = true;
                continue;
            }
            if best.map(|(_, bl)| l > bl).unwrap_or(true) {
                best = Some((si, l));
            }
        }
        let restored = best.map(|(_, l)| l).unwrap_or(0);
        self.last_prefix_report = prefix_cache::build_simple_report(
            prompt,
            restored,
            self.prefix_slots.iter().map(|s| s.tokens.as_slice()),
            false,
            had_kv_evicted && restored == 0,
            false,
        );
        let Some((si, l)) = best else {
            self.clear_live_state();
            return Ok(0);
        };
        let src_buf = self.prefix_slots[si].i_swa_kv_copy;
        gpu.run_items(&[Item::Copy(&self.keep[src_buf], 0, &self.keep[self.i_kv_swa], 0, self.swa_kv_bytes as u64)], 1)?;
        self.prefix_tick = self.prefix_tick.wrapping_add(1);
        self.prefix_slots[si].last_used_tick = self.prefix_tick;
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.gpu_kv_tokens.truncate(l);
        self.last_prefix_hit = l;
        Ok(l)
    }

    pub fn step(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, f64)> {
        self.step_cmd(gpu, tok, pos, None)
    }

    fn step_cmd(&mut self, gpu: &Gpu, tok: u32, pos: u32, tapped: Option<&RecordedCmd>) -> Result<(u32, f64)> {
        if pos >= self.ctx {
            bail!("pos {pos} exceeds ctx {}", self.ctx);
        }
        let mut emb = vec![0.0f32; self.cfg.n_embd as usize];
        self.embed_token(tok, &mut emb);
        gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&emb))?;
        let frame = [pos, 0u32, 0u32, 1u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        let secs = gpu.submit_recorded(tapped.unwrap_or(&self.cmd_m1))?;
        let mut out_tok = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out_tok))?;
        if self.tok_hist.len() <= pos as usize {
            self.tok_hist.resize(pos as usize + 1, 0);
        }
        self.tok_hist[pos as usize] = tok;
        self.record_kv_written(pos as usize, &[tok]);
        Ok((out_tok[0], secs))
    }

    /// Measure neural proposals against the exact scalar target, not the FP16 prefill verifier.
    pub fn benchmark_dflash(&mut self, gpu: &Gpu, g: &Gguf, sc: &Sidecar, path: &std::path::Path, prompt: &[u32], n: usize) -> Result<()> {
        use std::time::Instant;
        anyhow::ensure!(self.cfg.n_layer == 49 && self.cfg.n_embd == 2048 && self.cfg.vocab_size == 150144,
            "expected Flint v1.1 target");
        anyhow::ensure!(!prompt.is_empty() && n >= 2 && prompt.len().saturating_add(n) <= self.ctx as usize,
            "DFlash2 requires a prompt and at least two output tokens fitting the context");
        let mut draft = crate::qwen4_dflash2_gpu::Qwen4DFlash2Gpu::open(path, g, sc, gpu, 8)?;
        let h = &self.keep[self.i_h];
        let pack = pipe_q4_op(gpu, Q4_OP_PACK_TAP_F16, 1, h, draft.taps_buf(), h, h, h, h)?;
        let e = self.cfg.n_embd;
        let layers = &draft.cfg.target_layers;
        let pushes: Vec<_> = (0..layers.len() as u32).map(|i| {
            q4_op_push(Q4_OP_PACK_TAP_F16, e, layers.len() as u32 * e, i * e, 0, 0, 0.0, 0.0)
        }).collect();
        let record = |width: u32| -> Result<RecordedCmd> {
            let mut items = Vec::new();
            for (idx, FlStep(pi, push, x, y, bar)) in self.steps_m1.iter().enumerate() {
                // GGUF lists layer inputs (6 = residual after zero-based layer 5).
                if let Some(i) = layers.iter().position(|&l| self.layer_starts[l] == idx) {
                    items.push(Item::Dispatch2(&pack, &pushes[i], e.div_ceil(512), width, true));
                }
                // Dense projections share weights. All other steps index tokens along Y.
                let dense = self.verify_pipes.get(pi).filter(|_| width > 1);
                let gy = if dense.is_some() { *y } else { *y * width };
                items.push(Item::Dispatch2(dense.unwrap_or(&self.pipes[*pi]), push, *x, gy, *bar));
            }
            Ok(gpu.record_items(&items)?)
        };
        let tapped = record(1)?;
        let batch = self.verify_width as usize;
        let verify = if batch == 1 { None } else { Some(record(self.verify_width)?) };
        self.reset_state();
        let mut next = 0;
        for (pos, &tok) in prompt.iter().enumerate() {
            next = self.step(gpu, tok, pos as u32)?.0;
        }
        let mut reference = vec![next];
        let start = Instant::now();
        for pos in prompt.len()..prompt.len() + n - 1 {
            next = self.step(gpu, next, pos as u32)?.0;
            reference.push(next);
        }
        let scalar_s = start.elapsed().as_secs_f64();
        let continuation_pos = (prompt.len() + n - 1) as u32;
        let continuation = self.step_logits(gpu, next, continuation_pos)?.1;
        self.reset_state();
        draft.reset_state(gpu)?;
        draft.observe_tokens(gpu, sc, prompt)?;
        // Calibrate from prompt steps, never from the reference continuation.
        let mut costs = [0.0; 8];
        for (pos, &tok) in prompt.iter().enumerate() {
            (next, costs[pos % 8]) = self.step_cmd(gpu, tok, pos as u32, Some(&tapped))?;
            draft.commit_staged_taps(gpu, 1, pos as u32)?;
        }
        anyhow::ensure!(next == reference[0], "tapped prompt diverged");
        let mut emb = vec![0.0; e as usize];
        let mut embeddings = vec![0.0; batch * e as usize];
        let mut verify_secs = 0.0;
        let mut batches = 0;
        let mut block = Vec::new();
        let mut emitted = 1;
        let mut stats = FlintSpecStats::default();
        let samples = &mut costs[..prompt.len().min(8)];
        samples.sort_by(f64::total_cmp);
        let native_step = samples[samples.len() / 2];
        let mut native_tail = 0;
        let mut draft_s = 0.0;
        let start = Instant::now();
        let mut previous_loss = 0.0;
        while emitted < n {
            let begin = Instant::now();
            self.embed_token(next, &mut emb);
            let pos = (prompt.len() + emitted - 1) as u32;
            draft.propose_block(gpu, next, &emb, pos, &mut block)?;
            draft_s += begin.elapsed().as_secs_f64();
            stats.passes += 1;
            let width = block.len().min(n - emitted);
            stats.drafted += width.saturating_sub(1);
            let mut i = 0;
            while i < width {
                let p = pos + i as u32;
                let mut pred = [0u32; 4];
                let count = if let Some(cmd) = verify.as_ref().filter(|_| i + batch <= width) {
                    for (&tok, row) in block[i..i + batch].iter().zip(embeddings.chunks_mut(e as usize)) {
                        self.embed_token(tok, row);
                    }
                    gpu.write_buf(&self.keep[self.i_h], bytemuck::cast_slice(&embeddings))?;
                    gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&[p, 0, 0, self.verify_width]))?;
                    verify_secs += gpu.submit_recorded(cmd)?;
                    batches += 1;
                    gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred[..batch]))?;
                    batch
                } else {
                    pred[0] = self.step_cmd(gpu, next, p, Some(&tapped))?.0;
                    1
                };
                // Causal steps overwrite rejected KV rows before reading them. Commit only consumed taps.
                let mut used = 0;
                let mut rejected = false;
                for &token in &pred[..count] {
                    anyhow::ensure!(token == reference[emitted], "verification mismatch at {emitted}: got {token}, expected {}", reference[emitted]);
                    next = token;
                    emitted += 1;
                    used += 1;
                    if i + used == width { break; }
                    if token != block[i + used] { rejected = true; break; }
                    stats.accepted += 1;
                }
                let begin = Instant::now();
                draft.commit_staged_taps(gpu, used, p)?;
                draft.observe_tokens(gpu, sc, &block[i..i + used])?;
                draft_s += begin.elapsed().as_secs_f64();
                i += used;
                if rejected { break; }
            }
            if self.adaptive && stats.passes % 8 == 0 {
                let loss = start.elapsed().as_secs_f64() / native_step - (emitted - 1) as f64;
                if stop_drafting(stats.passes, loss, loss - previous_loss) {
                    native_tail = n - emitted;
                    while emitted < n {
                        let p = (prompt.len() + emitted - 1) as u32;
                        next = self.step(gpu, next, p)?.0;
                        anyhow::ensure!(next == reference[emitted], "native fallback mismatch at {emitted}");
                        emitted += 1;
                    }
                }
                previous_loss = loss;
            }
        }
        let wall = start.elapsed().as_secs_f64();
        if self.adaptive { println!("native_tail={native_tail} prompt_step={:.2} ms", native_step * 1000.0); }
        // Compare all next-step logits outside the timer to catch stale or rejected KV rows.
        let resumed = self.step_logits(gpu, next, continuation_pos)?.1;
        anyhow::ensure!(resumed == continuation, "continuation logits differ after verification");
        let mode = match batch { 4 => "Q8 four", 2 => "Q8 pair", _ => "scalar verification" };
        println!("Flint DFlash2 {mode}: exact={emitted}/{n} rounds={} accepted={}/{} scalar={:.2} t/s wall={:.2} t/s draft+commit={:.2} ms/round",
            stats.passes, stats.accepted, stats.drafted, (n-1) as f64 / scalar_s, (n-1) as f64 / wall, 1000.0 * draft_s / stats.passes as f64);
        if verify.is_some() {
            let unit = if batch == 4 { "quad" } else { "pair" };
            println!("Q8 {unit}s={batches} continuation=exact GPU={:.2} ms/{unit}", verify_secs * 1000.0 / batches.max(1) as f64);
            self.reset_state();
            return Ok(());
        }
        // Isolate the existing batched verifier with perfect proposals. Never emit its predictions.
        if self.prefill.is_some() && n > 8 {
            self.reset_state();
            for (pos, &tok) in prompt.iter().enumerate() { self.step(gpu, tok, pos as u32)?; }
            let mut matches = 0;
            let mut seconds = 0.0;
            let rounds = (n - 1) / 8;
            for i in 0..rounds {
                let j = i * 8;
                let (pred, secs) = self.verify_burst(gpu, &reference[j..j + 8], (prompt.len() + j) as u32)?;
                matches += pred.iter().zip(&reference[j + 1..]).filter(|(a, b)| a == b).count();
                seconds += secs;
            }
            println!("FP16 verifier diagnostic (teacher-forced): matches={matches}/{} GPU={:.2} ms/block",
                rounds * 8, seconds * 1000.0 / rounds as f64);
            self.reset_state();
        }
        Ok(())
    }

    /// `M = 1` step returning `(predicted_next_token, logits[..vocab_size], gpu_secs)` for PPL/NLL.
    pub fn step_logits(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, Vec<f32>, f64)> {
        let (pred, secs) = self.step(gpu, tok, pos)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
        Ok((pred, logits, secs))
    }

    pub fn set_prefill_chunk_cap(&mut self, cap: Option<usize>) {
        if let Some(pf) = self.prefill.as_mut() {
            pf.chunk_override = cap.filter(|&c| c > 0);
        }
    }

    /// Batched XMX Cooperative Matrix prefill returning `(predicted_next_token, gpu_secs)`.
    pub fn prefill_fast(&mut self, gpu: &Gpu, prompt: &[u32]) -> Result<(u32, f64)> {
        self.prefill_fast_inner(gpu, prompt, true, true)
    }

    pub fn prefill_fast_ex(&mut self, gpu: &Gpu, prompt: &[u32], run_out_head: bool) -> Result<(u32, f64)> {
        self.prefill_fast_inner(gpu, prompt, run_out_head, false)
    }

    fn prefill_fast_inner(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        run_out_head: bool,
        save_anchors: bool,
    ) -> Result<(u32, f64)> {
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        let e = self.cfg.n_embd as usize;
        let mut pos = self.tok_hist.len();
        let total_end = pos + prompt.len();
        if total_end > self.ctx as usize {
            bail!("prompt len {} at pos {pos} exceeds ctx {}", prompt.len(), self.ctx);
        }
        let chunk_cap = self.prefill.as_ref().map(|p| p.chunk_override.unwrap_or(p.n_cap).min(p.n_cap)).unwrap_or(1024);
        let targets = if save_anchors {
            plan_flint_prefill_targets(&self.prompt_hints, total_end, pos)
        } else {
            Vec::new()
        };
        let mut next_target_idx = 0usize;
        let mut total_gpu_secs = 0.0f64;
        let mut off = 0usize;
        // Reuse expert weights across the full allocated tile on Metal. Keep
        // Vulkan submissions short for Linux DRM watchdogs. Zero cannot advance.
        let default_cap = if cfg!(target_os = "macos") { chunk_cap } else { 512 };
        let env_cap = std::env::var("FLINT_PF_CHUNK").ok()
            .and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(default_cap);

        while off < prompt.len() {
            cancel::check()?;
            let rem = prompt.len() - off;
            let next_target = targets.get(next_target_idx).copied();
            let step_to_target = next_target.map(|(tp, _)| tp.saturating_sub(pos));
            let eff_rem = match step_to_target {
                Some(d) if d > 0 && d < rem => d,
                _ => rem,
            };
            if self.prefill.is_none() || eff_rem < 8 {
                let (pred, s) = self.step(gpu, prompt[off], pos as u32)?;
                total_gpu_secs += s;
                pos += 1;
                off += 1;
                if let Some((tp, kind)) = next_target {
                    if pos == tp && off < prompt.len() {
                        let _ = self.save_prefix_ckpt_with_kind(gpu, kind);
                        next_anchor_idx_advance(&targets, pos, &mut next_target_idx);
                    }
                }
                if off == prompt.len() {
                    return Ok((pred, total_gpu_secs));
                }
                continue;
            }
            let safe_cap = if pos >= 49152 { env_cap.min(512) } else if pos >= 16384 { env_cap.min(1024) } else { env_cap };
            let chunk_n = eff_rem.min(chunk_cap).min(safe_cap).max(1);
            let slice = &prompt[off..off + chunk_n];
            let mut h_in = vec![0.0f32; chunk_n * e];
            for (mi, &tok) in slice.iter().enumerate() {
                self.embed_token(tok, &mut h_in[mi * e..(mi + 1) * e]);
            }
            {
                let pf = self.prefill.as_mut().unwrap();
                gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&h_in))?;
                let frame = [pos as u32, 0u32, 0u32, chunk_n as u32, 0u32, 0u32, 0u32, 0u32];
                gpu.write_buf(&pf.bufs[pf.i_pf_frame], bytemuck::cast_slice(&frame))?;
                total_gpu_secs += pf.run_chunk(gpu, chunk_n)?;
            }
            self.tok_hist.extend_from_slice(slice);
            self.record_kv_written(pos, slice);
            pos += chunk_n;
            off += chunk_n;
            while let Some(&(tp, kind)) = targets.get(next_target_idx) {
                if pos >= tp {
                    if off < prompt.len() && pos == tp {
                        let _ = self.save_prefix_ckpt_with_kind(gpu, kind);
                    }
                    next_target_idx += 1;
                } else {
                    break;
                }
            }
        }

        if !run_out_head {
            return Ok((0, total_gpu_secs));
        }
        total_gpu_secs += gpu.submit_recorded(&self.cmd_out_head)?;
        let mut pred = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
        Ok((pred[0], total_gpu_secs))
    }

    /// Prime the GPU-resident prefix cache with `prefix` (reused across all questions in a multi-question decision request).
    pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32]) -> Result<usize> {
        if prefix.len() < 16 {
            return Ok(0);
        }
        let hit = self.restore_prefix_or_reset_ex(gpu, prefix, true)?;
        let suffix = &prefix[hit..];
        if !suffix.is_empty() {
            let pos0 = self.tok_hist.len() as u32;
            if self.prefill.is_some() && suffix.len() >= 8 && std::env::var("FLINT_NO_PREFILL").is_err() {
                let _ = self.prefill_fast_ex(gpu, suffix, false)?;
            } else {
                for (i, &tok) in suffix.iter().enumerate() {
                    let _ = self.step(gpu, tok, pos0 + i as u32)?;
                }
            }
            let _ = self.save_prefix_ckpt(gpu);
        }
        Ok(hit)
    }

    /// Single-pass evaluation returning `(final_step_logits[..vocab_size], cached_prefix_tokens)`.
    /// Does not overwrite saved prefix checkpoints so repeated questions over the same `state` hit 100% of the primed prefix.
    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        let hit = self.restore_prefix_or_reset_ex(gpu, ids, false)?;
        let suffix = &ids[hit..];
        let pos0 = self.tok_hist.len() as u32;
        if self.prefill.is_some() && suffix.len() >= 8 && std::env::var("FLINT_NO_PREFILL").is_err() {
            let _ = self.prefill_fast_ex(gpu, suffix, true)?;
        } else {
            for (i, &tok) in suffix.iter().enumerate() {
                let _ = self.step(gpu, tok, pos0 + i as u32)?;
            }
        }
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
        Ok((logits, hit))
    }

    /// Evaluate all `suffixes` sharing `prefix` in packed segmented GPU prefill sub-batches.
    /// Each sub-batch computes logits without mutating prefix SWA checkpoints or prefix global KV `[0..prefix.len())`.
    pub fn eval_logits_batch(&mut self, gpu: &Gpu, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if suffixes.iter().any(|s| s.is_empty()) {
            bail!("empty suffix in eval_logits_batch");
        }
        if prefix.is_empty() || self.prefill.is_none() || std::env::var("FLINT_NO_PREFILL").is_ok() {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_hit = 0usize;
            for suf in suffixes {
                let mut ids = Vec::with_capacity(prefix.len() + suf.len());
                ids.extend_from_slice(prefix);
                ids.extend_from_slice(suf);
                let (logits, h) = self.eval_logits(gpu, &ids)?;
                total_hit += h;
                out.push(logits);
            }
            return Ok((out, total_hit));
        }

        let pos0 = prefix.len();
        if pos0 >= self.ctx as usize || suffixes.iter().any(|s| pos0 + s.len() > self.ctx as usize) {
            bail!("prompt exceeds ctx {}", self.ctx);
        }
        let e = self.cfg.n_embd as usize;
        let vocab = self.cfg.vocab_size as usize;
        let chunk_cap = self.prefill.as_ref().map(|p| p.chunk_override.unwrap_or(p.n_cap).min(p.n_cap)).unwrap_or(1024);
        let default_cap = if cfg!(target_os = "macos") { chunk_cap } else { 512 };
        let env_cap = std::env::var("FLINT_PF_CHUNK").ok()
            .and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(default_cap);
        let safe_cap = if pos0 >= 49152 { env_cap.min(512) } else if pos0 >= 16384 { env_cap.min(1024) } else { env_cap };
        let swa_free = self.swa_ring_len.saturating_sub(self.cfg.n_swa as usize);
        // Keep `use_bn64 == false` (< 384) and SWA suffix write span within `swa_ring_len - n_swa` so prefix SWA slots never wrap.
        let eff_chunk_cap = chunk_cap.min(safe_cap).min(swa_free).min(383).min(self.ctx as usize - pos0);

        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut cur_sub: Vec<usize> = Vec::new();
        let mut cur_toks = 0usize;
        let mut batches: Vec<Vec<usize>> = Vec::new();
        let mut seq_indices: Vec<usize> = Vec::new();
        for (i, suf) in suffixes.iter().enumerate() {
            if eff_chunk_cap == 0 || suf.len() > eff_chunk_cap {
                seq_indices.push(i);
                continue;
            }
            if !cur_sub.is_empty() && (cur_toks + suf.len() > eff_chunk_cap || cur_sub.len() >= PF_MAX_SEGS) {
                batches.push(std::mem::take(&mut cur_sub));
                cur_toks = 0;
            }
            cur_toks += suf.len();
            cur_sub.push(i);
        }
        if !cur_sub.is_empty() {
            batches.push(cur_sub);
        }

        let multi_batches: Vec<Vec<usize>> = batches
            .into_iter()
            .filter_map(|b| {
                let sub_n: usize = b.iter().map(|&qi| suffixes[qi].len()).sum();
                if b.len() == 1 || sub_n < 8 {
                    seq_indices.extend(b);
                    None
                } else {
                    Some(b)
                }
            })
            .collect();

        let mut total_cached = 0usize;
        if !multi_batches.is_empty() {
            // Prime/restore prefix ONCE before running all segmented sub-batches so even `< 16`-token
            // prefixes (which skip checkpoint storage) do not cold-reset between sub-batches.
            if self.tok_hist.as_slice() != prefix || self.gpu_kv_tokens.as_slice() != prefix {
                let hit = self.restore_prefix_or_reset_ex(gpu, prefix, true)?;
                if hit < pos0 {
                    let p_suf = &prefix[hit..];
                    let p0 = self.tok_hist.len() as u32;
                    if p_suf.len() >= 8 {
                        let _ = self.prefill_fast_ex(gpu, p_suf, false)?;
                    } else {
                        for (i, &tok) in p_suf.iter().enumerate() {
                            let _ = self.step(gpu, tok, p0 + i as u32)?;
                        }
                    }
                    let _ = self.save_prefix_ckpt(gpu);
                }
            }
            for batch in multi_batches {
                let sub_n: usize = batch.iter().map(|&qi| suffixes[qi].len()).sum();

            let n_segs = batch.len() as u32;
            let mut h_in = vec![0.0f32; sub_n * e];
            let mut frame = vec![0u32; 8 + sub_n + batch.len() * 4];
            frame[0] = pos0 as u32;
            frame[3] = (sub_n as u32) | 0x4000_0000u32;
            frame[5] = n_segs;
            frame[6] = (8 + sub_n) as u32;

            let mut cur_off = 0usize;
            let mut max_seg_len = 0u32;
            let mut seg_last_tok = Vec::with_capacity(batch.len());
            for (si, &qi) in batch.iter().enumerate() {
                let suf = suffixes[qi];
                for (ti, &tok) in suf.iter().enumerate() {
                    let g_tok = cur_off + ti;
                    self.embed_token(tok, &mut h_in[g_tok * e..(g_tok + 1) * e]);
                    frame[8 + g_tok] = (pos0 + ti) as u32;
                }
                let stab = 8 + sub_n + si * 4;
                frame[stab] = cur_off as u32;
                frame[stab + 1] = suf.len() as u32;
                max_seg_len = max_seg_len.max(suf.len() as u32);
                seg_last_tok.push((qi, cur_off + suf.len() - 1));
                cur_off += suf.len();
            }

            {
                let pf = self.prefill.as_mut().unwrap();
                gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&h_in))?;
                gpu.write_buf(&pf.bufs[pf.i_pf_frame], bytemuck::cast_slice(&frame))?;
                let _ = pf.run_chunk_segmented(gpu, sub_n, n_segs, max_seg_len)?;
            }

            for (qi, last_tok) in seg_last_tok {
                let pf = self.prefill.as_ref().unwrap();
                gpu.run_items(
                    &[Item::Copy(
                        &pf.bufs[pf.i_pf_h],
                        (last_tok * e * 4) as u64,
                        &self.keep[self.i_h],
                        0,
                        (e * 4) as u64,
                    )],
                    1,
                )?;
                let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
                let mut logits = vec![0.0f32; vocab];
                gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
                results[qi] = Some(logits);
                total_cached += pos0;
            }

            // Suffixes wrote packed scratch tokens at `[pos0..pos0+sub_n)`, leaving `[0..pos0)` intact.
            self.tok_hist.truncate(pos0);
            self.gpu_kv_tokens.truncate(pos0);
            }
        }

        for qi in seq_indices {
            let suf = suffixes[qi];
            let mut ids = Vec::with_capacity(prefix.len() + suf.len());
            ids.extend_from_slice(prefix);
            ids.extend_from_slice(suf);
            let (logits, h) = self.eval_logits(gpu, &ids)?;
            total_cached += h;
            results[qi] = Some(logits);
        }

        Ok((results.into_iter().map(|r| r.unwrap()).collect(), total_cached))
    }

    /// Attach optional OpenAI `"prediction"` tokens (`BurstEdit`) for the next `generate_stream` call.
    pub fn set_prediction_tokens(&mut self, pred: Option<&[u32]>) {
        self.prediction_tokens = pred.filter(|p| !p.is_empty()).map(|p| p.to_vec());
    }

    /// Attach re-tokenized shadow views (JSON-escaped / diff-prefixed) for the next `generate_stream` call.
    pub fn set_shadow_views(&mut self, views: Vec<Vec<u32>>) {
        self.shadow_views = views;
    }

    pub fn generate_stream(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(f64, f64, usize)> {
        // Take the pending draft hints before any fallible prefill/restore step: an `Err` must not
        // leave another request's prediction/shadow tokens attached to this engine.
        let pred_tokens = self.prediction_tokens.take();
        let shadow_views = std::mem::take(&mut self.shadow_views);
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        let greedy = sample.map(|(sc, _)| sc.is_greedy_plain()).unwrap_or(true);
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.vocab_size as usize);
        let mut logits_buf = if !greedy { vec![0.0f32; self.cfg.vocab_size as usize] } else { Vec::new() };

        let t0 = std::time::Instant::now();
        let pos0 = self.tok_hist.len() as u32;
        let total_end = pos0 as usize + prompt.len();
        let has_pre_gen = self.has_valid_pre_gen_end(total_end);
        let mut next_tok = if self.prefill.is_some() && prompt.len() >= 8 && std::env::var("FLINT_NO_PREFILL").is_err() {
            self.prefill_fast(gpu, prompt)?.0
        } else {
            let targets = plan_flint_prefill_targets(&self.prompt_hints, total_end, pos0 as usize);
            let mut next_target_idx = 0usize;
            let mut nt = 0u32;
            for (i, &tok) in prompt.iter().enumerate() {
                let cur_pos = pos0 + i as u32;
                nt = self.step(gpu, tok, cur_pos)?.0;
                let after = cur_pos as usize + 1;
                while let Some(&(tp, kind)) = targets.get(next_target_idx) {
                    if after >= tp {
                        if after == tp {
                            let _ = self.save_prefix_ckpt_with_kind(gpu, kind);
                        }
                        next_target_idx += 1;
                    } else {
                        break;
                    }
                }
            }
            nt
        };
        let mut pos = pos0 + prompt.len() as u32;
        if !greedy {
            let (sc, _) = sample.unwrap();
            gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits_buf))?;
            next_tok = sample_penalized(&logits_buf, sc, rng.as_mut().unwrap(), &presence);
        }
        if !has_pre_gen {
            let _ = self.save_prefix_ckpt(gpu);
        }
        let prefill_secs = t0.elapsed().as_secs_f64();

        let mut dec_gpu_secs = 0.0f64;
        let mut emitted = 0usize;
        self.last_spec = FlintSpecStats::default();
        let use_pld = greedy && self.prefill.is_some() && Self::suffix_enabled(gpu);
        if use_pld {
            let mut suffix = SuffixDrafter::new(&self.tok_hist)
                .with_prediction(pred_tokens.as_deref())
                .with_shadow_views(&shadow_views);
            let cap = self.prefill.as_ref().unwrap().ver_cap;
            // A Metal MoE pass costs several scalar steps even for tiny drafts.
            // Probe prompt matches before going wide. Explicit predictions are
            // already a strong hint; back off either source on a bad guess.
            let wide = cap > 32;
            let min_width = if wide { 32 } else { 5 };
            let mut window = if pred_tokens.is_some() { cap } else { cap.min(64) };
            let mut retry_at = 0;
            let mut cur_tok = next_tok;
            while emitted < max_new {
                emitted += 1;
                if !sink(cur_tok) || emitted >= max_new || pos >= self.ctx {
                    break;
                }
                let rem_budget = (max_new - emitted).min((self.ctx - pos) as usize).min(window);
                let (burst, confident) = if rem_budget >= min_width && emitted >= retry_at {
                    suffix.propose_with_min_match(cur_tok, rem_budget, if wide { 16 } else { 8 })
                } else {
                    (Vec::new(), false)
                };
                if confident && burst.len() >= min_width {
                    let prop_w = burst.len();
                    let (ver_toks, secs) = self.verify_burst(gpu, &burst, pos)?;
                    dec_gpu_secs += secs;
                    let mut n_acc = 0usize;
                    while n_acc + 1 < prop_w && ver_toks[n_acc] == burst[n_acc + 1] {
                        n_acc += 1;
                    }
                    let bonus = ver_toks[n_acc];
                    suffix.on_verified(n_acc, bonus);
                    if wide {
                        if n_acc < 12 {
                            retry_at = emitted + n_acc + 16;
                            window = 32;
                        } else if n_acc + 1 == prop_w {
                            window = cap;
                        } else {
                            window = cap.min(64);
                        }
                    }
                    self.last_spec.passes += 1;
                    self.last_spec.drafted += prop_w - 1;
                    self.last_spec.widest = self.last_spec.widest.max(prop_w);
                    let start = pos as usize;
                    let mut stopped = false;
                    for &t in &burst[1..=n_acc] {
                        self.last_spec.accepted += 1;
                        suffix.push(cur_tok);
                        pos += 1;
                        cur_tok = t;
                        emitted += 1;
                        if !sink(cur_tok) || emitted >= max_new || pos >= self.ctx {
                            stopped = true;
                            break;
                        }
                    }
                    if !stopped {
                        suffix.push(cur_tok);
                        pos += 1;
                    }
                    // The verifier wrote the whole draft. Publish only consumed
                    // inputs, even when the sink stopped mid-burst. As in step(),
                    // the last emitted token is not yet part of the cached prefix.
                    let committed = &burst[..pos as usize - start];
                    self.tok_hist.extend_from_slice(committed);
                    self.record_kv_written(start, committed);
                    if stopped { break; }
                    cur_tok = bonus;
                } else {
                    let (arg, secs) = self.step(gpu, cur_tok, pos)?;
                    dec_gpu_secs += secs;
                    suffix.push(cur_tok);
                    cur_tok = arg;
                    pos += 1;
                }
            }
        } else {
            for i in 0..max_new {
                emitted += 1;
                presence.record(next_tok);
                if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx {
                    break;
                }
                let (arg, secs) = self.step(gpu, next_tok, pos)?;
                dec_gpu_secs += secs;
                next_tok = if greedy {
                    arg
                } else {
                    let (sc, _) = sample.unwrap();
                    gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits_buf))?;
                    sample_penalized(&logits_buf, sc, rng.as_mut().unwrap(), &presence)
                };
                pos += 1;
            }
        }
        if !has_pre_gen {
            let _ = self.save_prefix_ckpt(gpu);
        }
        Ok((prefill_secs, dec_gpu_secs, emitted))
    }

    /// Verify the draft in one causal pass. The caller commits the accepted prefix.
    fn verify_burst(&mut self, gpu: &Gpu, toks: &[u32], pos: u32) -> Result<(Vec<u32>, f64)> {
        let w = toks.len();
        let cap = self.prefill.as_ref().context("prefill required for verify_burst")?.ver_cap;
        if w == 0 || w > cap || w > self.ctx.saturating_sub(pos) as usize {
            bail!("invalid Flint verification width {w} at position {pos}");
        }
        let e = self.cfg.n_embd as usize;
        let mut h_in = vec![0.0f32; w * e];
        for (mi, &tok) in toks.iter().enumerate() {
            self.embed_token(tok, &mut h_in[mi * e..(mi + 1) * e]);
        }
        let pf = self.prefill.as_mut().context("prefill required for verify_burst")?;
        gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&h_in))?;
        let frame = [pos, 0u32, 0u32, w as u32, 0u32, 0u32, 0u32, 0u32];
        gpu.write_buf(&pf.bufs[pf.i_pf_frame], bytemuck::cast_slice(&frame))?;
        let secs = pf.run_verify(gpu, w)?;
        let mut out_toks = vec![0u32; w];
        gpu.read_buf(&pf.bufs[pf.i_ver_argmax], bytemuck::cast_slice_mut(&mut out_toks))?;
        Ok((out_toks, secs))
    }

    /// Multi-slot lockstep batched decode (`B = 1..=16` concurrent slots in ONE recorded RDNA 3.5
    /// WMMA command buffer!).
    /// Reads shared dense/attention/lm_head weights ONCE across all `B` slots and deduplicates MoE experts!
    pub fn step_batch(
        &mut self,
        gpu: &Gpu,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[u32],
    ) -> Result<(Vec<u32>, f64)> {
        check_batch_bounds(
            self.n_slots,
            self.ctx,
            self.cfg.vocab_size as usize,
            slot_ids,
            toks,
            positions,
        )?;
        let b = slot_ids.len();
        let e = self.cfg.n_embd as usize;
        let mut h_in = vec![0.0f32; b * e];
        for (bi, &tok) in toks.iter().enumerate() {
            self.embed_token(tok, &mut h_in[bi * e..(bi + 1) * e]);
        }
        let pf = self.prefill.as_mut().context("WMMA prefill required for step_batch")?;
        gpu.write_buf(&pf.bufs[pf.i_pf_h], bytemuck::cast_slice(&h_in))?;
        let mut frame = [0u32; 36];
        for bi in 0..b {
            frame[bi * 2] = positions[bi];
            frame[bi * 2 + 1] = slot_ids[bi] as u32;
        }
        frame[32] = pf.n_swa_layers;
        frame[33] = pf.n_glob_layers;
        gpu.write_buf(&pf.bufs[pf.i_pf_frame], bytemuck::cast_slice(&frame))?;
        let secs = pf.run_batch(gpu, b)?;
        let mut out_toks = vec![0u32; b];
        gpu.read_buf(&pf.bufs[pf.i_ver_argmax], bytemuck::cast_slice_mut(&mut out_toks))?;
        // A batch that wrote slot 0 overwrote the live KV the single-sequence shadow describes.
        if slot_ids.contains(&0) {
            self.clear_live_state();
        }
        Ok((out_toks, secs))
    }

    pub fn profile_decode(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<()> {
        let _ = self.step(gpu, tok, pos)?;
        let mut base = 0.0;
        for _ in 0..5 {
            base += self.step(gpu, tok, pos)?.1;
        }
        base /= 5.0;
        let mut cats: std::collections::BTreeMap<&'static str, Vec<usize>> = Default::default();
        for (idx, FlStep(_, push, gx, gy, _)) in self.steps_m1.iter().enumerate() {
            let tag = match push.len() {
                20 => {
                    let nr = u32::from_le_bytes(push[0..4].try_into().unwrap());
                    let arw = u32::from_le_bytes(push[16..20].try_into().unwrap());
                    if *gy > 1 {
                        if arw != 0 { "exps_down" } else { "exps_gu" }
                    } else if nr > 100_000 {
                        "lm_head"
                    } else if nr == 2048 {
                        "dense_down_wo"
                    } else {
                        "dense_qkv_gu"
                    }
                }
                8 | 12 if *gx > 12_500 => "lm_head",
                8 | 12 => "dense_kq_q8",
                28 => "flint_attn_xmx",
                32 => {
                    let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                    match op {
                        FL_OP_RMSNORM_Q | FL_OP_RES_ADD_RMSNORM_Q => "ops_norm",
                        FL_OP_QK_NORM_ROPE_KV => "ops_qk_rope_kv",
                        FL_OP_ROUTER_SIGMOID_TOP6 => "ops_router",
                        FL_OP_SWIGLU_Q => "ops_swiglu",
                        FL_OP_MOE_SHEXP_ADD_NORM_Q => "ops_moe_combine",
                        Q4_OP_GEMV_BF16 => "gemv_f16_router",
                        _ => "ops_other",
                    }
                }
                _ => {
                    if *gx == 64 || *gx == 1 { "argmax" } else { "other" }
                }
            };
            cats.entry(tag).or_default().push(idx);
        }
        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        for (name, idxs) in &cats {
            let items: Vec<Item> = idxs.iter().map(|&i| {
                let FlStep(pi, ref p, gx, gy, _) = self.steps_m1[i];
                Item::Dispatch2(&self.pipes[pi], p, gx, gy, true)
            }).collect();
            let rec = gpu.record_items(&items)?;
            let _ = gpu.submit_recorded(&rec)?;
            let mut sum = 0.0;
            for _ in 0..4 { sum += gpu.submit_recorded(&rec)?; }
            rows.push((sum / 4.0 * 1e3, idxs.len(), name));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
        println!("=== Flint decode per-category GPU time (pos={pos}, full={:.2} ms [{:.2} t/s], sum={:.2} ms) ===", base * 1e3, 1.0 / base, sum_ms);
        for (ms, cnt, name) in rows {
            println!("  {name:20}: {:7.2} ms ({:4.1}%) | {:4} dispatches ({:6.1} us/ea)", ms, 100.0 * ms / sum_ms, cnt, ms * 1e3 / cnt as f64);
        }
        Ok(())
    }

    pub fn debug_prefill(&mut self, gpu: &Gpu, prompt: &[u32]) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let n = prompt.len();
        // Compare KV caches written by step() vs prefill_fast() layer-by-layer!
        self.reset_state();
        for (i, &tok) in prompt.iter().enumerate() { let _ = self.step(gpu, tok, i as u32)?; }
        let mut swa_st = vec![0u32; self.swa_kv_bytes / 4];
        gpu.read_buf(&self.keep[self.i_kv_swa], bytemuck::cast_slice_mut(&mut swa_st))?;
        let mut h_st = vec![0.0f32; e];
        gpu.read_buf(&self.keep[self.i_h], bytemuck::cast_slice_mut(&mut h_st))?;

        self.reset_state();
        let (pred_pf, _) = self.prefill_fast(gpu, prompt)?;
        let mut swa_pf = vec![0u32; self.swa_kv_bytes / 4];
        gpu.read_buf(&self.keep[self.i_kv_swa], bytemuck::cast_slice_mut(&mut swa_pf))?;
        let mut h_pf = vec![0.0f32; e];
        gpu.read_buf(&self.keep[self.i_h], bytemuck::cast_slice_mut(&mut h_pf))?;

        let slot_u32 = 2 * self.cfg.n_kv as usize * if self.kv_q8 { 34 } else { 64 };
        let lyr_u32 = self.cfg.n_swa as usize * slot_u32;
        for sl in [0usize, 1, 2, 5, 10, 20, 34] {
            let mut max_tok_diff = 0usize;
            let mut diff_toks = 0usize;
            for t in 0..n {
                let off = sl * lyr_u32 + t * slot_u32;
                // compare scale u32s (first 2 u32 of each head)
                let d0 = half::f16::from_bits((swa_st[off] & 0xFFFF) as u16).to_f32();
                let d1 = half::f16::from_bits((swa_pf[off] & 0xFFFF) as u16).to_f32();
                if (d0 - d1).abs() > d0.abs() * 0.05 + 1e-4 {
                    if diff_toks < 3 { println!("  SWA sl={sl:2} tok={t:2}: k_scale0 step={d0:.6} vs pf={d1:.6}"); }
                    diff_toks += 1;
                    max_tok_diff = t;
                }
            }
            println!("  SWA sl={sl:2}: diff_toks={diff_toks}/{n} (last={max_tok_diff})");
        }
        let rms_s = (h_st.iter().map(|v| v * v).sum::<f32>() / e as f32).sqrt();
        let rms_p = (h_pf.iter().map(|v| v * v).sum::<f32>() / e as f32).sqrt();
        println!("final h rms: step={rms_s:.4} pf={rms_p:.4} pred_pf={pred_pf}");
        return Ok(());
    }

    pub fn profile_prefill(&mut self, gpu: &Gpu, pos0: usize, n: usize) -> Result<()> {
        if let Some(ref mut pf) = self.prefill {
            let frame = [pos0 as u32, 0u32, 0u32, n as u32, 0u32, 0u32, 0u32, 0u32];
            gpu.write_buf(&pf.bufs[pf.i_pf_frame], bytemuck::cast_slice(&frame))?;
            let _ = pf.run_chunk(gpu, n)?;
            let base = pf.run_chunk(gpu, n)?;
            pf.profile_categories(gpu, n, base)?;
        }
        Ok(())
    }
}

impl FlPrefill {
    fn run_chunk(&mut self, gpu: &Gpu, n: usize) -> Result<f64> {
        if n == 0 {
            return Ok(0.0);
        }
        if self.cached_cmd.is_none() || self.cached_n != n || self.cached_seg != (0, 0) {
            let (pushes, meta) = self.build_dispatches(n);
            let items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar, _), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            self.cached_cmd = Some(gpu.record_items(&items)?);
            self.cached_n = n;
            self.cached_seg = (0, 0);
        }
        gpu.submit_recorded(self.cached_cmd.as_ref().unwrap())
    }

    fn run_chunk_segmented(&mut self, gpu: &Gpu, n: usize, n_segs: u32, max_seg_len: u32) -> Result<f64> {
        let seg_key = (n_segs, max_seg_len);
        if self.cached_cmd.is_none() || self.cached_n != n || self.cached_seg != seg_key {
            let (pushes, meta) = self.build_dispatches_inner(n, Some(seg_key));
            let items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar, _), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            self.cached_cmd = Some(gpu.record_items(&items)?);
            self.cached_n = n;
            self.cached_seg = seg_key;
        }
        gpu.submit_recorded(self.cached_cmd.as_ref().unwrap())
    }

    fn run_verify(&mut self, gpu: &Gpu, w: usize) -> Result<f64> {
        if !self.ver_cmds.contains_key(&w) {
            // A recorded graph contains every layer. Bound the cache for requests
            // with many different partial tails; prefer keeping full windows.
            if self.ver_cmds.len() >= 8 {
                if let Some(key) = self.ver_cmds.keys().copied().find(|&k| k != self.ver_cap && k != 32) {
                    self.ver_cmds.remove(&key);
                }
            }
            let (mut pushes, mut meta) = self.build_dispatches(w);
            // Replace CopyLast with multi-row RMSNorm_F16 -> WMMA lm_head -> multi-row argmax!
            pushes.pop();
            meta.pop();
            let w32 = w as u32;
            pushes.push(q4_op_push(FL_OP_RMSNORM_F16, self.ver_embd, 0, 0, 0, 0, self.ver_eps, 0.0));
            meta.push((self.ver_norm_pi, 1, w32, 1, true, "ver_norm"));
            let pc_lm = PcQ4Mm { m: self.ver_vocab, n: w32, k: self.ver_embd, split_k: 1, hc: 1 };
            pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
            meta.push((self.ver_out_pi, self.ver_vocab.div_ceil(128), w32.div_ceil(32), 1, true, "ver_lm"));
            pushes.push(q4_op_push(FL_OP_ARGMAX_ROWS, self.ver_vocab, 0, 0, 0, 0, 0.0, 0.0));
            meta.push((self.ver_am_pi, 1, w32, 1, true, "ver_am"));
            let items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar, _), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            self.ver_cmds.insert(w, gpu.record_items(&items)?);
        }
        gpu.submit_recorded(self.ver_cmds.get(&w).unwrap())
    }

    fn run_batch(&mut self, gpu: &Gpu, b: usize) -> Result<f64> {
        if !self.batch_cmds.contains_key(&b) {
            let b32 = b as u32;
            let moe_bn = 32u32;
            let moe_bm = 128u32;
            let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(self.steps.len() + 64);
            let mut meta: Vec<(usize, u32, u32, u32, bool)> = Vec::with_capacity(self.steps.len() + 64);
            let mut qkr_idx = 0usize;
            for st in &self.steps {
                match st {
                    FlPfStep::Mm { pi_b16, m, k, bar, .. } => {
                        let pc = PcQ4Mm { m: *m, n: b32, k: *k, split_k: 1, hc: 1 };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((*pi_b16, m.div_ceil(64), b32.div_ceil(16), 1, *bar));
                    }
                    FlPfStep::Moe { pi32, m, k, k_exp, bar, .. } => {
                        let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                        let max_tiles = (256u32 + (b32 * *k_exp) / moe_bn + 1).min(b32 * *k_exp);
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((*pi32, m.div_ceil(moe_bm), max_tiles, 1, *bar));
                    }
                    FlPfStep::Attn { b_p0, b_p1, kv_slot, kv_len, n_swa, bar, .. } => {
                        let pc = PcFlintAttn {
                            layer: *kv_slot,
                            kv_len: *kv_len,
                            n_head: self.n_head,
                            n_kv: self.n_kv,
                            n_swa: *n_swa,
                            split_k: self.batch_sk,
                            scale: 1.0 / (self.hd as f32).sqrt(),
                        };
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((*b_p0, self.batch_sk, self.n_kv, b32, *bar));
                        pushes.push(bytemuck::bytes_of(&pc).to_vec());
                        meta.push((*b_p1, self.n_head, b32, 1, true));
                    }
                    FlPfStep::Op { pi, push, gx, gy_is_n, bar } => {
                        let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                        let mut p2 = push.clone();
                        if op == FL_OP_QK_NORM_ROPE_KV {
                            // Pack `n_pool` into `a4 >> 1` (keeping `use_rope` in bit 0) at byte 20..24!
                            let is_swa = qkr_idx < self.steps.len() && matches!(self.steps.get(qkr_idx + 1), Some(FlPfStep::Attn { n_swa, .. }) if *n_swa > 0);
                            let n_pool = if is_swa { self.n_swa_layers } else { self.n_glob_layers };
                            let old_a4 = u32::from_le_bytes(p2[20..24].try_into().unwrap());
                            let new_a4 = (old_a4 & 1u32) | (n_pool << 1);
                            p2[20..24].copy_from_slice(&new_a4.to_le_bytes());
                        }
                        pushes.push(p2);
                        meta.push((*pi, *gx, if *gy_is_n { b32 } else { 1 }, 1, *bar));
                    }
                    FlPfStep::MoeSort { pi, k_exp, n_exp, bar } => {
                        pushes.push(q4_op_push(PF_OP_MOE_SORT_TILES, b32 * *k_exp, *n_exp, moe_bn, 0, 0, 0.0, 0.0));
                        meta.push((*pi, 1, 1, 1, *bar));
                    }
                    FlPfStep::CopyLast { .. } => {
                        // Replace CopyLast with multi-row RMSNorm_F16 -> WMMA lm_head -> multi-row argmax!
                        pushes.push(q4_op_push(FL_OP_RMSNORM_F16, self.ver_embd, 0, 0, 0, 0, self.ver_eps, 0.0));
                        meta.push((self.ver_norm_pi, 1, b32, 1, true));
                        let pc_lm = PcQ4Mm { m: self.ver_vocab, n: b32, k: self.ver_embd, split_k: 1, hc: 1 };
                        pushes.push(bytemuck::bytes_of(&pc_lm).to_vec());
                        meta.push((self.ver_out_pi, self.ver_vocab.div_ceil(128), 1, 1, true));
                        pushes.push(q4_op_push(FL_OP_ARGMAX_ROWS, self.ver_vocab, 0, 0, 0, 0, 0.0, 0.0));
                        meta.push((self.ver_am_pi, 1, b32, 1, true));
                    }
                }
                qkr_idx += 1;
            }
            let items: Vec<Item> = meta
                .iter()
                .zip(pushes.iter())
                .map(|(&(pi, gx, gy, gz, bar), p)| Item::Dispatch3(&self.pipes[pi], p, gx, gy, gz, bar))
                .collect();
            self.batch_cmds.insert(b, gpu.record_items(&items)?);
        }
        gpu.submit_recorded(self.batch_cmds.get(&b).unwrap())
    }

    fn build_dispatches(&self, n: usize) -> (Vec<Vec<u8>>, Vec<(usize, u32, u32, u32, bool, &'static str)>) {
        self.build_dispatches_inner(n, None)
    }

    fn build_dispatches_inner(&self, n: usize, seg_opt: Option<(u32, u32)>) -> (Vec<Vec<u8>>, Vec<(usize, u32, u32, u32, bool, &'static str)>) {
        let n32 = n as u32;
        let use_bn64 = match std::env::var("FLINT_MOE_BN").ok().as_deref() {
            Some("32") => false,
            Some("64") => true,
            _ => n >= 384,
        };
        let moe_bn = if use_bn64 { 64u32 } else { 32u32 };
        let moe_bm = 128u32;
        let mut pushes = Vec::with_capacity(self.steps.len());
        let mut meta = Vec::with_capacity(self.steps.len());
        for st in &self.steps {
            match st {
                FlPfStep::Mm { pi, pi_lg, m, k, bm, bn, bm_lg, bn_lg, bar, .. } => {
                    let (p_sel, eff_bm, eff_bn) = if n > 512 { (*pi_lg, *bm_lg, *bn_lg) } else { (*pi, *bm, *bn) };
                    let pc = PcQ4Mm { m: *m, n: n32, k: *k, split_k: 1, hc: 1 };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    let tag = if *m >= 4096 { "mm_q_dense_ffn" } else if *m == 2048 && *k >= 4096 { "mm_wo_dense_dn" } else { "mm_small" };
                    meta.push((p_sel, m.div_ceil(eff_bm), n32.div_ceil(eff_bn), 1, *bar, tag));
                }
                FlPfStep::Moe { pi32, pi64, m, k, k_exp, bar } => {
                    let pi = if use_bn64 { *pi64 } else { *pi32 };
                    let pc = PcQ4MoeMm { m: *m, k: *k, k_exp: *k_exp };
                    let max_tiles = (256u32 + (n32 * *k_exp) / moe_bn + 1).min(n32 * *k_exp);
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    let tag = if *m < *k { "moe_gate_up" } else { "moe_down" };
                    meta.push((pi, m.div_ceil(moe_bm), max_tiles, 1, *bar, tag));
                }
                FlPfStep::Attn { pi, kv_slot, kv_len, n_swa, bar, .. } => {
                    let (split_k, gx, gz) = if let Some((n_segs, max_seg_len)) = seg_opt {
                        (0u32, max_seg_len.div_ceil(self.attn_bq), n_segs)
                    } else {
                        (n32, n32.div_ceil(self.attn_bq), 1u32)
                    };
                    let pc = PcFlintAttn { layer: *kv_slot, kv_len: *kv_len, n_head: self.n_head, n_kv: self.n_kv, n_swa: *n_swa, split_k, scale: 1.0 / (self.hd as f32).sqrt() };
                    pushes.push(bytemuck::bytes_of(&pc).to_vec());
                    let tag = if *n_swa > 0 { "attn_swa513_fa2" } else { "attn_global_fa2" };
                    meta.push((*pi, gx, self.n_head, gz, *bar, tag));
                }
                FlPfStep::Op { pi, push, gx, gy_is_n, bar } => {
                    pushes.push(push.clone());
                    let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                    let tag = match op {
                        FL_OP_QK_NORM_ROPE_KV => "ops_qk_rope_kv",
                        FL_OP_MOE_SHEXP_COMBINE_NORM_F16 => "ops_moe_combine",
                        FL_OP_RMSNORM_F16 | FL_OP_RES_ADD_RMSNORM_F16 => "ops_norm",
                        _ => "ops_other",
                    };
                    meta.push((*pi, *gx, if *gy_is_n { n32 } else { 1 }, 1, *bar, tag));
                }
                FlPfStep::MoeSort { pi, k_exp, n_exp, bar } => {
                    pushes.push(q4_op_push(PF_OP_MOE_SORT_TILES, n32 * *k_exp, *n_exp, moe_bn, 0, 0, 0.0, 0.0));
                    meta.push((*pi, 1, 1, 1, *bar, "moe_sort"));
                }
                FlPfStep::CopyLast { pi, n_embd, bar } => {
                    if seg_opt.is_some() {
                        continue;
                    }
                    pushes.push(q4_op_push(FL_OP_COPY_LAST, *n_embd, n32.saturating_sub(1), 0, 0, 0, 0.0, 0.0));
                    meta.push((*pi, n_embd.div_ceil(256), 1, 1, *bar, "ops_other"));
                }
            }
        }
        (pushes, meta)
    }

    fn profile_categories(&self, gpu: &Gpu, n: usize, base: f64) -> Result<()> {
        let (pushes, meta) = self.build_dispatches(n);
        let mut cats: std::collections::BTreeMap<&'static str, Vec<usize>> = Default::default();
        for (idx, &(_, _, _, _, _, tag)) in meta.iter().enumerate() {
            cats.entry(tag).or_default().push(idx);
        }
        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        for (name, idxs) in &cats {
            let items: Vec<Item> = idxs.iter().map(|&i| {
                let (pi, gx, gy, gz, bar, _) = meta[i];
                Item::Dispatch3(&self.pipes[pi], &pushes[i], gx, gy, gz, bar)
            }).collect();
            let rec = gpu.record_items(&items)?;
            let _ = gpu.submit_recorded(&rec)?;
            let t = gpu.submit_recorded(&rec)?;
            rows.push((t * 1e3, idxs.len(), name));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
        println!("=== Flint prefill per-category GPU time (pp{n}: full={:.2} ms [{:.1} t/s], sum={:.2} ms) ===", base * 1e3, n as f64 / base, sum_ms);
        for (ms, cnt, name) in rows {
            println!("  {name:20}: {:7.2} ms ({:4.1}%) | {:4} dispatches ({:6.1} us/ea)", ms, 100.0 * ms / sum_ms, cnt, ms * 1e3 / cnt as f64);
        }
        Ok(())
    }
}

fn next_anchor_idx_advance(
    targets: &[(usize, prefix_cache::AnchorKind)],
    pos: usize,
    next_idx: &mut usize,
) {
    while targets.get(*next_idx).is_some_and(|&(tp, _)| pos >= tp) {
        *next_idx += 1;
    }
}

fn plan_flint_prefill_targets(
    hints: &prefix_cache::PromptHints,
    total_end: usize,
    start_pos: usize,
) -> Vec<(usize, prefix_cache::AnchorKind)> {
    let mut targets = hints.plan_prefill_anchors(total_end, start_pos, 1, 64, 0);
    if let Some(sp) = hints.pre_gen_end {
        if sp >= prefix_cache::MIN_ANCHOR_LEN && sp > start_pos && sp < total_end {
            if let Some(existing) = targets.iter_mut().find(|(p, _)| *p == sp) {
                existing.1 = existing.1.max(prefix_cache::AnchorKind::PromptEnd);
            } else {
                targets.push((sp, prefix_cache::AnchorKind::PromptEnd));
                targets.sort_unstable_by_key(|&(p, _)| p);
            }
        }
    }
    targets
}

fn choose_flint_prefix_slot(
    slots: &[FlPrefixSlot],
    gpu_kv_tokens: &[u32],
    tok_hist: &[u32],
    kind: prefix_cache::AnchorKind,
) -> Option<usize> {
    let len = tok_hist.len();
    if len < prefix_cache::MIN_ANCHOR_LEN
        || slots.is_empty()
        || gpu_kv_tokens.len() < len
        || gpu_kv_tokens[..len] != tok_hist[..]
    {
        return None;
    }
    if let Some(idx) = slots.iter().position(|s| s.tokens.len() == len && s.tokens == tok_hist) {
        return Some(idx);
    }
    if let Some(idx) = slots.iter().position(|s| {
        let l = s.tokens.len();
        l > 0 && !(gpu_kv_tokens.len() >= l && gpu_kv_tokens[..l] == s.tokens[..])
    }) {
        return Some(idx);
    }
    if let Some(idx) = slots.iter().position(|s| s.tokens.is_empty()) {
        return Some(idx);
    }
    slots
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            slots.len() == 1
                || s.kind != prefix_cache::AnchorKind::PinnedBase
                || kind == prefix_cache::AnchorKind::PinnedBase
        })
        .min_by_key(|(_, s)| (s.kind, s.last_used_tick))
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flint_prompt_hints_targets_and_pinned_slot_retention() {
        let hints = prefix_cache::PromptHints {
            base_end: Some(96),
            pre_gen_end: Some(200),
            breakpoints: vec![],
            session_key: None,
        };
        assert_eq!(
            plan_flint_prefill_targets(&hints, 204, 0),
            vec![
                (96, prefix_cache::AnchorKind::PinnedBase),
                (200, prefix_cache::AnchorKind::PromptEnd),
            ]
        );

        let kv: Vec<u32> = (0..120).collect();
        let slots = vec![
            FlPrefixSlot {
                tokens: (0..40).collect(),
                kind: prefix_cache::AnchorKind::PinnedBase,
                last_used_tick: 1,
                i_swa_kv_copy: 0,
            },
            FlPrefixSlot {
                tokens: (0..80).collect(),
                kind: prefix_cache::AnchorKind::PromptEnd,
                last_used_tick: 2,
                i_swa_kv_copy: 1,
            },
        ];
        // Post-decode PromptEnd save updates slot 1 while preserving PinnedBase in slot 0.
        assert_eq!(
            choose_flint_prefix_slot(&slots, &kv, &kv[..100], prefix_cache::AnchorKind::PromptEnd),
            Some(1)
        );
    }

    #[test]
    fn step_batch_bounds_reject_oob_slot_position_and_token() {
        // Valid multi-slot call passes untouched.
        assert!(check_batch_bounds(2, 4096, 151936, &[0, 1], &[5, 6], &[10, 10]).is_ok());
        // Batch larger than the allocated slot pools.
        assert!(check_batch_bounds(1, 4096, 151936, &[0, 1], &[5, 6], &[10, 10]).is_err());
        // Slot id past the pool.
        assert!(check_batch_bounds(2, 4096, 151936, &[0, 2], &[5, 6], &[10, 10]).is_err());
        // Position at/after ctx wraps the SWA ring and reads OOB in attention.
        assert!(check_batch_bounds(2, 4096, 151936, &[0, 1], &[5, 6], &[4096, 10]).is_err());
        // Token id past vocab would panic in embed_token.
        assert!(check_batch_bounds(2, 4096, 151936, &[0, 1], &[5, 151936], &[10, 10]).is_err());
        // Size mismatches.
        assert!(check_batch_bounds(2, 4096, 151936, &[], &[], &[]).is_err());
        assert!(check_batch_bounds(2, 4096, 151936, &[0, 1], &[5], &[10, 10]).is_err());
    }

    #[test]
    fn step_batch_bounds_single_row_must_target_slot_zero() {
        // b == 1 makes the attention reader fall back to the single-slot layout (slot 0), so any
        // other slot id would have the writer and reader disagree on the pool.
        assert!(check_batch_bounds(4, 4096, 151936, &[0], &[5], &[10]).is_ok());
        assert!(check_batch_bounds(4, 4096, 151936, &[1], &[5], &[10]).is_err());
    }
}
