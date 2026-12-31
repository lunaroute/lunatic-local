//! Unified Vulkan (Intel Xe2/Xe3 XMX and AMD RDNA Wave32) GPU engine for Qwen 3.5 & Qwen 3.6
//! (`qwen35` dense 0.8B–27B and `qwen35moe` MoE 35B-A3B / 122B-A10B, plus Qwen 3.8-27B).
//!
//! Features:
//! - Static pre-recorded `M=1` / `M=2` decode graphs with Split-K dynamic-GQA XMX attention
//!   (`4:1`, `6:1`, `8:1`, `16:1`), `Q8_0` KV cache, and zero-copy circular GDN state slots.
//! - Batched XMX / Wave32 cooperative matrix prefill (`qwen35_prefill.rs`, `PF_CHUNK <= 2048`) with
//!   chunkwise Gated DeltaNet, causal FA2, grouped MoE (split or fused `gate_up`),
//!   and 0-VRAM `gemv.comp` fallback for rare Unsloth Dynamic quantizations.
//! - GPU-resident multi-turn prefix caching (4 slots) for fast multi-turn chat & `/v1/decisions`.
//! - Optional native 1-layer MTP (`nextn_layers == 1`), tied word embeddings (`0.8B–4B`),
//!   and full `qwen3vl` Vision (`mmproj`) + 3D interleaved M-RoPE (`sections = [11, 11, 10, 0]`).

use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::inkling::*;
use kernels::qwen4::*;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::cell::Cell;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

use crate::burst_draft::{ShadowBurstDrafter, SpecGovernor};
use crate::qwen35::{Qwen35Config, Qwen35Ffn};
use crate::qwen35_prefill::{Qwen35Prefill, PF_MAX_SEGS};
use crate::sample::{sample as sample_logits, sample_penalized, PresencePenalty, Rng, SampleCfg};

const N_PREFIX_SLOTS: usize = 4;
const Q35_BANK_GROW_STRIDE: usize = 512;
const Q35_DEFAULT_MAX_BANKS: usize = 6;
const Q35_MAX_TOTAL_ANCHORS: usize = 12;
const Q35_KV_SNAPSHOT_MAGIC: u32 = u32::from_le_bytes(*b"Q35S");
const Q35_KV_SNAPSHOT_VERSION: u32 = 1;
const Q35_KV_SNAPSHOT_MAX_ANCHORS: usize = 4;

fn q35_kv_snapshot_ident(path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(path).ok();
    let name = path.file_name().map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [prefix_cache::fnv1a64(name), md.as_ref().map_or(0, |m| m.len()), mtime]
}

fn q35_put_u64(w: &mut Vec<u8>, v: u64) {
    w.extend_from_slice(&v.to_le_bytes());
}

fn q35_snapshot_read_out<W: std::io::Write>(
    gpu: &Gpu,
    stage: &Buf,
    buf: &mut [u8],
    items: &[Item<'_>],
    bytes: u64,
    out: &mut W,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    gpu.run_items(items, 1)?;
    gpu.read_buf_at(stage, 0, &mut buf[..bytes as usize])?;
    out.write_all(&buf[..bytes as usize])?;
    Ok(())
}

struct Q35SnapCursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Q35SnapCursor<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self
            .b
            .get(self.pos..self.pos.saturating_add(n))
            .context("truncated kv snapshot")?;
        self.pos += n;
        Ok(s)
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into()?))
    }

    fn tokens(&mut self, n: usize) -> Result<Vec<u32>> {
        Ok(self
            .bytes(n * 4)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

fn common_prefix_len_u32(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4).next_multiple_of(4))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn alloc_f32(keep: &mut Vec<Buf>, gpu: &Gpu, elems: usize) -> Result<usize> {
    alloc_bytes(keep, gpu, (elems.max(1) * 4) as u64)
}

// Both Metal and Vulkan write four full F32 rows to binding 2 even when
// downstream verification consumes only the quantized outputs.
fn check_burst_norm_output(bytes: u64, n_embd: u32) -> Result<()> {
    let required = 4 * u64::from(n_embd) * std::mem::size_of::<f32>() as u64;
    if bytes < required {
        bail!("Qwen3.5/3.6 burst RMSNorm output has {bytes} bytes, needs {required}");
    }
    Ok(())
}

#[test]
fn burst_norm_rejects_dummy_and_short_outputs() {
    assert!(check_burst_norm_output(64, 2048).is_err());
    assert!(check_burst_norm_output(32768 - 4, 2048).is_err());
    assert!(check_burst_norm_output(32768, 2048).is_ok());
}

#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "requires Arc B390 and QWEN35_TEST_MODEL with sidecar"]
fn xe_sample_matches_standalone() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let g = Gguf::open(&path)?;
    let sc = Sidecar::open(&path.with_extension("qsc"))?;
    let gpu = Gpu::new()?;
    let cfg = Qwen35Config::from_gguf(&g)?;
    let mut model = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 512, 1, false)?;
    let ids: Vec<u32> = (100..124).collect();
    model.prime_prefix(&gpu, &ids[..16])?;
    let mut got = vec![0.0; cfg.vocab_size as usize];
    for n in [1, 7, 8] {
        let prompt = &ids[..16 + n];
        let (expected, hit) = model.eval_logits(&gpu, prompt)?;
        assert_eq!(hit, 16);
        let pos = prompt.len() as u32;
        let (_, next, _) = model.step_logits(&gpu, 777, pos)?;
        let follow = model.step(&gpu, 999, pos + 1)?.0;

        assert_eq!(model.restore_prefix_or_reset(&gpu, prompt, false)?, hit);
        if n >= 8 {
            model.prefill_fast(&gpu, &prompt[hit..], false, true)?;
            model.read_full_logits(&gpu, &mut got)?;
        } else {
            for (i, &t) in prompt.iter().enumerate().skip(hit) {
                model.step_sample(&gpu, t, i as u32, &mut got)?;
            }
        }
        assert!(expected.iter().map(|x| x.to_bits()).eq(got.iter().map(|x| x.to_bits())));
        model.step_sample(&gpu, 777, pos, &mut got)?;
        assert!(next.iter().map(|x| x.to_bits()).eq(got.iter().map(|x| x.to_bits())));
        assert_eq!(model.step(&gpu, 999, pos + 1)?.0, follow);
    }
    assert!(model.cmd_sample.is_some(), "sampling fell back to greedy + full projection");
    assert!(model.cmd_out_logits_prep.is_some());
    Ok(())
}

#[test]
#[ignore = "requires QWEN35_TEST_MODEL and matching QWEN35_TEST_DFLASH"]
fn dflash_partial_commit_matches_prefill() -> Result<()> {
    use std::path::PathBuf;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let draft = PathBuf::from(std::env::var("QWEN35_TEST_DFLASH")?);
    let g = Gguf::open(&path)?;
    let sc = Sidecar::open(&path.with_extension("qsc"))?;
    let gpu = Gpu::new()?;
    let cfg = Qwen35Config::from_gguf(&g)?;
    let mut model = Qwen35Gpu::with_dflash(&g, &cfg, &sc, &gpu, 2048, &draft)?;
    model.reset_state(&gpu)?;
    model.run_pf_slice(&gpu, &[248045, 846, 198], 0, false)?;
    model.backup_ver_state(&gpu, false)?;
    let burst = [2427, 494, 220, 16, 310, 220, 18, 15];
    let state_width = model.gdn_state_bytes / (cfg.n_gdn() as usize * cfg.dt_rank as usize * (cfg.d_state as usize).pow(2));
    for n in [8, 1, 3, 7] {
        model.restore_ver_state(&gpu, false)?;
        model.run_pf_slice(&gpu, &burst, 3, false)?;
        model.restore_ver_state(&gpu, false)?;
        model.prefill.as_ref().unwrap().replay_accepted(&gpu, 3, 0, 1, n)?;
        let read = |m: &Qwen35Gpu, index, bytes| -> Result<Vec<u8>> {
            let mut buf = vec![0; bytes];
            gpu.read_buf(&m.keep[index], &mut buf)?;
            Ok(buf)
        };
        let state = read(&model, model.i_gdn_state, model.gdn_state_bytes)?;
        let conv = read(&model, model.i_gdn_conv, model.gdn_conv_bytes)?;
        model.restore_ver_state(&gpu, false)?;
        model.run_pf_slice(&gpu, &burst[..n], 3, false)?;
        for (name, a, b, width) in [
            ("conv", conv, read(&model, model.i_gdn_conv, model.gdn_conv_bytes)?, 4),
            ("GDN", state, read(&model, model.i_gdn_state, model.gdn_state_bytes)?, state_width),
        ] {
            let value = |x: &[u8]| if width == 4 { f32::from_le_bytes(x.try_into().unwrap()) }
                else { half::f16::from_le_bytes(x.try_into().unwrap()).to_f32() };
            let mut diff = 0.0f64;
            let mut norm = 0.0f64;
            for (x, y) in a.chunks_exact(width).zip(b.chunks_exact(width)) {
                diff += (value(x) as f64 - value(y) as f64).powi(2);
                norm += (value(y) as f64).powi(2);
            }
            let rel = (diff / norm).sqrt();
            // Identical tile shapes should be exact. Cutting a causal tile
            // changes FP16 reduction order in later layers.
            assert!(rel < 0.002 && (n != burst.len() || a == b), "{name} prefix {n}: relative error {rel}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires QWEN35_TEST_MODEL and QWEN35_TEST_DFLASH"]
fn wave_tree_matches_independent_paths() -> Result<()> {
    use std::path::PathBuf;
    let path = PathBuf::from(std::env::var("QWEN35_TEST_MODEL")?);
    let draft = PathBuf::from(std::env::var("QWEN35_TEST_DFLASH")?);
    let g = Gguf::open(&path)?;
    let sc = Sidecar::open(&path.with_extension("qsc"))?;
    let gpu = Gpu::new()?;
    let cfg = Qwen35Config::from_gguf(&g)?;
    let mut model = Qwen35Gpu::with_dflash(&g, &cfg, &sc, &gpu, 9216, &draft)?;
    let prompt = [248045, 846, 198, 2427, 494, 220, 16, 310, 220, 18, 15, 18101, 539, 73982, 13, 248046,
        198, 248045, 74455, 198, 248068, 271, 248069, 271];
    let mut plain = Vec::new();
    model.generate_stream(&gpu, &prompt, 16, None, &mut |id| { plain.push(id); true })?;
    let pos = prompt.len() as u32;
    let rows = |m: &Qwen35Gpu, n: usize| -> Result<Vec<f32>> {
        let pf = m.prefill.as_ref().unwrap();
        let mut out = vec![0f32; n * cfg.n_embd as usize];
        gpu.read_buf(pf.buf(pf.i_pf_h), bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    };
    let reset = |m: &mut Qwen35Gpu| -> Result<()> {
        m.reset_state(&gpu)?;
        m.run_pf_slice(&gpu, &prompt, 0, false)?;
        m.tok_hist.extend_from_slice(&prompt);
        m.record_kv_written(0, &prompt, false);
        Ok(())
    };
    for fork in [1, 4, 8] {
        let tree = WaveTree { fork, side: 12 };
        let mut burst = plain[..12].to_vec();
        burst.extend_from_slice(&plain[fork..fork+4]);
        burst[fork..12].fill(42);
        reset(&mut model)?;
        model.run_pf_rows(&gpu, &burst, pos, false, Some(tree))?;
        let hidden = rows(&model, 16)?;
        for (start, end) in [(fork, 12), (12, 16)] {
            let mut path = burst[..fork].to_vec();
            path.extend_from_slice(&burst[start..end]);
            reset(&mut model)?;
            model.run_pf_slice(&gpu, &path, pos, false)?;
            let reference = rows(&model, path.len())?;
            let d = cfg.n_embd as usize;
            let (mut diff, mut norm) = (0f64, 0f64);
            for (&x, &y) in hidden[start*d..end*d].iter().zip(&reference[fork*d..]) {
                diff += f64::from(x-y).powi(2);
                norm += f64::from(y).powi(2);
            }
            let rel = (diff/norm).sqrt();
            eprintln!("tree fork={fork} start={start} relative={rel}");
            assert!(rel < 0.005);
        }
        reset(&mut model)?;
        let (accepted, bonus) = model.verify_and_commit_burst(&gpu, &mut burst, pos, false, None, Some(tree))?;
        assert_eq!(accepted + 1, fork + 4);
        assert_eq!(&burst[..fork+4], &plain[..fork+4]);
        assert_eq!(bonus, plain[fork+4]);
        let next = model.step_logits(&gpu, bonus, pos + (fork+4) as u32)?.1;
        reset(&mut model)?;
        model.run_pf_slice(&gpu, &plain[..fork+4], pos, false)?;
        let cold = model.step_logits(&gpu, bonus, pos + (fork+4) as u32)?.1;
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&a,&b)| f64::from(a)*f64::from(b)).sum::<f64>();
        let cosine = dot(&next,&cold) / (dot(&next,&next)*dot(&cold,&cold)).sqrt();
        eprintln!("post-commit cosine={cosine}");
        assert!(cosine > 0.999);
    }
    Ok(())
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let idx = alloc_f32(keep, gpu, data.len())?;
    gpu.write_buf(&keep[idx], bytemuck::cast_slice(data))?;
    Ok(idx)
}

fn upload_u32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[u32]) -> Result<usize> {
    let idx = alloc_bytes(keep, gpu, (data.len().max(1) * 4) as u64)?;
    gpu.write_buf(&keep[idx], bytemuck::cast_slice(data))?;
    Ok(idx)
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ty = t.ty.with_context(|| format!("unsupported ty for {name}"))?;
    let canon = Canonical::from_ggml(ty).with_context(|| format!("non-canonical ty for {name}"))?;
    let n: usize = t.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

/// Build a compact draft-only Q4_K LM head for lossless MTP proposals on Qwen3.5/3.6:
/// takes the first `max_rows - n_special` frequency-ordered BPE rows PLUS the trailing special
/// tokens (`248,044..vocab` when `vocab >= 248,320`) so control tokens (`<|im_end|>`, `<think>`,
/// `</think>`) stay draftable. Target verification still uses the full untied/tied `w_lm_head` -> 100% lossless!
fn upload_mtp_lm_head_q4k(
    gpu: &Gpu,
    g: &Gguf,
    keep: &mut Vec<Buf>,
    weight_name: &str,
    max_rows: u32,
) -> Result<(DenseW, Vec<u32>)> {
    let t = g.tensors.iter().find(|t| t.name == weight_name).with_context(|| format!("missing {weight_name}"))?;
    let k = t.dims[0] as usize;
    let total_rows = t.dims[1] as usize;
    let rows = (max_rows as usize).min(total_rows);
    let canon = Canonical::from_ggml(t.ty.context("unknown lm_head type")?).context("unmapped lm_head type")?;
    let src_row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let src_all = g.tensor_bytes(weight_name)?;

    // Build ID shortlist: pin Qwen3.5/3.6 special token tail [248044..total_rows) when truncated!
    let mut id_map = Vec::with_capacity(rows);
    if rows < total_rows && total_rows >= 248_044 {
        let n_spec = total_rows - 248_044;
        let n_base = rows.saturating_sub(n_spec);
        for id in 0..n_base {
            id_map.push(id as u32);
        }
        for id in 248_044..total_rows {
            if id_map.len() < rows {
                id_map.push(id as u32);
            }
        }
    } else {
        for id in 0..rows {
            id_map.push(id as u32);
        }
    }

    let n_blk = k / 256;
    let src_scale = crate::qwen35::nvfp4_weight_scale(g, weight_name)?.unwrap_or(1.0);
    let c_row_bytes = n_blk * 128;
    let p_row_bytes = n_blk * 16;
    let mut codes = vec![0u8; rows * c_row_bytes];
    let mut params = vec![0u8; rows * p_row_bytes];

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let chunk_rows = rows.div_ceil(n_threads);
    let id_map_ref = id_map.as_slice();
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows { break; }
            let r_cnt = chunk_rows.min(rows - r0);
            let (c_chunk, c_tail) = c_rest.split_at_mut(r_cnt * c_row_bytes);
            let (p_chunk, p_tail) = p_rest.split_at_mut(r_cnt * p_row_bytes);
            c_rest = c_tail;
            p_rest = p_tail;
            s.spawn(move || {
                let mut fbuf = vec![0.0f32; k];
                let mut sc_f = [0.0f32; 8];
                let mut mn_f = [0.0f32; 8];
                let mut sc_u = [0u8; 8];
                let mut mn_u = [0u8; 8];
                let mut qbuf = [0u8; 256];
                for rl in 0..r_cnt {
                    let row = id_map_ref[r0 + rl] as usize;
                    dequant_row(canon, &src_all[row * src_row_bytes..(row + 1) * src_row_bytes], &mut fbuf);
                    if src_scale != 1.0 {
                        for v in fbuf.iter_mut() {
                            *v *= src_scale;
                        }
                    }
                    let cd_row = &mut c_chunk[rl * c_row_bytes..(rl + 1) * c_row_bytes];
                    let pr_row = &mut p_chunk[rl * p_row_bytes..(rl + 1) * p_row_bytes];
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
                        let pr = &mut pr_row[b * 16..(b + 1) * 16];
                        pr[0..2].copy_from_slice(&d_h.to_le_bytes());
                        pr[2..4].copy_from_slice(&dm_h.to_le_bytes());
                        for j in 0..4 {
                            pr[4 + j] = sc_u[j] | ((sc_u[j + 4] >> 4) << 6);
                            pr[8 + j] = mn_u[j] | ((mn_u[j + 4] >> 4) << 6);
                            pr[12 + j] = (sc_u[j + 4] & 0x0F) | ((mn_u[j + 4] & 0x0F) << 4);
                        }
                        let cd = &mut cd_row[b * 128..(b + 1) * 128];
                        for pair in 0..4 {
                            let lo_b = (2 * pair) * 32;
                            let hi_b = (2 * pair + 1) * 32;
                            for l in 0..32 {
                                cd[pair * 32 + l] = qbuf[lo_b + l] | (qbuf[hi_b + l] << 4);
                            }
                        }
                    }
                }
            });
        }
    });

    let cb = gpu.alloc(codes.len() as u64)?;
    gpu.write_buf(&cb, &codes)?;
    keep.push(cb);
    let ci = keep.len() - 1;
    let pb = gpu.alloc(params.len() as u64)?;
    gpu.write_buf(&pb, &params)?;
    keep.push(pb);
    let pi = keep.len() - 1;
    Ok((DenseW { ci, pi, canon: Canonical::Q4K, k: k as u32, rows: rows as u32, ws: None }, id_map))
}

fn upload_sidecar_tensor(
    gpu: &Gpu,
    sc: &Sidecar,
    keep: &mut Vec<Buf>,
    i_dummy: usize,
    name: &str,
) -> Result<(usize, usize, Canonical, Vec<u64>)> {
    let e = sc
        .tensor(name)
        .with_context(|| format!("missing sidecar tensor {name}"))?;
    let ci = if e.codes_len > 0 {
        let b = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
        keep.push(b);
        keep.len() - 1
    } else {
        i_dummy
    };
    let pi = if e.params_len > 0 {
        let b = kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?;
        keep.push(b);
        keep.len() - 1
    } else {
        i_dummy
    };
    sc.advise_dontneed(e);
    Ok((ci, pi, e.canonical, e.dims.clone()))
}

/// Concatenate `[e, nv]` `ssm_beta` + `[e, nv]` `ssm_alpha` -> `[e, 2*nv]` F16 into one `DenseW`.
fn upload_concat_ba_f16(
    gpu: &Gpu,
    g: &Gguf,
    keep: &mut Vec<Buf>,
    i_dummy: usize,
    beta_name: &str,
    alpha_name: &str,
    e: u32,
    nv: u32,
) -> Result<DenseW> {
    let beta = dequant_gguf_f32(g, beta_name)?;
    let alpha = dequant_gguf_f32(g, alpha_name)?;
    let mut f16_u16 = Vec::with_capacity((2 * nv * e) as usize);
    for &v in beta.iter().chain(alpha.iter()) {
        f16_u16.push(half::f16::from_f32(v).to_bits());
    }
    let bytes = bytemuck::cast_slice(&f16_u16);
    let ci = alloc_bytes(keep, gpu, bytes.len() as u64)?;
    gpu.write_buf(&keep[ci], bytes)?;
    Ok(DenseW {
        ci,
        pi: i_dummy,
        canon: Canonical::F16,
        k: e,
        rows: 2 * nv,
        ws: None,
    })
}

fn misc_fmt(c: Canonical) -> Result<u32> {
    canonical_misc_fmt(c).ok_or_else(|| anyhow::anyhow!("unsupported Qwen3.5/3.6 expert quant {c:?}"))
}

#[derive(Clone, Copy)]
struct Q35DecAux {
    i_dummy: usize,
    i_tab: usize,
    i_zero_ids: usize,
    i_ones_rw: usize,
    i_ones_ws: usize,
    i_dense_dedup: [usize; 9],
}

#[derive(Clone)]
pub(crate) struct DenseW {
    pub ci: usize,
    pub pi: usize,
    pub canon: Canonical,
    pub k: u32,
    pub rows: u32,
    /// NVFP4 companion `.scale` buffer (`keep` index); `None` = 1.0 or non-NVFP4.
    pub ws: Option<usize>,
}

impl DenseW {
    // Keep conservative for fallback formats: a mixed projection group
    // still needs the FP32 mirror if even one consumer reads it.
    fn packed_only(&self, m: u32) -> bool {
        match self.canon {
            Canonical::Q8 | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => true,
            Canonical::Iq4Xs | Canonical::Iq3Xxs | Canonical::Iq3S => m == 1 && self.k % 256 == 0,
            _ => false,
        }
    }

    fn upload(gpu: &Gpu, g: &Gguf, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims.get(1).copied().unwrap_or(1) as u32;
        let ws = if canon == Canonical::Nvfp4 {
            match crate::qwen35::nvfp4_weight_scale(g, name)? {
                Some(scale) if scale != 1.0 => Some(upload_f32(keep, gpu, &[scale])?),
                _ => None,
            }
        } else {
            None
        };
        Ok(Self { ci, pi, canon, k, rows, ws })
    }

    /// Merge two equal-width sibling projections (`[rows_a, k]` + `[rows_b, k]` -> `[rows_a + rows_b, k]`)
    /// when formats match: zero-copy `.qsc` subview if contiguous, or small concatenated upload (`<= 2 MiB`).
    fn try_upload_merged_pair(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name_a: &str,
        name_b: &str,
    ) -> Result<Option<Self>> {
        let (Some(ea), Some(eb)) = (sc.tensor(name_a), sc.tensor(name_b)) else {
            return Ok(None);
        };
        if ea.canonical != eb.canonical || ea.dims.len() < 2 || eb.dims.len() < 2 || ea.dims[0] != eb.dims[0] {
            return Ok(None);
        }
        let mut ws = None;
        if ea.canonical == Canonical::Nvfp4 {
            let sa = crate::qwen35::nvfp4_weight_scale(g, name_a)?;
            let sb = crate::qwen35::nvfp4_weight_scale(g, name_b)?;
            if sa != sb {
                return Ok(None);
            }
            if let Some(scale) = sa.filter(|&s| s != 1.0) {
                ws = Some(upload_f32(keep, gpu, &[scale])?);
            }
        }
        let k = ea.dims[0] as u32;
        let rows = (ea.dims[1] + eb.dims[1]) as u32;
        let is_contig = eb.codes_off == ea.codes_off + ea.codes_len
            && ((ea.params_len == 0 && eb.params_len == 0) || eb.params_off == ea.params_off + ea.params_len);
        if is_contig {
            let merged_codes_len = (ea.codes_len + eb.codes_len) as usize;
            let raw = sc.raw_bytes();
            let coff = ea.codes_off as usize;
            let cbuf = kernels::upload_sidecar_stream(gpu, sc, ea.codes_off, &raw[coff..coff + merged_codes_len])?;
            keep.push(cbuf);
            let ci = keep.len() - 1;
            let pi = if ea.params_len + eb.params_len > 0 {
                let poff = ea.params_off as usize;
                let plen = (ea.params_len + eb.params_len) as usize;
                let pbuf = kernels::upload_sidecar_stream(gpu, sc, ea.params_off, &raw[poff..poff + plen])?;
                keep.push(pbuf);
                keep.len() - 1
            } else {
                i_dummy
            };
            sc.advise_dontneed(ea);
            sc.advise_dontneed(eb);
            return Ok(Some(Self { ci, pi, canon: ea.canonical, k, rows, ws }));
        }
        if (ea.codes_len + eb.codes_len) > (2 << 20) && gpu.device_local_heap_bytes() < (24u64 << 30) {
            return Ok(None);
        }
        let ca = sc.codes(ea);
        let cb = sc.codes(eb);
        let mut codes = Vec::with_capacity(ca.len() + cb.len());
        codes.extend_from_slice(ca);
        codes.extend_from_slice(cb);
        let cbuf = gpu.alloc(codes.len().max(4) as u64)?;
        if !codes.is_empty() {
            gpu.write_buf(&cbuf, &codes)?;
        }
        keep.push(cbuf);
        let ci = keep.len() - 1;
        let pi = if ea.params_len + eb.params_len > 0 {
            let pa = sc.params(ea);
            let pb = sc.params(eb);
            let mut params = Vec::with_capacity(pa.len() + pb.len());
            params.extend_from_slice(pa);
            params.extend_from_slice(pb);
            let pbuf = gpu.alloc(params.len().max(4) as u64)?;
            gpu.write_buf(&pbuf, &params)?;
            keep.push(pbuf);
            keep.len() - 1
        } else {
            i_dummy
        };
        sc.advise_dontneed(ea);
        sc.advise_dontneed(eb);
        Ok(Some(Self { ci, pi, canon: ea.canonical, k, rows, ws }))
    }

    /// Build a decode/verify GEMV or hardware-matrix step supporting ALL 23 canonical GGML formats.
    #[allow(clippy::too_many_arguments)]
    fn pipe_m(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        m: u32,
        x_f32: usize,
        q8: usize,
        sa: usize,
        out: usize,
        aux: Q35DecAux,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        let i_dummy = aux.i_dummy;
        let i_tab = aux.i_tab;
        // Reuse the dense decode weight stream for both verification tokens on Xe.
        let xe_pair = m == 2 && cfg!(target_os = "linux") && gpu.coopmat.f16_m == 8;
        match self.canon {
            Canonical::Q8 => {
                let use_mma = cfg!(target_os = "macos")
                    && self.rows >= 1024
                    && self.k >= 1024
                    && m == 8;
                if use_mma {
                    let p = pipe_q8_m_mma(gpu, m, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                    let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
                    return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(64), 1));
                }
                let one_row = m == 1 && self.rows <= 512 && self.k >= 2048;
                let two_rows = cfg!(target_os = "macos") && !one_row && m >= 2 && self.rows >= 256;
                let p = pipe_q8_m_opt_rows(gpu, m, one_row, two_rows, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
                let gx = if one_row {
                    self.rows
                } else if two_rows {
                    self.rows.div_ceil(16)
                } else {
                    self.rows.div_ceil(8)
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                if cfg!(target_os = "macos")
                    && (m == 4 || m == 8)
                    && matches!(self.canon, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K)
                    && self.rows >= 256
                    && self.k >= 256
                    && self.k % 256 == 0
                    && q8 != i_dummy
                    && sa != i_dummy
                {
                    let bm_mm = kernels::qwen4::mm8_tile_rows(gpu, self.rows);
                    let p = pipe_q4_mm_q8(
                        gpu,
                        canonical_mm_fmt(self.canon),
                        0,
                        bm_mm,
                        8,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[out],
                        &keep[i_tab],
                        &keep[sa],
                    )?;
                    let pc = PcQ4Mm {
                        m: self.rows,
                        n: m,
                        k: self.k,
                        split_k: 1,
                        hc: 1,
                    };
                    return Ok((
                        push_pipe(pipes, p),
                        bytemuck::bytes_of(&pc).to_vec(),
                        self.rows.div_ceil(bm_mm),
                        1,
                    ));
                }
                let nb1_q6k = self.canon == Canonical::Q6K && self.k == 256;
                let metal_nb1 = nb1_q6k && cfg!(target_os = "macos");
                let metal_two = cfg!(target_os = "macos")
                    && !nb1_q6k
                    && m >= 1
                    && matches!(self.canon, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K)
                    && self.rows >= 512;
                let spec5_m1 = if m == 1 && (self.k / 256) <= 16 { self.k / 256 } else { 0 };
                let p = if metal_nb1 {
                    pipe_kq_contig_m_spec(gpu, self.canon, m, 1, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?
                } else if metal_two {
                    pipe_kq_contig_m_spec_rows(gpu, self.canon, m, spec5_m1, true, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?
                } else if m == 1 {
                    pipe_kq_single(gpu, self.canon, self.k, [&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]])?
                } else {
                    pipe_kq_contig_m(gpu, self.canon, m, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?
                };
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                let gx = self.rows.div_ceil(if metal_nb1 || metal_two { 16 } else { 8 });
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            // L4T consumes four 256-weight blocks per iteration.
            Canonical::Iq4Xs if (m == 1 && self.k % 256 == 0) || (xe_pair && self.k % 1024 == 0) => {
                let spec = [(1, self.k / 256)];
                let p = gpu.new_pipe(
                    kernels::L4T_SPV,
                    &[&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]],
                    8,
                    256,
                    if xe_pair { &[(0, 2), (1, 0), (2, 1)] } else if use_qsa_wave32(gpu) { &spec } else { &[] },
                )?;
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::Iq3Xxs | Canonical::Iq3S if (m == 1 || xe_pair) && self.k % 256 == 0 => {
                let (fmt, cb, pb) = if self.canon == Canonical::Iq3Xxs { (18, 96, 2) } else { (19, 64, 46) };
                let spec = [(0, fmt), (1, cb), (2, pb), (3, m), (4, 1)];
                let p = gpu.new_pipe(
                    kernels::IQ3_SPV,
                    &[&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out], &keep[i_tab]],
                    8,
                    256,
                    if xe_pair { &spec } else { &spec[..3] },
                )?;
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::Bf16 | Canonical::F16 => {
                let d = &keep[i_dummy];
                let one_row = self.rows <= 256 && self.k >= 1024;
                let is_f16 = u32::from(self.canon == Canonical::F16);
                let p = pipe_q4_op(gpu, Q4_OP_GEMV_BF16, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let push = q4_op_push(Q4_OP_GEMV_BF16, self.rows, self.k, one_row as u32, is_f16, 0, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            Canonical::F32 => {
                let d = &keep[i_dummy];
                let p = pipe_ink_op_m(gpu, OP_GEMV_F32, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let one_row = self.rows <= 128;
                let push = ink_op_push(OP_GEMV_F32, self.rows, self.k, 0, one_row as u32, self.k, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            Canonical::Nvfp4 => {
                // m = 2 / 4 verification: one weight sweep across the token rows (`M = 1` path with
                // `EXTRA_ROWS`, as Flint's Vulkan verify does) instead of `m` grid columns that each
                // re-read the weights.
                let extra = !cfg!(target_os = "macos") && (m == 2 || m == 4);
                let p = if extra {
                    kernels::inkling::pipe_nvfp4_id_dense_rows(
                        gpu,
                        m,
                        self.k <= 2048,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[aux.i_zero_ids],
                        &keep[self.ws.unwrap_or(aux.i_ones_ws)],
                        &keep[aux.i_ones_rw],
                        &keep[out],
                    )?
                } else {
                    pipe_nvfp4_id_m(
                        gpu,
                        1,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[aux.i_zero_ids],
                        &keep[self.ws.unwrap_or(aux.i_ones_ws)],
                        &keep[aux.i_ones_rw],
                        &keep[out],
                    )?
                };
                let pc = PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: self.k / 4,
                    sa_stride: self.k / 32,
                    apply_rw: 1,
                };
                Ok((
                    push_pipe(pipes, p),
                    bytemuck::bytes_of(&pc).to_vec(),
                    self.rows.div_ceil(8),
                    if extra { 1 } else { m },
                ))
            }
            other if canonical_misc_fmt(other).is_some() => {
                let fmt = canonical_misc_fmt(other).unwrap();
                let nb = self.k / other.block_elems() as u32;
                if (m as usize) <= 8 {
                    let two_rows = cfg!(target_os = "macos")
                        && m >= 1
                        && self.rows >= 128
                        && matches!(
                            other,
                            Canonical::Iq4Xs
                                | Canonical::Iq4Nl
                                | Canonical::Iq3S
                                | Canonical::Iq3Xxs
                                | Canonical::Q2K
                                | Canonical::Q3K
                                | Canonical::Q4_0
                                | Canonical::Q4_1
                                | Canonical::Q5_0
                                | Canonical::Iq2S
                                | Canonical::Iq2Xs
                                | Canonical::Iq2Xxs
                                | Canonical::Iq1S
                                | Canonical::Iq1M
                        );
                    let p = pipe_id_misc_m_tab_rows(
                        gpu,
                        fmt,
                        m,
                        two_rows,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[aux.i_dense_dedup[m as usize]],
                        &keep[aux.i_ones_rw],
                        &keep[out],
                        &keep[i_tab],
                    )?;
                    let pc = PcIdMisc {
                        n_rows: self.rows,
                        n_blocks: nb,
                        act_stride_u32: self.k / 4,
                        sa_stride: self.k / 32,
                        apply_rw: 1,
                    };
                    Ok((
                        push_pipe(pipes, p),
                        bytemuck::bytes_of(&pc).to_vec(),
                        self.rows.div_ceil(if two_rows { 16 } else { 8 }),
                        1,
                    ))
                } else {
                    let p = pipe_id_misc_m_tab(
                        gpu,
                        fmt,
                        1,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[aux.i_zero_ids],
                        &keep[aux.i_ones_rw],
                        &keep[out],
                        &keep[i_tab],
                    )?;
                    let pc = PcIdMisc {
                        n_rows: self.rows,
                        n_blocks: nb,
                        act_stride_u32: self.k / 4,
                        sa_stride: self.k / 32,
                        apply_rw: 1,
                    };
                    Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), m))
                }
            }
            other => {
                let (p, push, gx) = kernels::gemv_generic_pipe(
                    gpu,
                    other,
                    self.rows,
                    self.k,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[x_f32],
                    &keep[out],
                    &keep[i_dummy],
                    &keep[i_dummy],
                    &keep[i_tab],
                )?;
                Ok((push_pipe(pipes, p), push, gx, m))
            }
        }
    }
}

pub(crate) struct ExpsW {
    pub ci: usize,
    pub pi: usize,
    pub stage_ci: [usize; 2],
    pub stage_pi: [usize; 2],
    pub canon: Canonical,
    pub k: u32,
    pub rows: u32,
    pub exp_c_bytes: u32,
    pub exp_p_bytes: u32,
    pub pinned_params: bool,
    /// Per-expert `[n_expert]` NVFP4 companion `.scale` buffer (`keep` index); `None` = all-1.0 or non-NVFP4.
    pub ws: Option<usize>,
}

impl ExpsW {
    fn upload_nvfp4_scales(gpu: &Gpu, g: &Gguf, keep: &mut Vec<Buf>, name: &str, n_exp: usize) -> Result<Option<usize>> {
        match crate::qwen35::nvfp4_expert_scales(g, name, n_exp)? {
            Some(scales) => Ok(Some(upload_f32(keep, gpu, &scales)?)),
            None => Ok(None),
        }
    }

    fn upload(gpu: &Gpu, g: &Gguf, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str, n_exp: usize) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims[1] as u32;
        if canon == Canonical::F32 {
            // Repack rare F32 MoE experts to BF16 so both decode `gemv_id_misc` and prefill `qwen4_moe_mm` work natively!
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
            return Ok(Self {
                ci,
                pi: i_dummy,
                stage_ci: [ci, ci],
                stage_pi: [i_dummy, i_dummy],
                canon: Canonical::Bf16,
                k,
                rows,
                exp_c_bytes: 0,
                exp_p_bytes: 0,
                pinned_params: false,
                ws: None,
            });
        }
        let ws = if canon == Canonical::Nvfp4 {
            Self::upload_nvfp4_scales(gpu, g, keep, name, n_exp)?
        } else {
            None
        };
        Ok(Self {
            ci,
            pi,
            stage_ci: [ci, ci],
            stage_pi: [pi, pi],
            canon,
            k,
            rows,
            exp_c_bytes: 0,
            exp_p_bytes: 0,
            pinned_params: false,
            ws,
        })
    }

    fn stub(i_dummy: usize) -> Self {
        Self {
            ci: i_dummy,
            pi: i_dummy,
            stage_ci: [i_dummy, i_dummy],
            stage_pi: [i_dummy, i_dummy],
            canon: Canonical::Q4K,
            k: 256,
            rows: 1,
            exp_c_bytes: 0,
            exp_p_bytes: 0,
            pinned_params: false,
            ws: None,
        }
    }

    fn from_stream(b: crate::moe_stream::StreamProjBinding, ws: Option<usize>) -> Result<Self> {
        anyhow::ensure!(
            b.pinned_params || ws.is_none(),
            "NVMe MoE streaming with per-expert NVFP4 .scale tensors requires pinned expert params"
        );
        Ok(Self {
            ci: b.pool_ci,
            pi: b.pool_pi,
            stage_ci: b.stage_ci,
            stage_pi: b.stage_pi,
            canon: b.canon,
            k: b.k,
            rows: b.rows,
            exp_c_bytes: b.exp_c_bytes,
            exp_p_bytes: b.exp_p_bytes,
            pinned_params: b.pinned_params,
            ws,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn pipe_m(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        m: u32,
        q8: usize,
        sa: usize,
        ids_or_dedup: usize,
        rw: usize,
        out: usize,
        apply_rw: u32,
        k_exp: u32,
        aux: Q35DecAux,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        if self.canon == Canonical::Nvfp4 {
            let ws_buf = &keep[self.ws.unwrap_or(aux.i_ones_ws)];
            let p = if self.exp_c_bytes == 0 {
                pipe_nvfp4_id_m(
                    gpu,
                    m,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[ids_or_dedup],
                    ws_buf,
                    &keep[rw],
                    &keep[out],
                )?
            } else {
                pipe_nvfp4_id_m_strided(
                    gpu,
                    m,
                    false,
                    false,
                    self.exp_c_bytes,
                    self.exp_p_bytes,
                    self.pinned_params,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[ids_or_dedup],
                    ws_buf,
                    &keep[rw],
                    &keep[out],
                )?
            };
            let pc = PcNvfp4Id {
                n_rows: self.rows,
                n_blocks64: self.k / 64,
                act_stride_u32: if apply_rw != 0 || m > 1 { self.k / 4 } else { 0 },
                sa_stride: if apply_rw != 0 || m > 1 { self.k / 32 } else { 0 },
                apply_rw,
            };
            return Ok((
                push_pipe(pipes, p),
                bytemuck::bytes_of(&pc).to_vec(),
                self.rows.div_ceil(8),
                m * k_exp,
            ));
        }
        let fmt = misc_fmt(self.canon)?;
        let nb = if matches!(self.canon, Canonical::Bf16 | Canonical::F16) {
            self.k / 32
        } else {
            self.k / self.canon.block_elems() as u32
        };
        let two_rows = cfg!(target_os = "macos")
            && m >= 1
            && self.rows >= 128
            && matches!(
                self.canon,
                Canonical::Iq4Xs
                    | Canonical::Iq4Nl
                    | Canonical::Iq3S
                    | Canonical::Iq3Xxs
                    | Canonical::Q2K
                    | Canonical::Q3K
                    | Canonical::Q4K
                    | Canonical::Q5K
                    | Canonical::Q6K
                    | Canonical::Q8
                    | Canonical::Q4_0
                    | Canonical::Q4_1
                    | Canonical::Q5_0
                    | Canonical::Iq2S
                    | Canonical::Iq2Xs
                    | Canonical::Iq2Xxs
                    | Canonical::Iq1S
                    | Canonical::Iq1M
            );
        let p = if self.exp_c_bytes == 0 {
            pipe_id_misc_m_tab_rows(
                gpu,
                fmt,
                m,
                two_rows,
                &keep[self.ci],
                &keep[self.pi],
                &keep[q8],
                &keep[sa],
                &keep[ids_or_dedup],
                &keep[rw],
                &keep[out],
                &keep[aux.i_tab],
            )?
        } else {
            pipe_id_misc_m_tab_strided(
                gpu,
                fmt,
                m,
                two_rows,
                self.exp_c_bytes,
                self.exp_p_bytes,
                self.pinned_params,
                &keep[self.ci],
                &keep[self.pi],
                &keep[q8],
                &keep[sa],
                &keep[ids_or_dedup],
                &keep[rw],
                &keep[out],
                &keep[aux.i_tab],
            )?
        };
        let pc = PcIdMisc {
            n_rows: self.rows,
            n_blocks: nb,
            act_stride_u32: if apply_rw != 0 || m > 1 { self.k / 4 } else { 0 },
            sa_stride: if apply_rw != 0 || m > 1 { self.k / 32 } else { 0 },
            apply_rw: if cfg!(target_os = "macos") && k_exp != 8 { apply_rw | (k_exp << 24) } else { apply_rw },
        };
        Ok((
            push_pipe(pipes, p),
            bytemuck::bytes_of(&pc).to_vec(),
            self.rows.div_ceil(if two_rows { 16 } else { 8 }),
            m * k_exp,
        ))
    }
}

pub(crate) enum Q35MixerW {
    Gdn {
        gdn_idx: u32,
        w_qkv: DenseW,
        w_gate: DenseW,
        w_ba: DenseW,
        i_ssm_conv: usize,
        i_ssm_dt: usize,
        i_ssm_a: usize,
        i_ssm_norm: usize,
        w_out: DenseW,
    },
    Attn {
        attn_idx: u32,
        w_q: DenseW,
        w_k: DenseW,
        w_v: DenseW,
        i_qk_norms: usize,
        w_out: DenseW,
    },
}

pub(crate) struct Q35ShExpW {
    pub i_gate_inp: usize,
    pub w_gate: DenseW,
    pub w_up: DenseW,
    pub w_gate_up: Option<DenseW>,
    pub w_down: DenseW,
}

pub(crate) enum Q35FfnW {
    Dense {
        w_gate: DenseW,
        w_up: DenseW,
        w_down: DenseW,
    },
    Moe {
        w_router: DenseW,
        w_gate_exps: Option<ExpsW>,
        w_up_exps: Option<ExpsW>,
        w_gate_up_exps: Option<ExpsW>,
        w_down_exps: ExpsW,
        shexp: Option<Q35ShExpW>,
    },
}

pub(crate) struct Q35BlockW {
    pub i_attn_norm: usize,
    pub mixer: Q35MixerW,
    pub i_post_norm: usize,
    pub ffn: Q35FfnW,
}

pub(crate) struct Q35MtpW {
    pub kv_layer: u32,
    pub i_enorm_hnorm: usize,
    pub w_eh_proj: DenseW,
    pub i_attn_norm: usize,
    pub w_q: DenseW,
    pub w_k: DenseW,
    pub w_v: DenseW,
    pub i_qk_norms: usize,
    pub w_out: DenseW,
    pub i_post_norm: usize,
    pub ffn: Q35FfnW,
    pub i_shared_head_norm: usize,
}

struct Q35Step(usize, Vec<u8>, u32, u32, bool);

struct Q35RecAnchor {
    len: usize,
    gdn_state: Buf,
    gdn_conv: Buf,
    has_mtp_h: bool,
    mtp_h: Buf,
    has_h_end: bool,
    h_end: Buf,
    has_df_kv: bool,
    approx_bytes: usize,
    last_used_tick: u64,
}

struct Q35HistoryBank {
    tokens: Vec<u32>,
    mtp_kv_len: usize,
    df_kv_len: usize,
    cap_rows: usize,
    kv_bank: Option<Buf>,
    df_kv_bufs: Vec<(Buf, Buf)>,
    anchors: Vec<Q35RecAnchor>,
    kv_bytes: usize,
    last_used_tick: u64,
}

struct Q35HistoryCache {
    banks: Vec<Q35HistoryBank>,
    max_banks: usize,
    max_anchors: usize,
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
}

impl Q35HistoryCache {
    fn new(max_banks: usize, max_anchors: usize, max_bytes: usize) -> Self {
        Self {
            banks: Vec::with_capacity(max_banks),
            max_banks: max_banks.max(1),
            max_anchors: max_anchors.max(2),
            max_bytes,
            total_bytes: 0,
            tick: 0,
        }
    }

    fn total_anchors(&self) -> usize {
        self.banks.iter().map(|b| b.anchors.len()).sum()
    }

    fn recompute_bytes(&mut self) {
        self.total_bytes = self
            .banks
            .iter()
            .map(|b| b.kv_bytes + b.anchors.iter().map(|a| a.approx_bytes).sum::<usize>())
            .sum();
    }

    fn clear(&mut self) {
        for b in &mut self.banks {
            b.tokens.clear();
            b.mtp_kv_len = 0;
            b.df_kv_len = 0;
            b.anchors.clear();
        }
        self.recompute_bytes();
    }

    fn find_best(
        &self,
        prompt: &[u32],
        limit: usize,
        need_mtp: bool,
        need_df: bool,
        allow_exact_state_only: bool,
        allow_exact_h_end: bool,
    ) -> Option<(usize, usize, usize)> {
        let mut best: Option<(usize, usize, usize, u64)> = None;
        for (bi, bank) in self.banks.iter().enumerate() {
            if bank.tokens.is_empty() || bank.anchors.is_empty() {
                continue;
            }
            let common = common_prefix_len_u32(&bank.tokens, prompt).min(limit);
            if common == 0 {
                continue;
            }
            for (ai, a) in bank.anchors.iter().enumerate() {
                if a.len == 0 || a.len > common || a.len > prompt.len() {
                    continue;
                }
                if need_mtp && (!a.has_mtp_h || bank.mtp_kv_len < a.len) {
                    continue;
                }
                if need_df && (!a.has_df_kv || bank.df_kv_len < a.len) {
                    continue;
                }
                if a.len == prompt.len() && !allow_exact_state_only && !(allow_exact_h_end && a.has_h_end) {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((_, _, bl, bt)) => a.len > bl || (a.len == bl && a.last_used_tick > bt),
                };
                if better {
                    best = Some((bi, ai, a.len, a.last_used_tick));
                }
            }
        }
        best.map(|(bi, ai, len, _)| (bi, ai, len))
    }

    fn make_room(&mut self, needed_bytes: usize, need_anchor_slot: bool, pin_bank: &mut usize) -> bool {
        let Some(limit) = self.max_bytes.checked_sub(needed_bytes) else { return false };
        let full = |cache: &Self| cache.total_bytes > limit
            || (need_anchor_slot && cache.total_anchors() >= cache.max_anchors);
        while full(self) {
            let mut victim: Option<(usize, usize, u64)> = None;
            for (bi, b) in self.banks.iter().enumerate() {
                if b.anchors.len() <= 1 || (!need_anchor_slot && bi == *pin_bank) {
                    continue;
                }
                for (ai, a) in b.anchors.iter().enumerate() {
                    if victim.map_or(true, |(_, _, vt)| a.last_used_tick < vt) {
                        victim = Some((bi, ai, a.last_used_tick));
                    }
                }
            }
            if let Some((bi, ai, _)) = victim {
                self.banks[bi].anchors.remove(ai);
                self.recompute_bytes();
            } else {
                break;
            }
        }

        while full(self) {
            let victim = self
                .banks
                .iter()
                .enumerate()
                .filter(|(bi, _)| *bi != *pin_bank)
                .min_by_key(|(_, b)| b.last_used_tick)
                .map(|(bi, _)| bi);
            if let Some(v) = victim {
                self.banks.remove(v);
                *pin_bank -= usize::from(v < *pin_bank);
                self.recompute_bytes();
            } else {
                return false;
            }
        }
        true
    }
}

#[test]
fn history_admission_bounds_pinned_replacement_peak() {
    let mut cache = Q35HistoryCache::new(3, 4, 2048);
    for tick in 0..3 {
        cache.banks.push(Q35HistoryBank {
            tokens: vec![tick as u32], mtp_kv_len: 0, df_kv_len: 0, cap_rows: 0,
            kv_bank: None, df_kv_bufs: vec![], anchors: vec![], kv_bytes: 512, last_used_tick: tick,
        });
    }
    cache.recompute_bytes();
    let mut pin = 1;
    assert!(cache.make_room(1024, true, &mut pin));
    assert_eq!(cache.banks[pin].tokens, [1]);
    cache.banks[pin].kv_bytes = 1024;
    cache.recompute_bytes();
    assert!(!cache.make_room(1536, true, &mut pin)); // old and new coexist during the blit
    assert_eq!(cache.banks[pin].tokens, [1]);
    assert_eq!(cache.total_bytes, 1024);
}

/// Minimum prompt length cached in a batched slot's per-slot prefix snapshot (`--slots > 1`).
const Q35_BATCH_PREFIX_MIN: usize = 16;

struct Q35BatchSlotSnap {
    i_gdn_state: usize,
    i_gdn_conv: usize,
    tokens: Vec<u32>,
}

pub struct Qwen35Gpu {
    pub cfg: Qwen35Config,
    pub ctx: u32,
    pub batch_m: usize,
    pub has_mtp: bool,
    pub kv_q8: bool,
    pub last_prefix_hit: usize,
    costs: [WaveCosts; 2],
    prompt_hints: prefix_cache::PromptHints,
    last_prefix_report: prefix_cache::PrefixReport,
    governor: SpecGovernor,
    think_tok_id: Option<u32>,
    // Drain outstanding writes before releasing their destinations (field drop order).
    moe_streamer: Option<crate::moe_stream::ModelMoeStreamer>,
    keep: Vec<Buf>,
    #[allow(dead_code)]
    pipes: Vec<Pipe>,
    replay_ssm: bool,
    q6kp_active: bool,
    i_dec_taps: Option<(usize, u64)>,
    cmd_m1: RecordedCmd,
    cmd_m2: Option<RecordedCmd>,
    cmd_m4: Option<RecordedCmd>,
    cmd_m8: Option<RecordedCmd>,
    cmd_replay_ssm: Option<RecordedCmd>,
    cmd_out_head: RecordedCmd,
    cmd_out_logits_m1: RecordedCmd,
    cmd_out_logits_prep: Option<RecordedCmd>,
    cmd_lm_full_m1: Option<RecordedCmd>,
    cmd_sample: Option<RecordedCmd>,
    cmd_ver_m4: Option<RecordedCmd>,
    cmd_ver_logits: Option<RecordedCmd>,
    i_ver_logits: usize,
    i_ver_h4: usize,
    i_ver_am4: usize,
    i_ver_gdn_state: usize,
    i_ver_gdn_conv: usize,
    i_ver_mtp_h: usize,
    cmd_mtp_draft: Option<RecordedCmd>,
    cmd_mtp_kv_only: Option<RecordedCmd>,
    mtp_id_map: Option<Vec<u32>>,
    prediction_tokens: Option<Vec<u32>>,
    shadow_views: Vec<Vec<u32>>,
    dflash: Option<WaveDraft>,
    prefill: Option<Qwen35Prefill>,
    // Decode buffer handles
    i_frame: usize,
    i_h: usize,
    i_h_norm: usize,
    i_gdn_state: usize,
    gdn_state_bytes: usize,
    i_gdn_conv: usize,
    gdn_conv_bytes: usize,
    i_kv_cache: usize,
    total_kv_layers: usize,
    kv_row_bytes: usize,
    live_slot: usize,
    n_state_slots: usize,
    /// Concurrent decode slots (`--slots N`, N > 1, Linux Vulkan): 0 = single-sequence engine.
    /// User slot `s` (0..n_conc_slots) owns KV region and state slot `s + 1`; region/state slot 0 is
    /// the single-sequence scratch (per-slot prefill and the c=1 path).
    n_conc_slots: usize,
    /// Per-slot KV row stride for the multislot frame (`frame[13]`); 0 when `n_conc_slots == 0`.
    ms_kv_stride: u32,
    /// Per-slot prompt history (conc mode only).
    slot_hist: Vec<Vec<u32>>,
    /// Per-slot frozen post-prefill GDN/conv snapshots (`--slots > 1`; empty when `LUNATIC_NO_BATCH_PREFIX=1`).
    slot_prefix_snaps: Vec<Q35BatchSlotSnap>,
    /// Cached prefix tokens reused per slot by the most recent `prefill_ragged_slots` call.
    last_batch_prefix_hits: Vec<usize>,
    i_logits: usize,
    i_argmax: usize,
    // MTP decode buffers
    i_mtp_tok_emb: usize,
    i_mtp_h_in: usize,
    i_mtp_frame: usize,
    i_mtp_argmax: usize,
    // GPU-resident grow-on-demand multi-bank history cache + recurrent anchors
    history_cache: Q35HistoryCache,
    active_bank: Option<usize>,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
    gpu_kv_tokens: Vec<u32>,
    gpu_mtp_kv_tokens: Vec<u32>,
    // Host-side embedding lookup
    emb_bytes: crate::moe_stream::HostEmbTable,
    emb_canon: Canonical,
    emb_row_bytes: usize,
    emb_scale: f32,
    tok_hist: Vec<u32>,
    mrope_delta: Cell<i32>,
    stream_bridges: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_shexp_only: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_hit_shexp: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_miss_gate_up: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_miss_down_and_next: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_miss_and_next: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    la_horizons: Vec<usize>,
    i_exp_ids: usize,
    i_exp_rw: usize,
    i_exp_dedup: usize,
    i_la_ids: usize,
    i_la_rw: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum WaveMode { Plain, Mtp, Dflash }

/// Learn decode cost per delivered token, not acceptance alone. Separate
/// sampled and greedy histories: full-logit readback changes their economics.
#[derive(Default)]
struct WaveCosts {
    us: [f64; 3],
    requests: usize,
}

impl WaveCosts {
    fn select(&self, mtp: bool, dflash: bool) -> WaveMode {
        use WaveMode::*;
        let choices = [Plain, Mtp, Dflash];
        let available = |mode: &WaveMode| match mode { Plain => true, Mtp => mtp, Dflash => dflash };
        let modes = choices.into_iter().filter(available);
        // Probe each eligible path, then occasionally revisit alternatives.
        if self.requests % 16 == 15 {
            return modes.clone().nth((self.requests / 16) % modes.count()).unwrap();
        }
        modes.min_by(|a, b| self.us[*a as usize].total_cmp(&self.us[*b as usize])).unwrap()
    }

    fn observe(&mut self, mode: WaveMode, micros: f64, tokens: usize) {
        if tokens < 8 { return; }
        let cost = micros / tokens as f64;
        let avg = &mut self.us[mode as usize];
        *avg = if *avg == 0.0 { cost } else { 0.5 * (*avg + cost) };
        self.requests += 1;
    }
}

#[test]
fn wave_policy_uses_cost_per_token_and_only_loaded_modes() {
    use WaveMode::*;
    let mut costs = WaveCosts::default();
    costs.observe(Plain, 5.0, 1); // tiny completions are noisy
    assert_eq!(costs.select(true, true), Plain);
    costs.observe(Plain, 320.0, 8);
    assert_eq!(costs.select(true, true), Mtp);
    costs.observe(Mtp, 480.0, 16);
    assert_eq!(costs.select(true, true), Dflash);
    costs.observe(Dflash, 800.0, 32);
    assert_eq!(costs.select(true, true), Dflash);
    costs.observe(Dflash, 800.0, 8);
    assert_eq!(costs.select(true, true), Mtp);
    assert_eq!(costs.select(false, true), Plain);
    for i in 0..64 {
        costs.requests = i;
        assert_ne!(costs.select(false, true), Mtp);
        assert_ne!(costs.select(true, false), Dflash);
    }
}

/// One physical batch: shared prefix, main suffix, alternate suffix.
/// `fork` counts the anchor and all shared proposals, `side` is the first
/// alternate row. Both suffixes use logical positions starting at `fork`.
#[derive(Clone, Copy, Debug)]
struct WaveTree { fork: usize, side: usize }

impl WaveTree {
    fn append(rows: &mut Vec<u32>, index: usize, alt: u32, remaining: usize) -> Option<Self> {
        let fork = index + 1;
        let cap = remaining.min(16);
        // Stay within the verification allocation. On a full 16-row draft,
        // exchange at most two tail rows for a second path.
        let side = rows.len().min(cap.checked_sub(2)?);
        if fork + 2 > side || rows[fork] == alt { return None; }
        let len = (side - fork).min(cap - side).min(4);
        rows.truncate(side);
        rows.push(alt);
        rows.extend_from_within(fork + 1..fork + len);
        Some(Self { fork, side })
    }
}

struct WaveSampler<'a> {
    cfg: &'a SampleCfg,
    rng: Rng,
    logits: Vec<f32>,
}

impl WaveSampler<'_> {
    fn draw(&mut self) -> u32 {
        sample_logits(&self.logits, self.cfg, &mut self.rng)
    }
}

// A mismatch or the final (bonus) row ends verification immediately.
fn ends_burst(target: u32, proposal: Option<&u32>) -> bool {
    proposal.copied() != Some(target)
}

#[test]
fn wave_point_proposals_preserve_target_distribution() {
    let cfg = SampleCfg { temp: 0.5, top_k: 3, top_p: 1.0, min_p: 0.05, presence_penalty: 0.0 };
    // After temperature and truncation p=(4/7, 2/7, 1/7, 0).
    for draft in [0, 2, 3] {
        let mut sampler = WaveSampler {
            cfg: &cfg, rng: Rng::new(43 + draft as u64),
            logits: vec![2.0f32.ln(), 0.5 * 2.0f32.ln(), 0., -9.],
        };
        let mut counts = [0usize; 4];
        let mut accepted = 0;
        for _ in 0..70_000 {
            let draw = sampler.draw();
            let token = if ends_burst(draw, Some(&draft)) { draw } else {
                accepted += 1;
                draft
            };
            counts[token as usize] += 1;
        }
        assert_eq!(accepted, counts[draft as usize]);
        assert_eq!(counts[3], 0);
        for (count, expected) in counts.into_iter().zip([40_000, 20_000, 10_000]) {
            assert!(count.abs_diff(expected) < 700, "draft={draft} {counts:?}");
        }
    }
}

// The target and drafter both use padded tiles. A shorter block mainly
// saves vocabulary passes, not the first trunk sweep. Keep long blocks
// when the previous block paid for itself; stop on sustained net loss.
#[derive(Default)]
struct WaveBudget {
    cost: f64,
    produced: usize,
    rounds: usize,
}

impl WaveBudget {
    fn next(&mut self, cap: usize, rows: usize, us: f64, plain_us: f64) -> usize {
        self.rounds += 1;
        self.cost += us;
        self.produced += rows;
        let floor = if plain_us > 0.0 {
            self.cost / plain_us
        } else {
            (self.rounds * cap.min(6)) as f64
        };
        let grace = if self.rounds == 1 { 0.5 } else { 1.0 };
        if (self.produced as f64) < floor * grace {
            return 1;
        }
        if rows <= 6 { cap.min(8) } else { cap }
    }
}

#[test]
fn wave_tree_layout_and_cost_limits() {
    for width in 2..=16 {
        for remaining in width..=18 {
            for index in 0..width - 1 {
                let mut rows = (0..width as u32).collect::<Vec<_>>();
                let orig = rows.clone();
                if let Some(t) = WaveTree::append(&mut rows, index, 123, remaining) {
                    assert_eq!(&rows[..t.side], &orig[..t.side]);
                    assert_eq!(rows[t.side], 123);
                    let len = rows.len() - t.side;
                    assert!(rows.len() <= remaining.min(16) && t.fork + len <= t.side);
                    assert_eq!(&rows[t.side+1..], &orig[t.fork+1..t.fork+len]);
                } else { assert_eq!(rows, orig); }
            }
        }
    }
    let mut b = WaveBudget::default();
    assert_eq!(b.next(16, 5, 160., 35.), 8);
    assert_eq!(b.next(16, 8, 160., 35.), 16);
    assert_eq!(b.next(16, 1, 220., 35.), 1);
    assert_eq!(WaveBudget::default().next(7, 7, 160., 0.), 7);
}

struct WaveDraft {
    plain_us: f64,
    runner: crate::dflash_gpu::DFlashGpu,
    // Only prompt features are known to be present across requests. Never
    // restore a target checkpoint past this independently validated prefix.
    injected: Vec<u32>,
    // Keep the mmap alive for imported weight buffers.
    _sc: Sidecar,
}

impl Qwen35Gpu {
    /// Keep engine selection and prefill construction on the same device contract.
    pub fn supports_prefill(gpu: &Gpu) -> bool {
        let cm = &gpu.coopmat;
        let wave32 = gpu.has_ssc && gpu.subgroup.1 <= 32 && gpu.subgroup.2 >= 32
            && (cm.f16_m, cm.f16_n, cm.f16_k) == (16, 16, 16);
        cm.supported && (cm.f16_m == 8 || wave32)
    }

    pub fn new(
        g: &Gguf,
        cfg: &Qwen35Config,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        batch_m: usize,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::new_planned(g, cfg, sc, gpu, ctx, batch_m, load_mtp, None, #[cfg(target_os = "linux")] None)
    }

    pub fn with_dflash(g: &Gguf, cfg: &Qwen35Config, sc: &Sidecar, gpu: &Gpu, ctx: u32, path: &std::path::Path) -> Result<Self> {
        Self::new_planned(g, cfg, sc, gpu, ctx, 1, false, Some(path), #[cfg(target_os = "linux")] None)
    }

    pub fn new_planned(g: &Gguf, cfg: &Qwen35Config, sc: &Sidecar, gpu: &Gpu, ctx: u32,
        batch_m: usize, load_mtp: bool, draft_path: Option<&std::path::Path>,
        #[cfg(target_os = "linux")] plan: Option<&crate::moe_stream::linux::LoadPlan>) -> Result<Self> {
        let Some(path) = draft_path else {
            return Self::build(g, cfg, sc, gpu, ctx, batch_m, load_mtp, false, None, #[cfg(target_os = "linux")] plan);
        };
        // Validate DFlash metadata BEFORE allocating the target GPU graph so an incompatible `--draft`
        // file fails in < 1 ms without double-allocating target weights in `MTLResidencySet`!
        let draft_probe = Gguf::open(path)?;
        let dcfg = crate::dflash_gpu::DFlashConfig::from_gguf(&draft_probe)?;
        anyhow::ensure!(
            dcfg.n_embd == cfg.n_embd as usize
                && dcfg.target_layers.iter().all(|&l| l < cfg.n_layer() as usize),
            "DFlash metadata incompatible with target model"
        );
        drop(draft_probe);
        let auto = !cfg!(target_os = "macos") && std::env::var("LUNATIC_SPEC_AUTO").as_deref() == Ok("1");
        let mut model = Self::build(
            g,
            cfg,
            sc,
            gpu,
            ctx,
            if auto { 2 } else { 1 },
            auto,
            true,
            Some(&dcfg.target_layers),
            #[cfg(target_os = "linux")] plan,
        )?;
        model.load_dflash(gpu, g, sc, path)?;
        Ok(model)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(g: &Gguf, cfg: &Qwen35Config, sc: &Sidecar, gpu: &Gpu, ctx: u32,
        batch_m: usize, load_mtp: bool, dflash: bool, df_tap_layers: Option<&[usize]>,
        #[cfg(target_os = "linux")] plan: Option<&crate::moe_stream::linux::LoadPlan>) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let hd = cfg.head_dim as usize;
        let ds = cfg.d_state as usize;
        let nv = cfg.dt_rank as usize;
        let nk = cfg.n_group as usize;
        let conv_dim = cfg.conv_dim() as usize;
        let val_dim = cfg.val_dim() as usize;
        let vocab = cfg.vocab_size as usize;
        let eps = cfg.rms_eps;
        let gqa = nh / nkv;
        let q_blks = gqa.div_ceil(8);
        let n_layer = cfg.n_layer() as usize;
        let n_gdn = cfg.n_gdn() as usize;
        let n_attn = cfg.n_attn() as usize;

        let (is_moe, n_ff_dense, n_exp, k_exp, n_ff_exp, n_ff_sh, ew_scale, fused_gu) = match cfg.ffn {
            Qwen35Ffn::Dense { n_ff } => (false, n_ff as usize, 1usize, 1usize, 0usize, 0usize, 1.0f32, false),
            Qwen35Ffn::Moe { n_expert, n_expert_used, n_ff_exp, n_ff_shexp, expert_weights_scale, fused_gate_up } => {
                (true, 0, n_expert as usize, n_expert_used as usize, n_ff_exp as usize, n_ff_shexp as usize, expert_weights_scale, fused_gate_up)
            }
        };

        let is_moe_streaming = is_moe && !sc.bundles().is_empty();
        // MTP source: inline `blk.{n_layer}.nextn.*` in the trunk, else an external donor GGUF
        // (`mtp-*.gguf` sibling / `MTP/`, header-only discovery — mirrors the CUDA engine).
        let inline_mtp = cfg.has_mtp_block()
            && sc.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some();
        let mut mtp_donor: Option<(Gguf, Sidecar, usize)> = None;
        // External donors are a Linux Vulkan feature; the Metal engine path stays untouched.
        if load_mtp && !inline_mtp && cfg!(not(target_os = "macos")) {
            // Try every header-matching `*mtp*.gguf` candidate in order; skip one that fails to
            // open / is not a dense FFN block / cannot be sidecar-packed and take the next.
            for p in crate::qwen35::discover_qwen35_external_mtp_candidates(&g.path, cfg.n_embd) {
                let opened = (|| -> Result<(Gguf, Sidecar, usize)> {
                    let gm = Gguf::open(&p).with_context(|| format!("open {}", p.display()))?;
                    let mi = crate::qwen35::find_qwen35_mtp_block(&gm, cfg.n_embd)
                        .with_context(|| format!("no MTP block in {}", p.display()))?;
                    anyhow::ensure!(
                        gm.tensors.iter().any(|t| t.name == format!("blk.{mi}.ffn_gate.weight")),
                        "external MTP donor {} is not a dense FFN block (missing blk.{mi}.ffn_gate.weight)",
                        p.display()
                    );
                    let req_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
                    let scm = crate::weight_image::open(&gm, gpu, req_align, sc.working_set())?;
                    Ok((gm, scm, mi))
                })();
                match opened {
                    Ok(v) => {
                        mtp_donor = Some(v);
                        break;
                    }
                    Err(err) => eprintln!("lunatic-local: skipping external MTP {}: {err:#}", p.display()),
                }
            }
        }
        let mut has_mtp = load_mtp && (inline_mtp || mtp_donor.is_some());
        let replay_ssm = cfg!(target_os = "macos");
        // Concurrent decode slots (`--slots N`, N > 1, Vulkan & macOS Metal): `N` user slots
        // (capped at 8, one `M = B` pass) plus the single-sequence scratch at region/state slot 0.
        let slots_env = std::env::var("LUNATIC_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        let n_conc_slots = if slots_env > 1 { slots_env.min(8) } else { 0 };
        let conc_regions = if n_conc_slots > 0 { n_conc_slots + 1 } else { 1 };
        let m_cap = if replay_ssm || n_conc_slots > 0 {
            batch_m.max(8)
        } else if has_mtp {
            batch_m.clamp(2, 4)
        } else {
            1
        };
        // Auto Q8_0 KV for long ctx / MoE / large dense models (override with LUNATIC_KV_F16=1)
        let force_f16_kv = std::env::var("LUNATIC_KV_F16").ok().as_deref() == Some("1");
        let kv_q8 = !force_f16_kv && (ctx > 8192 || is_moe || e >= 4096);

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let i_dummy = alloc_f32(&mut keep, gpu, 16)?;
        let i_tab = upload_u32(&mut keep, gpu, &kernels::tables_u32())?;
        let i_ones = upload_f32(&mut keep, gpu, &vec![1.0f32; m_cap])?;
        let i_zero_ids = upload_u32(&mut keep, gpu, &vec![0u32; m_cap.max(16)])?;
        let i_ones_rw = upload_f32(&mut keep, gpu, &vec![1.0f32; m_cap.max(16)])?;
        let i_ones_ws = upload_f32(&mut keep, gpu, &vec![1.0f32; n_exp.max(1)])?;
        let mut i_dense_dedup = [i_zero_ids; 9];
        for dm in 2..=8usize {
            let mut dd = vec![0u32; 3 + dm];
            dd[0] = 1;
            dd[1] = 0;
            dd[2] = dm as u32;
            for ti in 0..dm {
                dd[3 + ti] = ti as u32;
            }
            i_dense_dedup[dm] = upload_u32(&mut keep, gpu, &dd)?;
        }
        let dec_aux = Q35DecAux { i_dummy, i_tab, i_zero_ids, i_ones_rw, i_ones_ws, i_dense_dedup };

        // Host embedding table
        let te = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("token_embd.weight")?;
        let emb_canon = Canonical::from_ggml(te.ty.context("emb ty")?).context("emb canon")?;
        let emb_row_bytes = (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = crate::moe_stream::HostEmbTable::load(g, "token_embd.weight", is_moe_streaming)?;
        let emb_scale = crate::qwen35::nvfp4_weight_scale(g, "token_embd.weight")?.unwrap_or(1.0);

        // Helper: load one FFN block (trunk or MTP)
        let load_ffn = |keep: &mut Vec<Buf>, pfx: &dyn Fn(&str) -> String| -> Result<Q35FfnW> {
            if !is_moe {
                Ok(Q35FfnW::Dense {
                    w_gate: DenseW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_gate.weight"))?,
                    w_up: DenseW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_up.weight"))?,
                    w_down: DenseW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_down.weight"))?,
                })
            } else {
                let w_router = DenseW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_gate_inp.weight"))?;
                let experts_resident = if fused_gu {
                    sc.tensor(&pfx("ffn_gate_up_exps.weight")).is_some()
                } else {
                    sc.tensor(&pfx("ffn_gate_exps.weight")).is_some()
                };
                let (w_gate_exps, w_up_exps, w_gate_up_exps, w_down_exps) = if is_moe_streaming && !experts_resident {
                    if fused_gu {
                        (None, None, Some(ExpsW::stub(i_dummy)), ExpsW::stub(i_dummy))
                    } else {
                        (Some(ExpsW::stub(i_dummy)), Some(ExpsW::stub(i_dummy)), None, ExpsW::stub(i_dummy))
                    }
                } else {
                    let (ge, ue, gue) = if fused_gu {
                        (None, None, Some(ExpsW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_gate_up_exps.weight"), n_exp)?))
                    } else {
                        (
                            Some(ExpsW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_gate_exps.weight"), n_exp)?),
                            Some(ExpsW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_up_exps.weight"), n_exp)?),
                            None,
                        )
                    };
                    let de = ExpsW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_down_exps.weight"), n_exp)?;
                    (ge, ue, gue, de)
                };
                let shexp = if sc.tensor(&pfx("ffn_up_shexp.weight")).is_some() {
                    let i_gate_inp = upload_f32(keep, gpu, &dequant_gguf_f32(g, &pfx("ffn_gate_inp_shexp.weight"))?)?;
                    let g_name = pfx("ffn_gate_shexp.weight");
                    let u_name = pfx("ffn_up_shexp.weight");
                    let w_gate_up = DenseW::try_upload_merged_pair(gpu, g, sc, keep, i_dummy, &g_name, &u_name)?;
                    let (w_gate, w_up) = if let Some(ref gu) = w_gate_up {
                        let dummy_w = DenseW { ci: i_dummy, pi: i_dummy, canon: gu.canon, k: gu.k, rows: gu.rows / 2, ws: None };
                        (dummy_w.clone(), dummy_w)
                    } else {
                        (
                            DenseW::upload(gpu, g, sc, keep, i_dummy, &g_name)?,
                            DenseW::upload(gpu, g, sc, keep, i_dummy, &u_name)?,
                        )
                    };
                    let w_down = DenseW::upload(gpu, g, sc, keep, i_dummy, &pfx("ffn_down_shexp.weight"))?;
                    Some(Q35ShExpW { i_gate_inp, w_gate, w_up, w_gate_up, w_down })
                } else {
                    None
                };
                Ok(Q35FfnW::Moe {
                    w_router,
                    w_gate_exps,
                    w_up_exps,
                    w_gate_up_exps,
                    w_down_exps,
                    shexp,
                })
            }
        };

        // Upload all trunk blocks
        let mut blocks: Vec<Q35BlockW> = Vec::with_capacity(n_layer);
        let mut gdn_i = 0u32;
        let mut attn_i = 0u32;
        for il in 0..n_layer {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let i_post_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("post_attention_norm.weight"))?)?;
            let mixer = if cfg.is_recr[il] {
                let gi = gdn_i;
                gdn_i += 1;
                let w_qkv = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_qkv.weight"))?;
                let w_gate = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_gate.weight"))?;
                let w_ba = upload_concat_ba_f16(gpu, g, &mut keep, i_dummy, &pfx("ssm_beta.weight"), &pfx("ssm_alpha.weight"), e as u32, nv as u32)?;
                let i_ssm_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_conv1d.weight"))?)?;
                let i_ssm_dt = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_dt.bias"))?)?;
                let i_ssm_a = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_a"))?)?;
                let i_ssm_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &pfx("ssm_norm.weight"))?)?;
                let w_out = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("ssm_out.weight"))?;
                Q35MixerW::Gdn { gdn_idx: gi, w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out }
            } else {
                let ai = attn_i;
                attn_i += 1;
                let w_q = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_q.weight"))?;
                let w_k = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_k.weight"))?;
                let w_v = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_v.weight"))?;
                let mut qkn = dequant_gguf_f32(g, &pfx("attn_q_norm.weight"))?;
                qkn.extend(dequant_gguf_f32(g, &pfx("attn_k_norm.weight"))?);
                let i_qk_norms = upload_f32(&mut keep, gpu, &qkn)?;
                let w_out = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &pfx("attn_output.weight"))?;
                Q35MixerW::Attn { attn_idx: ai, w_q, w_k, w_v, i_qk_norms, w_out }
            };
            let ffn = load_ffn(&mut keep, &pfx)?;
            blocks.push(Q35BlockW { i_attn_norm, mixer, i_post_norm, ffn });
        }

        let i_output_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let (w_lm_head, q6kp_lo2_u32) = {
            let name = cfg.output_weight_name();
            let q6kp_name = format!("{name}.q6kp");
            if std::env::var("LUNATIC_NO_Q6KP").ok().as_deref() != Some("1")
                && n_conc_slots == 0
                && sc.tensor(&q6kp_name).is_some()
                && vocab >= 16_384
                && e % 256 == 0
            {
                // Zero-copy pre-packed `Q6KP` planar LM head inside `.moe.qsc` v2 (`0 MiB` extra RAM, 4x less LM-head traffic!)
                let w = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, &q6kp_name)?;
                let lo2_off_u32 = (vocab * (e / 256) * 32) as u32;
                (w, Some(lo2_off_u32))
            } else {
                let ent = sc.tensor(name).with_context(|| format!("missing {name} in sidecar"))?;
                // On tight-UMA Macs (< 24 GiB heap), keep `output.weight` zero-copy from `.qsc` instead of
                // allocating a duplicate 520 MiB planar Q6KP buffer (`pipe_q4_mm_q8` handles M=4 verify natively!).
                let tight_macos_uma = cfg!(target_os = "macos")
                    && (dflash || gpu.device_local_heap_bytes() < (24u64 << 30));
                let use_q6kp = !tight_macos_uma
                    && n_conc_slots == 0
                    && ent.canonical == Canonical::Q6K
                    && vocab >= 16_384
                    && e % 256 == 0
                    && std::env::var("LUNATIC_NO_Q6KP").ok().as_deref() != Some("1");
                if use_q6kp {
                    let (planar, lo2_off_u32) = repack_q6k_to_q6kp_cpu(sc.codes(ent), vocab, e);
                    let cb = gpu.alloc(planar.len() as u64)?;
                    gpu.write_buf(&cb, &planar)?;
                    keep.push(cb);
                    let ci = keep.len() - 1;
                    let pb = kernels::upload_sidecar_stream(gpu, sc, ent.params_off, sc.params(ent))?;
                    keep.push(pb);
                    let pi = keep.len() - 1;
                    sc.advise_dontneed(ent);
                    (DenseW { ci, pi, canon: Canonical::Q6K, k: e as u32, rows: vocab as u32, ws: None }, Some(lo2_off_u32))
                } else {
                    (DenseW::upload(gpu, g, sc, &mut keep, i_dummy, name)?, None)
                }
            }
        };
        let moe_streamer = if is_moe_streaming {
            let dflash_res = if dflash { 640u64 << 20 } else { 0 };
            let head_u32_est = if kv_q8 { 68u64 } else { (hd / 2) as u64 };
            let kv_bytes_exact = (ctx as u64)
                .saturating_mul((n_attn + usize::from(has_mtp)) as u64)
                .saturating_mul(2 * (nkv as u64) * head_u32_est * 4)
                .saturating_mul(conc_regions as u64);
            let extra_state_exact = if n_conc_slots > 0 {
                let per_slot = (n_gdn * nv * ds * ds * 4
                    + n_gdn * conv_dim * (cfg.conv_kernel as usize - 1) * 4) as u64;
                per_slot.saturating_mul((2 * n_conc_slots) as u64)
            } else {
                0
            };
            // Exact live `i_kv_cache` + multislot state/snapshots + compact 256 MiB margin for history anchors.
            let kv_res = kv_bytes_exact
                .saturating_add(extra_state_exact)
                .saturating_add(256u64 << 20)
                .saturating_add(dflash_res);
            let ms = crate::moe_stream::ModelMoeStreamer::new(
                gpu,
                g,
                sc,
                &mut keep,
                i_dummy,
                n_layer,
                k_exp,
                m_cap,
                kv_res,
                #[cfg(target_os = "linux")] plan,
            )?;
            for (il, blk) in blocks.iter_mut().enumerate() {
                if let Q35FfnW::Moe {
                    ref mut w_gate_exps,
                    ref mut w_up_exps,
                    ref mut w_gate_up_exps,
                    ref mut w_down_exps,
                    ..
                } = blk.ffn
                {
                    let lb = ms.layer_bindings(il);
                    if fused_gu {
                        let ws = ExpsW::upload_nvfp4_scales(gpu, g, &mut keep, &format!("blk.{il}.ffn_gate_up_exps.weight"), n_exp)?;
                        *w_gate_up_exps = Some(ExpsW::from_stream(lb.w13, ws)?);
                    } else {
                        let ws_g = ExpsW::upload_nvfp4_scales(gpu, g, &mut keep, &format!("blk.{il}.ffn_gate_exps.weight"), n_exp)?;
                        let ws_u = ExpsW::upload_nvfp4_scales(gpu, g, &mut keep, &format!("blk.{il}.ffn_up_exps.weight"), n_exp)?;
                        *w_gate_exps = Some(ExpsW::from_stream(lb.w13, ws_g)?);
                        *w_up_exps = Some(ExpsW::from_stream(
                            lb.up.context("Qwen35MoE split expects SplitGateUpDown bundle")?,
                            ws_u,
                        )?);
                    }
                    let ws_d = ExpsW::upload_nvfp4_scales(gpu, g, &mut keep, &format!("blk.{il}.ffn_down_exps.weight"), n_exp)?;
                    *w_down_exps = ExpsW::from_stream(lb.down, ws_d)?;
                }
            }
            Some(ms)
        } else {
            None
        };
        // Pre-compute 4-layer `gamma`-corrected stacked `Q8_0` Deep Lookahead Routers (`[H * n_exp, e]`)!
        let mut la_routers: Vec<Option<(DenseW, usize)>> = vec![None; n_layer];
        let mut la_horizons: Vec<usize> = vec![0; n_layer];
        if is_moe_streaming {
            let mut post_norms_f32: Vec<Vec<f32>> = Vec::with_capacity(n_layer);
            let mut routers_f32: Vec<Vec<f32>> = Vec::with_capacity(n_layer);
            for il in 0..n_layer {
                post_norms_f32.push(dequant_gguf_f32(g, &format!("blk.{il}.post_attention_norm.weight"))?);
                routers_f32.push(dequant_gguf_f32(g, &format!("blk.{il}.ffn_gate_inp.weight"))?);
            }
            for il in 0..n_layer {
                let h_la = (n_layer - 1 - il).min(crate::moe_stream::DEEP_LA_HORIZON);
                if h_la == 0 {
                    continue;
                }
                let fut: Vec<(&[f32], &[f32])> = (1..=h_la)
                    .map(|k| (routers_f32[il + k].as_slice(), post_norms_f32[il + k].as_slice()))
                    .collect();
                let (codes, params) =
                    crate::moe_stream::quantize_gamma_lookahead_q8(&fut, &post_norms_f32[il], e);
                let cb = gpu.alloc(codes.len() as u64)?;
                gpu.write_buf(&cb, &codes)?;
                keep.push(cb);
                let ci = keep.len() - 1;
                let pb = gpu.alloc(params.len() as u64)?;
                gpu.write_buf(&pb, &params)?;
                keep.push(pb);
                let pi = keep.len() - 1;
                la_routers[il] = Some((
                    DenseW {
                        ci,
                        pi,
                        canon: Canonical::Q8,
                        k: e as u32,
                        rows: (h_la * n_exp) as u32,
                        ws: None,
                    },
                    h_la,
                ));
                la_horizons[il] = h_la;
            }
        }
        let (i_res_mask, res_words_per_layer, cache_bias) = match moe_streamer.as_ref() {
            Some(ms) => (ms.res_mask_buf_idx(), ms.res_words_per_layer(), ms.cache_bias()),
            None => (i_dummy, 0u32, 0.0f32),
        };
        // Draft-only compact Q4_K LM head for MTP proposals (~65K rows + pinned special tokens -> 5.5x faster draft!).
        let mtp_vocab: u32 = std::env::var("QWEN35_MTP_VOCAB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536)
            .min(vocab as u32);
        // Optional MTP weights: inline `blk.{n_layer}` from the trunk, or the donor's block.
        // The draft LM head always comes from the trunk's output weight.
        let mut w_mtp_output: Option<DenseW> = None;
        let mut mtp_id_map: Option<Vec<u32>> = None;
        let mut mtp_w: Option<Q35MtpW> = None;
        if has_mtp {
            let external = mtp_donor.is_some();
            let built = (|| -> Result<(Option<(DenseW, Vec<u32>)>, Q35MtpW)> {
                let head = if mtp_vocab > 0 && (e % 256 == 0) {
                    Some(upload_mtp_lm_head_q4k(gpu, g, &mut keep, cfg.output_weight_name(), mtp_vocab)?)
                } else {
                    None
                };
                let (g_m, sc_m, mi): (&Gguf, &Sidecar, usize) = match &mtp_donor {
                    Some((gm, scm, mi)) => (gm, scm, *mi),
                    None => (g, sc, n_layer),
                };
                let pfx = |s: &str| format!("blk.{mi}.{s}");
                let mut eh_norms = dequant_gguf_f32(g_m, &pfx("nextn.enorm.weight"))?;
                eh_norms.extend(dequant_gguf_f32(g_m, &pfx("nextn.hnorm.weight"))?);
                let i_enorm_hnorm = upload_f32(&mut keep, gpu, &eh_norms)?;
                let w_eh_proj = DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx("nextn.eh_proj.weight"))?;
                let i_attn_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g_m, &pfx("attn_norm.weight"))?)?;
                let w_q = DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx("attn_q.weight"))?;
                let w_k = DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx("attn_k.weight"))?;
                let w_v = DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx("attn_v.weight"))?;
                let mut qkn = dequant_gguf_f32(g_m, &pfx("attn_q_norm.weight"))?;
                qkn.extend(dequant_gguf_f32(g_m, &pfx("attn_k_norm.weight"))?);
                let i_qk_norms = upload_f32(&mut keep, gpu, &qkn)?;
                let w_out = DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx("attn_output.weight"))?;
                let i_post_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g_m, &pfx("post_attention_norm.weight"))?)?;
                let ffn = if external {
                    Q35FfnW::Dense {
                        w_gate: DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx("ffn_gate.weight"))?,
                        w_up: DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx("ffn_up.weight"))?,
                        w_down: DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx("ffn_down.weight"))?,
                    }
                } else {
                    load_ffn(&mut keep, &pfx)?
                };
                let i_shared_head_norm = if g_m.tensors.iter().any(|t| t.name == pfx("nextn.shared_head_norm.weight")) {
                    upload_f32(&mut keep, gpu, &dequant_gguf_f32(g_m, &pfx("nextn.shared_head_norm.weight"))?)?
                } else {
                    i_output_norm
                };
                Ok((
                    head,
                    Q35MtpW {
                        kv_layer: n_attn as u32,
                        i_enorm_hnorm,
                        w_eh_proj,
                        i_attn_norm,
                        w_q,
                        w_k,
                        w_v,
                        i_qk_norms,
                        w_out,
                        i_post_norm,
                        ffn,
                        i_shared_head_norm,
                    },
                ))
            })();
            match built {
                Ok((head, w)) => {
                    if let Some((dw, map)) = head {
                        w_mtp_output = Some(dw);
                        mtp_id_map = Some(map);
                    }
                    mtp_w = Some(w);
                    if let Some((_, _, mi)) = &mtp_donor {
                        eprintln!("lunatic-local: external MTP loaded (blk.{mi})");
                    }
                }
                Err(err) if external => {
                    eprintln!("lunatic-local: skipping external MTP: {err:#}");
                    has_mtp = false;
                }
                Err(err) => return Err(err),
            }
        }

        // Deep dense Wave32 targets accumulate enough recurrent rounding error
        // to change greedy decisions even with F16 KV. Keep the 27B state in
        // F32; smaller models retain the bandwidth-saving half-width state.
        let gdn_f16 = match std::env::var("QWEN35_GDN_F32").as_deref() {
            Ok("1" | "true") => false,
            Ok("0" | "false") => true,
            _ => !(use_qsa_wave32(gpu) && !is_moe && n_gdn >= 48),
        };
        let n_state_slots = (if replay_ssm || !has_mtp { 1 } else { m_cap + 1 }).max(conc_regions);
        let gdn_state_elems = n_gdn * nv * ds * ds;
        let gdn_state_bytes = gdn_state_elems * if gdn_f16 { 2 } else { 4 };
        let gdn_snap_stride = (gdn_state_elems as u32) | if gdn_f16 { 0x8000_0000 } else { 0 };
        let i_gdn_state = alloc_bytes(&mut keep, gpu, (n_state_slots * gdn_state_bytes) as u64)?;
        let gdn_conv_elems = n_gdn * conv_dim * (cfg.conv_kernel as usize - 1);
        let gdn_conv_bytes = gdn_conv_elems * 4;
        let i_gdn_conv = alloc_f32(&mut keep, gpu, n_state_slots * gdn_conv_elems)?;

        let total_kv_layers = n_attn + usize::from(has_mtp);
        let head_u32 = if kv_q8 { 68usize } else { hd / 2 };
        let kv_row_bytes = 2 * nkv * head_u32 * 4;
        let kv_elems_u32 = total_kv_layers * ctx as usize * 2 * nkv * head_u32;
        let i_kv_cache = alloc_f32(&mut keep, gpu, kv_elems_u32 * conc_regions)?;

        let no_batch_prefix = matches!(
            std::env::var("LUNATIC_NO_BATCH_PREFIX").ok().as_deref(),
            Some("1" | "true")
        );
        let mut slot_prefix_snaps = Vec::new();
        if n_conc_slots > 0 && !no_batch_prefix {
            slot_prefix_snaps.reserve(n_conc_slots);
            for _ in 0..n_conc_slots {
                let i_gs = alloc_bytes(&mut keep, gpu, gdn_state_bytes as u64)?;
                let i_gc = alloc_f32(&mut keep, gpu, gdn_conv_elems)?;
                slot_prefix_snaps.push(Q35BatchSlotSnap {
                    i_gdn_state: i_gs,
                    i_gdn_conv: i_gc,
                    tokens: Vec::new(),
                });
            }
        }

        let single_bank = n_conc_slots > 0
            || matches!(
                std::env::var("LUNATIC_SINGLE_BANK").ok().as_deref(),
                Some("1" | "true")
            );
        #[cfg(target_os = "linux")]
        let single_bank = single_bank || plan.is_some_and(|p| !p.history);
        let max_banks = if single_bank {
            1
        } else if cfg!(target_os = "macos") {
            Q35_DEFAULT_MAX_BANKS
        } else {
            N_PREFIX_SLOTS
        };
        let max_anchors = if single_bank { 4 } else { Q35_MAX_TOTAL_ANCHORS };
        let heap = gpu.device_local_heap_bytes() as usize;
        let used_est = (gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as usize)
            .max(sc.raw_bytes().len());
        let free_est = heap.saturating_sub(used_est);
        let min_budget = if is_moe_streaming {
            (gdn_state_bytes * 2).max(128 << 20)
        } else {
            (gdn_state_bytes * 4).max(160 << 20)
        };
        let cap_budget = if is_moe_streaming { 256 << 20 } else { 1536 << 20 };
        let max_budget = (free_est / 3).clamp(min_budget, cap_budget.max(min_budget));
        #[cfg(target_os = "linux")]
        let max_budget = match plan {
            Some(p) => (128usize << 20).max((gdn_state_bytes + gdn_conv_bytes) * 2)
                + if p.history { 128 << 20 } else { 0 },
            None => max_budget,
        };
        let history_cache = Q35HistoryCache::new(max_banks, max_anchors, max_budget);

        // Decode scratch buffers
        // 32 words: single-slot frames use [0..8]; multislot decode (frame[6] bit 0x04000000, Linux
        // Vulkan) adds frame[13] KV slot stride and per-row frames [16 + m] pos, [24 + m] slot.
        let i_frame = alloc_f32(&mut keep, gpu, 32)?;
        let i_h = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_h_norm = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_cur = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_cur_q8 = alloc_bytes(&mut keep, gpu, (m_cap * e) as u64)?;
        let i_cur_sa = alloc_f32(&mut keep, gpu, m_cap * (e / 32))?;
        let i_sub = alloc_f32(&mut keep, gpu, m_cap * e)?;

        // GDN / Attn scratch (`ReplaySSM` on macOS gives each GDN layer a compact `[m_cap, conv_dim]` + `[m_cap, 2*nv]`
        // slot (~7.5 MiB total at M=8) so `commit_state` replays accepted tokens in <0.3 ms with single-slot GDN state!)
        let i_qkv = alloc_f32(&mut keep, gpu, m_cap * conv_dim)?;
        let i_z = alloc_f32(&mut keep, gpu, m_cap * val_dim)?;
        let i_qkv_silu = alloc_f32(&mut keep, gpu, m_cap * conv_dim)?;
        let i_ba = alloc_f32(&mut keep, gpu, m_cap * 2 * nv)?;
        let mut i_qkv_layers = Vec::with_capacity(if replay_ssm { n_gdn } else { 0 });
        let mut i_ba_layers = Vec::with_capacity(if replay_ssm { n_gdn } else { 0 });
        if replay_ssm {
            for _ in 0..n_gdn {
                i_qkv_layers.push(alloc_f32(&mut keep, gpu, m_cap * conv_dim)?);
                i_ba_layers.push(alloc_f32(&mut keep, gpu, m_cap * 2 * nv)?);
            }
        }
        let i_dec_taps = if let Some(tl) = df_tap_layers.filter(|_| replay_ssm) {
            let stride_b = (tl.len() * e * 2) as u64;
            let idx = alloc_bytes(&mut keep, gpu, (m_cap as u64) * stride_b)?;
            Some((idx, stride_b))
        } else {
            None
        };
        let i_gb = alloc_f32(&mut keep, gpu, m_cap * 2 * nv)?;
        let i_gdn_out = alloc_f32(&mut keep, gpu, m_cap * val_dim)?;
        let i_gdn_q8 = alloc_bytes(&mut keep, gpu, (m_cap * val_dim) as u64)?;
        let i_gdn_sa = alloc_f32(&mut keep, gpu, m_cap * (val_dim / 32))?;

        let i_q_full = alloc_f32(&mut keep, gpu, m_cap * nh * 2 * hd)?;
        let i_k_in = alloc_f32(&mut keep, gpu, m_cap * nkv * hd)?;
        let i_v_in = alloc_f32(&mut keep, gpu, m_cap * nkv * hd)?;
        let i_q_buf = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let i_gate_buf = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let split_k = if use_qsa_wave32(gpu) { 32 } else { 8 };
        let i_part_o = alloc_f32(&mut keep, gpu, m_cap * split_k as usize * nh * hd)?;
        let i_part_ml = alloc_f32(&mut keep, gpu, m_cap * split_k as usize * nh * 2)?;
        let i_attn_q8 = alloc_bytes(&mut keep, gpu, (m_cap * nh * hd) as u64)?;
        let i_attn_sa = alloc_f32(&mut keep, gpu, m_cap * nh * (hd / 32))?;

        // Dense / MoE FFN decode scratch
        let i_ff_gate = alloc_f32(&mut keep, gpu, m_cap * n_ff_dense.max(k_exp * n_ff_exp * if fused_gu { 2 } else { 1 }))?;
        let i_ff_up = alloc_f32(&mut keep, gpu, m_cap * n_ff_dense.max(k_exp * n_ff_exp))?;
        let i_ff_q8 = alloc_bytes(&mut keep, gpu, (m_cap * n_ff_dense.max(k_exp * n_ff_exp)) as u64)?;
        let i_ff_sa = alloc_f32(&mut keep, gpu, m_cap * n_ff_dense.max(k_exp * n_ff_exp) / 32)?;
        let i_router = alloc_f32(&mut keep, gpu, m_cap * n_exp)?;
        let i_exp_ids = alloc_f32(&mut keep, gpu, m_cap * k_exp)?;
        let i_exp_rw = alloc_f32(&mut keep, gpu, m_cap * k_exp)?;
        let la_h_max = crate::moe_stream::DEEP_LA_HORIZON;
        let i_la_router = alloc_f32(&mut keep, gpu, if is_moe_streaming { la_h_max * n_exp } else { 4 })?;
        let i_la_ids = alloc_f32(&mut keep, gpu, if is_moe_streaming { la_h_max * 32 } else { 4 })?;
        let i_la_rw = alloc_f32(&mut keep, gpu, if is_moe_streaming { la_h_max * 32 } else { 4 })?;
        let i_exp_dedup = alloc_f32(&mut keep, gpu, 1 + m_cap * k_exp * (2 + m_cap))?;
        let i_exp_down = alloc_f32(&mut keep, gpu, m_cap * k_exp * e)?;
        let i_sh_gate = alloc_f32(&mut keep, gpu, m_cap * 2 * n_ff_sh.max(1))?;
        let i_sh_up = alloc_f32(&mut keep, gpu, m_cap * n_ff_sh.max(1))?;
        let i_sh_q8 = alloc_bytes(&mut keep, gpu, (m_cap * n_ff_sh.max(32)) as u64)?;
        let i_sh_sa = alloc_f32(&mut keep, gpu, m_cap * n_ff_sh.max(32) / 32)?;
        // SwiGLU f32 mirror `[M, n_ff_sh]` for `sh.w_down` when it reads f32 activations. Separate from
        // `i_sh_gate`: with a merged gate+up buffer that one is `[M, 2*n_ff_sh]`, so an in-place mirror
        // at stride `n_ff_sh` would overwrite the neighbouring row's up-half (a cross-slot race at M > 1).
        let i_sh_norm = alloc_f32(&mut keep, gpu, m_cap * n_ff_sh.max(1))?;
        let i_sh_down = alloc_f32(&mut keep, gpu, m_cap * e)?;

        // Optional M=4 burst-verification scratch & backup state (for lossless ShadowBurstDrafter & DFlash W<=64!)
        let can_burst_ver = gpu.coopmat.supported
            && (cfg!(target_os = "macos")
                || (q6kp_lo2_u32.is_some() && (is_moe || e < 4096))
                || (dflash && use_qsa_wave32(gpu) && matches!(w_lm_head.canon, Canonical::Q5K | Canonical::Q6K)));
        let i_logits = keep.len();
        keep.push(gpu.alloc_readback(((m_cap * vocab).max(1) * 4) as u64)?);
        let am_rows = if can_burst_ver || dflash { m_cap.max(4) } else { m_cap };
        let i_am_vals = alloc_f32(&mut keep, gpu, am_rows * 64)?;
        let i_am_idxs = alloc_f32(&mut keep, gpu, am_rows * 64)?;
        let i_argmax = alloc_f32(&mut keep, gpu, m_cap)?;
        // Tiny Q6KP scratch buffers (~1.0 MiB for M=1..2)
        let i_q6kp_xm = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { m_cap * (e / 16) * 4 } else { 4 })?;
        let i_q6kp_up = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { m_cap * vocab } else { 4 })?;
        let i_q6kp_met = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { 2100 } else { 4 })?;
        let i_ver_h4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * e } else { 4 })?;
        let i_ver_hn4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * e } else { 4 })?;
        let i_ver_q8_4 = alloc_bytes(&mut keep, gpu, if can_burst_ver { (4 * e) as u64 } else { 4 })?;
        let i_ver_sa_4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * (e / 32) } else { 4 })?;
        let i_ver_xm4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * (e / 16) * 4 } else { 4 })?;
        let i_ver_up4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 * vocab } else { 4 })?;
        let i_ver_met4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 2200 } else { 4 })?;
        let i_ver_am4 = alloc_f32(&mut keep, gpu, if can_burst_ver { 4 } else { 4 })?;
        let i_ver_gdn_state = alloc_bytes(&mut keep, gpu, if can_burst_ver { gdn_state_bytes as u64 } else { 16 })?;
        let i_ver_gdn_conv = alloc_f32(&mut keep, gpu, if can_burst_ver { gdn_conv_elems } else { 4 })?;
        let i_ver_mtp_h = alloc_f32(&mut keep, gpu, if can_burst_ver && has_mtp { e } else { 4 })?;
        if can_burst_ver {
            gpu.write_buf(&keep[i_ver_h4], &vec![0u8; 4 * e * 4])?;
        }

        // MTP scratch buffers
        let i_mtp_tok_emb = alloc_f32(&mut keep, gpu, e)?;
        let i_mtp_h_in = alloc_f32(&mut keep, gpu, e)?;
        let i_mtp_eh_f32 = alloc_f32(&mut keep, gpu, 2 * e)?;
        let i_mtp_eh_q8 = alloc_bytes(&mut keep, gpu, (2 * e) as u64)?;
        let i_mtp_eh_sa = alloc_f32(&mut keep, gpu, 2 * e / 32)?;
        let i_mtp_h = alloc_f32(&mut keep, gpu, e)?;
        let i_mtp_frame = alloc_f32(&mut keep, gpu, 8)?;
        let i_mtp_argmax = alloc_f32(&mut keep, gpu, 1)?;

        #[derive(Clone, Copy)]
        struct Q35MoeSplit {
            split_at: usize,
            routed_start: usize,
            down_start: usize,
            combine_start: usize,
        }

        // Helper: append one FFN decode block (`Dense` or `Moe`), returning the MoE split offset if MoE.
        let append_ffn_dec = |steps: &mut Vec<Q35Step>,
                              pipes: &mut Vec<Pipe>,
                              m: u32,
                              il_opt: Option<usize>,
                              ffn: &Q35FfnW,
                              la_router: Option<(&DenseW, usize)>,
                              h_buf: usize|
         -> Result<Option<Q35MoeSplit>> {
            let d = &keep[i_dummy];
            match ffn {
                Q35FfnW::Dense { w_gate, w_up, w_down } => {
                    let (pg, pug, gxg, gyg) = w_gate.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_ff_gate, dec_aux)?;
                    let (pu, puu, gxu, gyu) = w_up.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_ff_up, dec_aux)?;
                    steps.push(Q35Step(pg, pug, gxg, gyg, true));
                    steps.push(Q35Step(pu, puu, gxu, gyu, false));

                    let p_sw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_ff_gate], &keep[i_ff_up], &keep[i_ff_gate], &keep[i_ff_q8], &keep[i_ff_sa], d)?);
                    steps.push(Q35Step(p_sw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_dense as u32, (n_ff_dense / 32) as u32, 0, u32::from(!use_qsa_wave32(gpu) || !w_down.packed_only(m)), 0, 0.0, 0.0), (n_ff_dense as u32).div_ceil(256), m, true));

                    let (pd, pud, gxd, gyd) = w_down.pipe_m(gpu, &keep, pipes, m, i_ff_gate, i_ff_q8, i_ff_sa, i_sub, dec_aux)?;
                    steps.push(Q35Step(pd, pud, gxd, gyd, true));
                    Ok(None)
                }
                Q35FfnW::Moe { w_router, w_gate_exps, w_up_exps, w_gate_up_exps, w_down_exps, shexp } => {
                    let stream_split = is_moe_streaming;
                    let stream_m1 = is_moe_streaming && m == 1;
                    let (pr, pur, gxr, gyr) = w_router.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_router, dec_aux)?;
                    steps.push(Q35Step(pr, pur, gxr, gyr, true));
                    if let Some((w_la, _)) = la_router.filter(|_| stream_m1) {
                        let (plr, pulr, gxlr, gylr) = w_la.pipe_m(gpu, &keep, pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_la_router, dec_aux)?;
                        steps.push(Q35Step(plr, pulr, gxlr, gylr, false));
                    }
                    if !stream_split {
                        if let Some(sh) = shexp {
                            if let Some(ref w_gu) = sh.w_gate_up {
                                let (psgu, pusgu, gxsgu, gysgu) = w_gu.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_sh_gate, dec_aux)?;
                                steps.push(Q35Step(psgu, pusgu, gxsgu, gysgu, false));
                            } else {
                                let (psg, pusg, gxsg, gysg) = sh.w_gate.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_sh_gate, dec_aux)?;
                                let (psu, pusu, gxsu, gysu) = sh.w_up.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_sh_up, dec_aux)?;
                                steps.push(Q35Step(psg, pusg, gxsg, gysg, false));
                                steps.push(Q35Step(psu, pusu, gxsu, gysu, false));
                            }
                        }
                    }

                    let fuse_dedup = u32::from(m > 1);
                    let eff_bias = if is_moe_streaming && il_opt.is_some() { cache_bias } else { 0.0 };
                    let mask_off = il_opt.map_or(0u32, |l| (l as u32) * res_words_per_layer);
                    let mask_buf = if eff_bias > 0.0 { &keep[i_res_mask] } else { d };
                    let p_top = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_ROUTER_TOP8, m, &keep[i_router], mask_buf, d, &keep[i_exp_ids], &keep[i_exp_rw], &keep[i_exp_dedup])?);
                    steps.push(Q35Step(p_top, q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k_exp as u32, fuse_dedup, mask_off, 4, ew_scale, eff_bias), 1, if fuse_dedup != 0 { 1 } else { m }, true));
                    if let Some((_, h_la)) = la_router.filter(|_| stream_m1) {
                        let p_ltop = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_ROUTER_TOP8, 1, &keep[i_la_router], d, d, &keep[i_la_ids], &keep[i_la_rw], d)?);
                        steps.push(Q35Step(p_ltop, q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k_exp as u32, 0, 0, 0, ew_scale, 0.0), 1, h_la as u32, false));
                    }

                    if !stream_split {
                        if let Some(sh) = shexp {
                            let fused_sh = sh.w_gate_up.is_some();
                            let up_b = if fused_sh { d } else { &keep[i_sh_up] };
                            let p_shsw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_sh_gate], up_b, &keep[i_sh_norm], &keep[i_sh_q8], &keep[i_sh_sa], d)?);
                            steps.push(Q35Step(p_shsw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_sh as u32, (n_ff_sh / 32) as u32, u32::from(fused_sh), 1, 0, 0.0, 0.0), (n_ff_sh as u32).div_ceil(256), m, false));
                        }
                    }

                    let split_at = steps.len();
                    if stream_split {
                        if let Some(sh) = shexp {
                            if let Some(ref w_gu) = sh.w_gate_up {
                                let (psgu, pusgu, gxsgu, gysgu) = w_gu.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_sh_gate, dec_aux)?;
                                steps.push(Q35Step(psgu, pusgu, gxsgu, gysgu, true));
                            } else {
                                let (psg, pusg, gxsg, gysg) = sh.w_gate.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_sh_gate, dec_aux)?;
                                let (psu, pusu, gxsu, gysu) = sh.w_up.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_sh_up, dec_aux)?;
                                steps.push(Q35Step(psg, pusg, gxsg, gysg, true));
                                steps.push(Q35Step(psu, pusu, gxsu, gysu, false));
                            }
                            let fused_sh = sh.w_gate_up.is_some();
                            let up_b = if fused_sh { d } else { &keep[i_sh_up] };
                            let p_shsw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_sh_gate], up_b, &keep[i_sh_norm], &keep[i_sh_q8], &keep[i_sh_sa], d)?);
                            steps.push(Q35Step(p_shsw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_sh as u32, (n_ff_sh / 32) as u32, u32::from(fused_sh), 1, 0, 0.0, 0.0), (n_ff_sh as u32).div_ceil(256), m, true));
                            let (psd, pusd, gxsd, gysd) = sh.w_down.pipe_m(gpu, &keep, pipes, m, i_sh_norm, i_sh_q8, i_sh_sa, i_sh_down, dec_aux)?;
                            steps.push(Q35Step(psd, pusd, gxsd, gysd, true));
                        }
                    }

                    let routed_start = steps.len();
                    let ids_idx = if m > 1 { i_exp_dedup } else { i_exp_ids };
                    let first_routed_bar = !(stream_split && shexp.is_some());
                    if let Some(gu) = w_gate_up_exps {
                        let (pgu, pugu, gxgu, gygu) = gu.pipe_m(gpu, &keep, pipes, m, i_cur_q8, i_cur_sa, ids_idx, i_exp_rw, i_ff_gate, 0, k_exp as u32, dec_aux)?;
                        steps.push(Q35Step(pgu, pugu, gxgu, gygu, first_routed_bar));
                        let p_esw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_ff_gate], d, d, &keep[i_ff_q8], &keep[i_ff_sa], d)?);
                        steps.push(Q35Step(p_esw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_exp as u32, (n_ff_exp / 32) as u32, 1, 0, 0, 0.0, 0.0), (n_ff_exp as u32).div_ceil(256), m * k_exp as u32, true));
                    } else {
                        let ge = w_gate_exps.as_ref().unwrap();
                        let ue = w_up_exps.as_ref().unwrap();
                        let (pge, puge, gxge, gyge) = ge.pipe_m(gpu, &keep, pipes, m, i_cur_q8, i_cur_sa, ids_idx, i_exp_rw, i_ff_gate, 0, k_exp as u32, dec_aux)?;
                        let (pue, puue, gxue, gyue) = ue.pipe_m(gpu, &keep, pipes, m, i_cur_q8, i_cur_sa, ids_idx, i_exp_rw, i_ff_up, 0, k_exp as u32, dec_aux)?;
                        steps.push(Q35Step(pge, puge, gxge, gyge, first_routed_bar));
                        steps.push(Q35Step(pue, puue, gxue, gyue, false));
                        let p_esw = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_ff_gate], &keep[i_ff_up], d, &keep[i_ff_q8], &keep[i_ff_sa], d)?);
                        steps.push(Q35Step(p_esw, q4_op_push(Q4_OP_SWIGLU_Q, n_ff_exp as u32, (n_ff_exp / 32) as u32, 0, 0, 0, 0.0, 0.0), (n_ff_exp as u32).div_ceil(256), m * k_exp as u32, true));
                    }

                    if !stream_split {
                        if let Some(sh) = shexp {
                            let (psd, pusd, gxsd, gysd) = sh.w_down.pipe_m(gpu, &keep, pipes, m, i_sh_norm, i_sh_q8, i_sh_sa, i_sh_down, dec_aux)?;
                            steps.push(Q35Step(psd, pusd, gxsd, gysd, false));
                        }
                    }
                    let down_start = steps.len();
                    let (pde, pude, gxde, gyde) = w_down_exps.pipe_m(gpu, &keep, pipes, m, i_ff_q8, i_ff_sa, ids_idx, i_exp_rw, i_exp_down, 1, k_exp as u32, dec_aux)?;
                    steps.push(Q35Step(pde, pude, gxde, gyde, true));
                    let combine_start = steps.len();

                    let sh_gw = shexp.as_ref().map(|s| &keep[s.i_gate_inp]).unwrap_or(d);
                    let sh_dn = if shexp.is_some() { &keep[i_sh_down] } else { d };
                    let p_cmb = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_MOE_SHEXP_COMBINE, m, &keep[i_exp_down], sh_dn, &keep[i_cur], sh_gw, &keep[i_ones], &keep[h_buf])?);
                    steps.push(Q35Step(p_cmb, q4_op_push(Q4_OP_MOE_SHEXP_COMBINE, e as u32, k_exp as u32, 1, 0, 0, 0.0, 0.0), 1, m, true));
                    Ok(Some(Q35MoeSplit { split_at, routed_start, down_start, combine_start }))
                }
            }
        };

        // Helper: append one full-attention mixer decode block (used by trunk attn AND MTP!)
        let append_attn_dec = |steps: &mut Vec<Q35Step>,
                               pipes: &mut Vec<Pipe>,
                               m: u32,
                               kv_layer: u32,
                               w_q: &DenseW,
                               w_k: &DenseW,
                               w_v: &DenseW,
                               i_qk_norms: usize,
                               w_out: &DenseW,
                               frame_buf: usize|
         -> Result<()> {
            let (pq, puq, gxq, gyq) = w_q.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_q_full, dec_aux)?;
            let (pk, puk, gxk, gyk) = w_k.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_k_in, dec_aux)?;
            let (pv, puv, gxv, gyv) = w_v.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_v_in, dec_aux)?;
            steps.push(Q35Step(pq, puq, gxq, gyq, true));
            steps.push(Q35Step(pk, puk, gxk, gyk, false));
            steps.push(Q35Step(pv, puv, gxv, gyv, false));

            let p_prep = push_pipe(
                pipes,
                pipe_q4_qsa_kv(gpu, QSA_OP_PREP, m, kv_q8, &keep[i_q_full], &keep[i_k_in], &keep[i_v_in], &keep[i_qk_norms], &keep[i_q_buf], &keep[i_gate_buf], &keep[i_kv_cache], &keep[frame_buf])?,
            );
            let pc_prep = PcQ4Qsa {
                op: QSA_OP_PREP,
                layer: kv_layer,
                ctx,
                n_head: nh as u32,
                n_kv: nkv as u32,
                hd: hd as u32,
                n_rot: cfg.rope_dims,
                top_blk: 0x7FFF_FFFF,
                f0: eps,
                f1: cfg.rope_base,
            };
            steps.push(Q35Step(p_prep, bytemuck::bytes_of(&pc_prep).to_vec(), (nh + nkv) as u32, m, true));

            if hd == 256 && ((gpu.coopmat.supported && gpu.coopmat.f16_m == 8) || use_qsa_wave32(gpu)) {
                let p_sk0 = push_pipe(
                    pipes,
                    pipe_q4_qsa_dec_xmx(gpu, 0, kv_q8, &keep[i_q_buf], &keep[i_kv_cache], &keep[i_dummy], &keep[i_part_o], &keep[i_part_ml], &keep[frame_buf])?,
                );
                let p_sk1 = push_pipe(
                    pipes,
                    pipe_q4_qsa_dec_xmx(gpu, 1, kv_q8, &keep[i_gate_buf], &keep[i_part_o], &keep[i_part_ml], &keep[i_attn_q8], &keep[i_attn_sa], &keep[frame_buf])?,
                );
                let pc_xmx = PcQ4QsaDecXmx {
                    layer: kv_layer,
                    ctx,
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    top_blk: 0x7FFF_FFFF,
                    split_k,
                    scale: (hd as f32).sqrt().recip(),
                };
                steps.push(Q35Step(p_sk0, bytemuck::bytes_of(&pc_xmx).to_vec(), split_k, m * (nkv * q_blks) as u32, true));
                steps.push(Q35Step(p_sk1, bytemuck::bytes_of(&pc_xmx).to_vec(), nh as u32, m, true));
            } else {
                let p_fb = push_pipe(
                    pipes,
                    pipe_q4_qsa_kv(gpu, QSA_OP_ATTN_GATE_Q, m, kv_q8, &keep[i_q_buf], &keep[i_gate_buf], &keep[i_kv_cache], &keep[i_dummy], &keep[i_dummy], &keep[frame_buf], &keep[i_attn_q8], &keep[i_attn_sa])?,
                );
                let pc_fb = PcQ4Qsa {
                    op: QSA_OP_ATTN_GATE_Q,
                    layer: kv_layer,
                    ctx,
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    hd: hd as u32,
                    n_rot: cfg.rope_dims,
                    top_blk: 0x7FFF_FFFF,
                    f0: (hd as f32).sqrt().recip(),
                    f1: cfg.rope_base,
                };
                steps.push(Q35Step(p_fb, bytemuck::bytes_of(&pc_fb).to_vec(), nh as u32, m, true));
            }

            let (po, puo, gxo, gyo) = w_out.pipe_m(gpu, &keep, pipes, m, i_gate_buf, i_attn_q8, i_attn_sa, i_sub, dec_aux)?;
            steps.push(Q35Step(po, puo, gxo, gyo, true));
            Ok(())
        };

        // Helper: append LM head + argmax (uses bit-exact screened Q6KP when repacked, else GEMV + 2-stage argmax!)
        let append_lm_argmax = |steps: &mut Vec<Q35Step>, pipes: &mut Vec<Pipe>, m: u32, x_f32: usize, dst_argmax: usize| -> Result<()> {
            if let Some(lo2_u32) = q6kp_lo2_u32 {
                let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                let (c, p, q8, sa, xm, up, met, am) = (
                    &keep[w_lm_head.ci], &keep[w_lm_head.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                    &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[dst_argmax],
                );
                let pxm  = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, m, c, p, q8, sa, xm, up, met, am)?);
                let pscr = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_SCREEN, m, c, p, q8, sa, xm, up, met, am)?);
                let psed = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_SEED, m, c, p, q8, sa, xm, up, met, am)?);
                let pres = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_RESCORE, m, c, p, q8, sa, xm, up, met, am)?);
                let pfin = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_FINALIZE, m, c, p, q8, sa, xm, up, met, am)?);
                steps.push(Q35Step(pxm,  pcb.clone(), m,   1, true));
                steps.push(Q35Step(pscr, pcb.clone(), 128, 1, true));
                steps.push(Q35Step(psed, pcb.clone(), m,   1, true));
                steps.push(Q35Step(pres, pcb.clone(), 64,  m, true));
                steps.push(Q35Step(pfin, pcb,         m,   1, true));
            } else {
                let (plm, pulm, gxlm, gylm) = w_lm_head.pipe_m(gpu, &keep, pipes, m, x_f32, i_cur_q8, i_cur_sa, i_logits, dec_aux)?;
                steps.push(Q35Step(plm, pulm, gxlm, gylm, true));
                let d = &keep[i_dummy];
                let p_am1 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
                let p_am2 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[dst_argmax], d)?);
                steps.push(Q35Step(p_am1, ink_op_push(OP_SOFTCAP_ARGMAX, vocab as u32, 0, vocab as u32, 0, 0, 0.0, 0.0), 64, m, true));
                steps.push(Q35Step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, m, true));
            }
            Ok(())
        };

        // Helper: build full trunk decode schedule for batch `m`
        let build_trunk_steps = |pipes: &mut Vec<Pipe>, m: u32| -> Result<(Vec<Q35Step>, usize, Vec<Q35MoeSplit>)> {
            let mut steps: Vec<Q35Step> = Vec::with_capacity(n_layer * 18 + 8);
            let mut splits: Vec<Q35MoeSplit> = Vec::with_capacity(n_layer);
            let d = &keep[i_dummy];
            for (il, blk) in blocks.iter().enumerate() {
                let add_prev = il > 0 && !is_moe;
                let p_an = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, m, &keep[i_h], &keep[blk.i_attn_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
                let packed = use_qsa_wave32(gpu) && match &blk.mixer {
                    Q35MixerW::Attn { w_q, w_k, w_v, .. } => [w_q, w_k, w_v].iter().all(|w| w.packed_only(m)),
                    Q35MixerW::Gdn { w_qkv, w_gate, w_ba, .. } => [w_qkv, w_gate, w_ba].iter().all(|w| w.packed_only(m)),
                };
                steps.push(Q35Step(p_an, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, u32::from(add_prev), 0, packed as u32, 0, eps, 0.0), 1, m, il > 0));
                if m > 1 {
                    if let (Some((i_dtaps, _)), Some(tl)) = (i_dec_taps, df_tap_layers) {
                        if let Some(col) = tl.iter().position(|&l| l == il) {
                            let stride = (e * tl.len()) as u32;
                            let p_tp = push_pipe(
                                pipes,
                                pipe_q4_op(gpu, Q4_OP_PACK_TAP_F16, m, &keep[i_h], &keep[i_dtaps], d, d, d, d)?,
                            );
                            steps.push(Q35Step(
                                p_tp,
                                q4_op_push(Q4_OP_PACK_TAP_F16, e as u32, stride, (col * e) as u32, 0, 0, 0.0, 0.0),
                                (e as u32).div_ceil(512),
                                m,
                                !is_moe && il > 0,
                            ));
                        }
                    }
                }

                match &blk.mixer {
                    Q35MixerW::Gdn { gdn_idx, w_qkv, w_gate, w_ba, i_ssm_conv, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out } => {
                        let qkv_dst = if replay_ssm && m > 1 { i_qkv_layers[*gdn_idx as usize] } else { i_qkv };
                        let ba_dst = if replay_ssm && m > 1 { i_ba_layers[*gdn_idx as usize] } else { i_ba };
                        let (pqkv, puqkv, gxqkv, gyqkv) = w_qkv.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, qkv_dst, dec_aux)?;
                        let (pz, puz, gxz, gyz) = w_gate.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_z, dec_aux)?;
                        let (pba, puba, gxba, gyba) = w_ba.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, ba_dst, dec_aux)?;
                        steps.push(Q35Step(pqkv, puqkv, gxqkv, gyqkv, true));
                        steps.push(Q35Step(pz, puz, gxz, gyz, false));
                        steps.push(Q35Step(pba, puba, gxba, gyba, false));

                        let layer_conv_off = *gdn_idx * (conv_dim * 3) as u32;
                        let p_cs = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_CONV_SILU, m, &keep[qkv_dst], &keep[*i_ssm_conv], &keep[i_gdn_conv], &keep[i_qkv_silu], d, &keep[i_frame])?);
                        steps.push(Q35Step(p_cs, q4_op_push(Q4_OP_GDN_CONV_SILU, conv_dim as u32, layer_conv_off, conv_dim as u32, gdn_conv_elems as u32, 0, 0.0, 0.0), (conv_dim as u32).div_ceil(256), 1, true));

                        let p_qk = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, m, &keep[i_qkv_silu], &keep[ba_dst], &keep[*i_ssm_dt], &keep[*i_ssm_a], &keep[i_gb], d)?);
                        steps.push(Q35Step(p_qk, q4_op_push(Q4_OP_GDN_QK_NORM_GB, nk as u32, ds as u32, nv as u32, conv_dim as u32, 0, eps, 0.0), (2 * nk + 1) as u32, m, true));

                        let p_gdn = push_pipe(pipes, pipe_q4_gdn(gpu, m, &keep[i_qkv_silu], &keep[i_gb], &keep[i_gdn_state], &keep[i_gdn_out], &keep[i_frame])?);
                        let pc_gdn = PcQ4Gdn { block: *gdn_idx, n_v_heads: nv as u32, n_k_heads: nk as u32, s_v: ds as u32, conv_dim: conv_dim as u32, snap_stride: gdn_snap_stride };
                        steps.push(Q35Step(p_gdn, bytemuck::bytes_of(&pc_gdn).to_vec(), nv as u32, 4, true));

                        // Gated RMSNorm with silu(z) + f32 mirror into `i_gdn_out` (`a4 = 3`, `a2 = 0`, `a3 = val_dim`!)
                        let p_ng = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_GDN_NORM_GATE_Q, m, &keep[i_gdn_out], &keep[i_z], &keep[*i_ssm_norm], &keep[i_gdn_q8], &keep[i_gdn_sa], &keep[i_gdn_out])?);
                        steps.push(Q35Step(p_ng, q4_op_push(Q4_OP_GDN_NORM_GATE_Q, ds as u32, nv as u32, 0, val_dim as u32, 3, eps, 0.0), nv as u32, m, true));

                        let (po, puo, gxo, gyo) = w_out.pipe_m(gpu, &keep, pipes, m, i_gdn_out, i_gdn_q8, i_gdn_sa, i_sub, dec_aux)?;
                        steps.push(Q35Step(po, puo, gxo, gyo, true));
                    }
                    Q35MixerW::Attn { attn_idx, w_q, w_k, w_v, i_qk_norms, w_out } => {
                        append_attn_dec(&mut steps, pipes, m, *attn_idx, w_q, w_k, w_v, *i_qk_norms, w_out, i_frame)?;
                    }
                }

                // Fused mixer residual add + post-attention RMSNorm
                let p_pn = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, m, &keep[i_h], &keep[blk.i_post_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
                let packed = use_qsa_wave32(gpu) && matches!(&blk.ffn, Q35FfnW::Dense { w_gate, w_up, .. }
                    if w_gate.packed_only(m) && w_up.packed_only(m));
                steps.push(Q35Step(p_pn, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 1, 0, packed as u32, 0, eps, 0.0), 1, m, true));

                let la_r = if is_moe_streaming && m == 1 {
                    la_routers[il].as_ref().map(|(w, h)| (w, *h))
                } else {
                    None
                };
                if let Some(sp) = append_ffn_dec(&mut steps, pipes, m, Some(il), &blk.ffn, la_r, i_h)? {
                    splits.push(sp);
                }
            }

            // Final dense residual add + output_norm -> `i_h_norm` (f32, also feeds MTP!) + Q8 -> LM head + exact argmax
            let p_on = push_pipe(pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, m, &keep[i_h], &keep[i_output_norm], &keep[i_h_norm], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
            steps.push(Q35Step(p_on, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, u32::from(!is_moe), 0, 0, 0, eps, 0.0), 1, m, true));

            let trunk_len = steps.len();
            append_lm_argmax(&mut steps, pipes, m, i_h_norm, i_argmax)?;
            Ok((steps, trunk_len, splits))
        };

        let record_with_hidden = |steps: &[Q35Step], pipes: &[Pipe], row: Option<u64>| -> Result<RecordedCmd> {
            let mut items: Vec<Item> = steps
                .iter()
                .map(|Q35Step(pi, push, gx, gy, bar)| Item::Dispatch3(&pipes[*pi], push, *gx, *gy, 1, *bar))
                .collect();
            if let Some(row) = row {
                let bytes = (e * 4) as u64;
                items.push(Item::Copy(&keep[i_h_norm], row * bytes, &keep[i_mtp_h_in], 0, bytes));
            }
            gpu.record_items(&items)
        };
        let record = |steps: &[Q35Step], pipes: &[Pipe]| record_with_hidden(steps, pipes, None);
        let record_bridges = |steps: &[Q35Step], splits: &[Q35MoeSplit], pipes: &[Pipe]| -> Result<Vec<RecordedCmd>> {
            let mut cmds = Vec::with_capacity(splits.len() + 1);
            let mut prev = 0usize;
            for sp in splits {
                cmds.push(record(&steps[prev..sp.split_at], pipes)?);
                prev = sp.split_at;
            }
            cmds.push(record(&steps[prev..], pipes)?);
            Ok(cmds)
        };

        let mut stream_bridges: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_shexp_only: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_hit_shexp: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_miss_gate_up: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_miss_down_and_next: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_miss_and_next: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut insert_split_cmds = |m_key: usize,
                                     steps: &[Q35Step],
                                     splits: &[Q35MoeSplit],
                                     pipes: &[Pipe]|
         -> Result<()> {
            stream_bridges.insert(m_key, record_bridges(steps, splits, pipes)?);
            let mut sh_vec = Vec::with_capacity(splits.len());
            let mut hit_vec = Vec::with_capacity(splits.len());
            let mut gu_vec = Vec::with_capacity(splits.len());
            let mut dn_next_vec = Vec::with_capacity(splits.len());
            let mut miss_vec = Vec::with_capacity(splits.len());
            for (idx, sp) in splits.iter().enumerate() {
                let next_sp = splits.get(idx + 1).map_or(steps.len(), |n| n.split_at);
                sh_vec.push(record(&steps[sp.split_at..sp.routed_start], pipes)?);
                hit_vec.push(record(&steps[sp.split_at..sp.combine_start], pipes)?);
                gu_vec.push(record(&steps[sp.routed_start..sp.down_start], pipes)?);
                dn_next_vec.push(record(&steps[sp.down_start..next_sp], pipes)?);
                miss_vec.push(record(&steps[sp.routed_start..next_sp], pipes)?);
            }
            stream_shexp_only.insert(m_key, sh_vec);
            stream_hit_shexp.insert(m_key, hit_vec);
            stream_miss_gate_up.insert(m_key, gu_vec);
            stream_miss_down_and_next.insert(m_key, dn_next_vec);
            stream_miss_and_next.insert(m_key, miss_vec);
            Ok(())
        };

        let (mut steps_m1, trunk_len, splits_m1) = build_trunk_steps(&mut pipes, 1)?;
        if is_moe_streaming {
            insert_split_cmds(1, &steps_m1, &splits_m1, &pipes)?;
        }
        let cmd_m1 = if is_moe_streaming {
            record(&steps_m1[..1], &pipes)?
        } else {
            record(&steps_m1, &pipes)?
        };

        let cmd_m2 = if has_mtp || replay_ssm || n_conc_slots > 0 {
            let (steps_m2, _, splits_m2) = build_trunk_steps(&mut pipes, 2)?;
            if is_moe_streaming {
                insert_split_cmds(2, &steps_m2, &splits_m2, &pipes)?;
            }
            // Both acceptance paths consume row zero next (draft or KV catch-up).
            Some(record_with_hidden(&steps_m2, &pipes, if has_mtp { Some(0) } else { None })?)
        } else {
            None
        };
        let cmd_m4 = if (replay_ssm || n_conc_slots > 0) && m_cap >= 4 {
            let (steps_m4, _, splits_m4) = build_trunk_steps(&mut pipes, 4)?;
            if is_moe_streaming {
                insert_split_cmds(4, &steps_m4, &splits_m4, &pipes)?;
            }
            Some(record(&steps_m4, &pipes)?)
        } else {
            None
        };
        let cmd_m8 = if (replay_ssm || n_conc_slots > 0) && m_cap >= 8 {
            let (steps_m8, _, splits_m8) = build_trunk_steps(&mut pipes, 8)?;
            if is_moe_streaming {
                insert_split_cmds(8, &steps_m8, &splits_m8, &pipes)?;
            }
            Some(record(&steps_m8, &pipes)?)
        } else {
            None
        };
        let cmd_replay_ssm = if replay_ssm {
            let m_rep = m_cap as u32;
            let d = &keep[i_dummy];
            let mut rsteps: Vec<Q35Step> = Vec::with_capacity(n_gdn * 3);
            for blk in &blocks {
                if let Q35MixerW::Gdn { gdn_idx, i_ssm_conv, i_ssm_dt, i_ssm_a, .. } = &blk.mixer {
                    let gi = *gdn_idx as usize;
                    let layer_conv_off = *gdn_idx * (conv_dim * 3) as u32;
                    let p_cs = push_pipe(
                        &mut pipes,
                        pipe_q4_op(gpu, Q4_OP_GDN_CONV_SILU, m_rep, &keep[i_qkv_layers[gi]], &keep[*i_ssm_conv], &keep[i_gdn_conv], &keep[i_qkv_silu], d, &keep[i_frame])?,
                    );
                    rsteps.push(Q35Step(
                        p_cs,
                        q4_op_push(Q4_OP_GDN_CONV_SILU, conv_dim as u32, layer_conv_off, conv_dim as u32, gdn_conv_elems as u32, 0, 0.0, 0.0),
                        (conv_dim as u32).div_ceil(256),
                        1,
                        true,
                    ));
                    let p_qk = push_pipe(
                        &mut pipes,
                        pipe_q4_op(gpu, Q4_OP_GDN_QK_NORM_GB, m_rep, &keep[i_qkv_silu], &keep[i_ba_layers[gi]], &keep[*i_ssm_dt], &keep[*i_ssm_a], &keep[i_gb], d)?,
                    );
                    rsteps.push(Q35Step(
                        p_qk,
                        q4_op_push(Q4_OP_GDN_QK_NORM_GB, nk as u32, ds as u32, nv as u32, conv_dim as u32, 0, eps, 0.0),
                        (2 * nk + 1) as u32,
                        m_rep,
                        true,
                    ));
                    let p_gdn = push_pipe(
                        &mut pipes,
                        pipe_q4_gdn(gpu, m_rep, &keep[i_qkv_silu], &keep[i_gb], &keep[i_gdn_state], &keep[i_gdn_out], &keep[i_frame])?,
                    );
                    let pc_gdn = PcQ4Gdn {
                        block: *gdn_idx,
                        n_v_heads: nv as u32,
                        n_k_heads: nk as u32,
                        s_v: ds as u32,
                        conv_dim: conv_dim as u32,
                        snap_stride: gdn_snap_stride,
                    };
                    rsteps.push(Q35Step(p_gdn, bytemuck::bytes_of(&pc_gdn).to_vec(), nv as u32, 4, true));
                }
            }
            Some(record(&rsteps, &pipes)?)
        } else {
            None
        };

        // Both Xe XMX and Wave32 can skip the greedy head when sampling.
        let direct_sample = cfg!(target_os = "macos") || use_qsa_wave32(gpu);
        #[cfg(target_os = "linux")]
        let direct_sample = direct_sample || (gpu.props.vendor_id == 0x8086 && gpu.coopmat.f16_m == 8
            && gpu.coopmat.supported && gpu.required_subgroup_size == Some(32));

        // Standalone output head command buffer (runs after batched XMX prefill, which already wrote `i_h`!)
        let (cmd_out_head, cmd_out_logits_prep) = {
            let mut st = Vec::new();
            let d = &keep[i_dummy];
            let p_on = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_h], &keep[i_output_norm], &keep[i_h_norm], &keep[i_cur_q8], &keep[i_cur_sa], d)?);
            st.push(Q35Step(p_on, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 1, false));
            append_lm_argmax(&mut st, &mut pipes, 1, i_h_norm, i_argmax)?;
            // Q6KP needs just the norm before read_full_logits; other heads
            // need norm + GEMV but neither argmax reduction.
            let prep = if direct_sample {
                Some(record(&st[..if q6kp_lo2_u32.is_some() { 1 } else { 2 }], &pipes)?)
            } else { None };
            (record(&st, &pipes)?, prep)
        };

        // Standalone M=1 full-logits output head (no wasted argmax)
        let cmd_out_logits_m1 = {
            let mut st = Vec::new();
            let d = &keep[i_dummy];
            let p_on = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_h], &keep[i_output_norm], &keep[i_h_norm], &keep[i_cur_q8], &keep[i_cur_sa], d)?);
            st.push(Q35Step(p_on, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 1, false));
            if let Some(lo2_u32) = q6kp_lo2_u32 {
                let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                let (c, p, q8, sa, xm, up, met, lg) = (
                    &keep[w_lm_head.ci], &keep[w_lm_head.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                    &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[i_logits],
                );
                let pxm = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, 1, c, p, q8, sa, xm, up, met, lg)?);
                let pfl = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_FULL_LOGITS, 1, c, p, q8, sa, xm, up, met, lg)?);
                st.push(Q35Step(pxm, pcb.clone(), 1, 1, true));
                st.push(Q35Step(pfl, pcb, (vocab as u32).div_ceil(4), 1, true));
            } else {
                let (plm, pulm, gxlm, gylm) = w_lm_head.pipe_m(gpu, &keep, &mut pipes, 1, i_h_norm, i_cur_q8, i_cur_sa, i_logits, dec_aux)?;
                st.push(Q35Step(plm, pulm, gxlm, gylm, true));
            }
            record(&st, &pipes)?
        };

        // Full-logits Q6KP command buffer (only submitted by step_logits / eval_logits / temp > 0!)
        let mut cmd_sample = None;
        let cmd_lm_full_m1 = if let Some(lo2_u32) = q6kp_lo2_u32 {
            let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
            let pcb = bytemuck::bytes_of(&pc).to_vec();
            let (c, p, q8, sa, xm, up, met, lg) = (
                &keep[w_lm_head.ci], &keep[w_lm_head.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[i_logits],
            );
            let pxm = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, 1, c, p, q8, sa, xm, up, met, lg)?);
            let pfl = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_FULL_LOGITS, 1, c, p, q8, sa, xm, up, met, lg)?);
            let st = [
                // Also recorded immediately after RMSNorm in cmd_sample.
                Q35Step(pxm, pcb.clone(), 1, 1, true),
                Q35Step(pfl, pcb, (vocab as u32).div_ceil(4), 1, true),
            ];
            let head = record(&st, &pipes)?;
            if direct_sample && !is_moe_streaming {
                // Sampling needs all logits. Avoid reading the high planes of
                // the vocabulary twice (screened argmax followed by FULL).
                steps_m1.truncate(trunk_len);
                steps_m1.extend(st);
                cmd_sample = Some(record(&steps_m1, &pipes)?);
            }
            Some(head)
        } else {
            if direct_sample && !is_moe_streaming {
                // Ordinary heads write logits in the first GEMV after norm.
                cmd_sample = Some(record(&steps_m1[..=trunk_len], &pipes)?);
            }
            None
        };

        // Optional Q6KP M=4 burst-verification command buffer (for lossless SuffixDrafter wide verify W<=16!)
        let mut cmd_ver_logits = None;
        let cmd_ver_m4 = if let (true, Some(lo2_u32)) = (can_burst_ver, q6kp_lo2_u32) {
            let d = &keep[i_dummy];
            let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
            let pcb = bytemuck::bytes_of(&pc).to_vec();
            let norm_out = &keep[i_ver_hn4];
            check_burst_norm_output(norm_out.size, pc.k)?;
            let p_on4 = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 4, &keep[i_ver_h4], &keep[i_output_norm], norm_out, &keep[i_ver_q8_4], &keep[i_ver_sa_4], d)?);
            let (c, p, q8, sa, xm, up, met, am) = (
                &keep[w_lm_head.ci], &keep[w_lm_head.pi], &keep[i_ver_q8_4], &keep[i_ver_sa_4],
                &keep[i_ver_xm4], &keep[i_ver_up4], &keep[i_ver_met4], &keep[i_ver_am4],
            );
            let pxm  = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, 4, c, p, q8, sa, xm, up, met, am)?);
            if cfg!(target_os = "macos") || use_qsa_wave32(gpu) {
                // FULL_LOGITS does not consume the screening upper bounds.
                // Reuse their [4,vocab] allocation for sampled verification.
                let full = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_FULL_LOGITS, 4, c, p, q8, sa, xm, d, met, up)?);
                cmd_ver_logits = Some(record(&[
                    Q35Step(p_on4, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 4, false),
                    Q35Step(pxm, pcb.clone(), 4, 1, true),
                    Q35Step(full, pcb.clone(), (vocab as u32).div_ceil(4), 1, true),
                ], &pipes)?);
            }
            let pscr = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_SCREEN, 4, c, p, q8, sa, xm, up, met, am)?);
            let psed = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_SEED, 4, c, p, q8, sa, xm, up, met, am)?);
            let pres = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_RESCORE, 4, c, p, q8, sa, xm, up, met, am)?);
            let pfin = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_FINALIZE, 4, c, p, q8, sa, xm, up, met, am)?);
            let st = [
                Q35Step(p_on4, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 4, false),
                Q35Step(pxm,  pcb.clone(), 4,   1, true),
                Q35Step(pscr, pcb.clone(), 128, 1, true),
                Q35Step(psed, pcb.clone(), 4,   1, true),
                Q35Step(pres, pcb.clone(), 64,  4, true),
                Q35Step(pfin, pcb,         4,   1, true),
            ];
            Some(record(&st, &pipes)?)
        } else if can_burst_ver {
            // Q5_K heads (e.g. 27B) have no planar Q6KP representation. Score all
            // four rows with the same quantized GEMV and argmax as plain decode.
            let d = &keep[i_dummy];
            let norm = &keep[i_ver_hn4];
            check_burst_norm_output(norm.size, e as u32)?;
            let on = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 4, &keep[i_ver_h4], &keep[i_output_norm], norm, &keep[i_ver_q8_4], &keep[i_ver_sa_4], d)?);
            let (lm, push, gx, gy) = w_lm_head.pipe_m(gpu, &keep, &mut pipes, 4, i_ver_hn4, i_ver_q8_4, i_ver_sa_4, i_ver_up4, dec_aux)?;
            let am1 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_ver_up4], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
            let am2 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[i_ver_am4], d)?);
            Some(record(&[
                Q35Step(on, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 4, false),
                Q35Step(lm, push, gx, gy, true),
                Q35Step(am1, ink_op_push(OP_SOFTCAP_ARGMAX, vocab as u32, 0, vocab as u32, 0, 0, 0.0, 0.0), 64, 4, true),
                Q35Step(am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, 4, true),
            ], &pipes)?)
        } else {
            None
        };

        // Optional MTP 1-token draft AND ultra-fast KV-only catch-up command buffers!
        let (cmd_mtp_draft, cmd_mtp_kv_only) = if let Some(ref m) = mtp_w {
            let mut st = Vec::new();
            let d = &keep[i_dummy];
            let p_prep = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_MTP_PREP_Q, 1, &keep[i_mtp_tok_emb], &keep[i_mtp_h_in], &keep[m.i_enorm_hnorm], &keep[i_mtp_eh_q8], &keep[i_mtp_eh_sa], &keep[i_mtp_eh_f32])?);
            st.push(Q35Step(p_prep, q4_op_push(Q4_OP_MTP_PREP_Q, e as u32, 1, 1, 0, 0, eps, 0.0), 1, 1, false));
            let (peh, pueh, gxeh, gyeh) = m.w_eh_proj.pipe_m(gpu, &keep, &mut pipes, 1, i_mtp_eh_f32, i_mtp_eh_q8, i_mtp_eh_sa, i_mtp_h, dec_aux)?;
            st.push(Q35Step(peh, pueh, gxeh, gyeh, true));

            let p_an = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_mtp_h], &keep[m.i_attn_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], d)?);
            st.push(Q35Step(p_an, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 0, 0, 0, 0, eps, 0.0), 1, 1, true));

            // Record KV-only catch-up prefix (eh_proj + attn_norm + K/V + QSA_OP_PREP -> skips attention, FFN & LM head!)
            let kv_only_cmd = {
                let mut kst = Vec::with_capacity(st.len() + 4);
                for Q35Step(pi, push, gx, gy, bar) in &st {
                    kst.push(Q35Step(*pi, push.clone(), *gx, *gy, *bar));
                }
                // QSA_PREP with zero query heads normalizes and appends K/V only.
                let (pk, puk, gxk, gyk) = m.w_k.pipe_m(gpu, &keep, &mut pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_k_in, dec_aux)?;
                let (pv, puv, gxv, gyv) = m.w_v.pipe_m(gpu, &keep, &mut pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_v_in, dec_aux)?;
                kst.push(Q35Step(pk, puk, gxk, gyk, true));
                kst.push(Q35Step(pv, puv, gxv, gyv, false));
                let p_qprep = push_pipe(
                    &mut pipes,
                    pipe_q4_qsa_kv(gpu, QSA_OP_PREP, 1, kv_q8, &keep[i_q_full], &keep[i_k_in], &keep[i_v_in], &keep[m.i_qk_norms], &keep[i_q_buf], &keep[i_gate_buf], &keep[i_kv_cache], &keep[i_mtp_frame])?,
                );
                let pc_qprep = PcQ4Qsa { op: QSA_OP_PREP, layer: m.kv_layer, ctx, n_head: 0, n_kv: nkv as u32, hd: hd as u32, n_rot: cfg.rope_dims, top_blk: 0x7FFF_FFFF, f0: eps, f1: cfg.rope_base };
                kst.push(Q35Step(p_qprep, bytemuck::bytes_of(&pc_qprep).to_vec(), nkv as u32, 1, true));
                // Accepted pair: stage the second hidden row for the next draft.
                // Serial warm-up replaces this with the M=1 result before reuse.
                record_with_hidden(&kst, &pipes, Some(1))?
            };

            append_attn_dec(&mut st, &mut pipes, 1, m.kv_layer, &m.w_q, &m.w_k, &m.w_v, m.i_qk_norms, &m.w_out, i_mtp_frame)?;

            let p_pn = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_mtp_h], &keep[m.i_post_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
            st.push(Q35Step(p_pn, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, 1, 0, 0, 0, eps, 0.0), 1, 1, true));
            append_ffn_dec(&mut st, &mut pipes, 1, None, &m.ffn, None, i_mtp_h)?;

            let p_sn = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_RMS_NORM_Q, 1, &keep[i_mtp_h], &keep[m.i_shared_head_norm], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_sub])?);
            st.push(Q35Step(p_sn, q4_op_push(Q4_OP_RMS_NORM_Q, e as u32, u32::from(!is_moe), 0, 0, 0, eps, 0.0), 1, 1, true));

            if let Some(ref mh) = w_mtp_output {
                let d_vocab = mh.rows;
                let (plm, pulm, gxlm, gylm) = mh.pipe_m(gpu, &keep, &mut pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_logits, dec_aux)?;
                st.push(Q35Step(plm, pulm, gxlm, gylm, true));
                let p_am1 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
                let p_am2 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[i_mtp_argmax], d)?);
                st.push(Q35Step(p_am1, ink_op_push(OP_SOFTCAP_ARGMAX, d_vocab, 0, d_vocab, 0, 0, 0.0, 0.0), 64, 1, true));
                st.push(Q35Step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, 1, true));
            } else {
                append_lm_argmax(&mut st, &mut pipes, 1, i_cur, i_mtp_argmax)?;
            }
            (Some(record(&st, &pipes)?), Some(kv_only_cmd))
        } else {
            (None, None)
        };

        // Bound submission time on large dense models, and keep prefill scratch compact on tight-UMA Macs.
        let pf_cap = if !is_moe && e >= 4096 {
            if gpu.coopmat.f16_m == 8 { 128 } else { 256 }
        } else if cfg!(target_os = "macos") && gpu.device_local_heap_bytes() < (24u64 << 30) {
            512
        } else {
            1024
        };
        let prefill = if Self::supports_prefill(gpu) && hd == 256 && ds == 128 {
            let mut pf = Qwen35Prefill::new(
                cfg,
                gpu,
                &keep,
                &blocks,
                mtp_w.as_ref(),
                i_output_norm,
                i_dummy,
                i_tab,
                i_gdn_state,
                i_gdn_conv,
                i_kv_cache,
                i_h,
                i_h_norm,
                i_mtp_h_in,
                gdn_snap_stride,
                gdn_conv_elems,
                ctx,
                kv_q8,
                pf_cap,
            )?;
            if is_moe_streaming {
                // Zero-MoE-read `0.3 ms` GDN recurrence replay on partial `w <= 16` burst acceptance!
                pf.enable_fast_replay(gpu)?;
            }
            Some(pf)
        } else {
            None
        };

        g.advise_dontneed();

        let think_tok_id = g
            .vocab
            .tokens
            .iter()
            .position(|t| t == "<think>")
            .map(|i| i as u32);

        let mut this = Self {
            cfg: cfg.clone(),
            ctx,
            batch_m: m_cap,
            has_mtp,
            kv_q8,
            last_prefix_hit: 0,
            costs: Default::default(),
            prompt_hints: prefix_cache::PromptHints::default(),
            last_prefix_report: prefix_cache::PrefixReport::default(),
            governor: SpecGovernor::new(),
            think_tok_id,
            keep,
            pipes,
            replay_ssm,
            q6kp_active: q6kp_lo2_u32.is_some(),
            i_dec_taps,
            cmd_m1,
            cmd_m2,
            cmd_m4,
            cmd_m8,
            cmd_replay_ssm,
            cmd_out_head,
            cmd_out_logits_m1,
            cmd_out_logits_prep,
            cmd_lm_full_m1,
            cmd_sample,
            cmd_ver_m4,
            cmd_ver_logits,
            i_ver_logits: i_ver_up4,
            i_ver_h4,
            i_ver_am4,
            i_ver_gdn_state,
            i_ver_gdn_conv,
            i_ver_mtp_h,
            cmd_mtp_draft,
            cmd_mtp_kv_only,
            mtp_id_map,
            prediction_tokens: None,
            shadow_views: Vec::new(),
            dflash: None,
            prefill,
            i_frame,
            i_h,
            i_h_norm,
            i_gdn_state,
            gdn_state_bytes,
            i_gdn_conv,
            gdn_conv_bytes,
            i_kv_cache,
            total_kv_layers,
            kv_row_bytes,
            live_slot: 0,
            n_state_slots,
            n_conc_slots,
            ms_kv_stride: if n_conc_slots > 0 { (total_kv_layers * ctx as usize) as u32 } else { 0 },
            slot_hist: vec![Vec::new(); n_conc_slots],
            slot_prefix_snaps,
            last_batch_prefix_hits: Vec::new(),
            i_logits,
            i_argmax,
            i_mtp_tok_emb,
            i_mtp_h_in,
            i_mtp_frame,
            i_mtp_argmax,
            history_cache,
            active_bank: None,
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), q35_kv_snapshot_ident(&g.path))),
            gpu_kv_tokens: Vec::new(),
            gpu_mtp_kv_tokens: Vec::new(),
            emb_bytes,
            emb_canon,
            emb_row_bytes,
            emb_scale,
            tok_hist: Vec::new(),
            mrope_delta: Cell::new(0),
            moe_streamer,
            stream_bridges,
            stream_shexp_only,
            stream_hit_shexp,
            stream_miss_gate_up,
            stream_miss_down_and_next,
            stream_miss_and_next,
            la_horizons,
            i_exp_ids,
            i_exp_rw,
            i_exp_dedup,
            i_la_ids,
            i_la_rw,
        };
        this.reset_state(gpu)?;
        if !dflash {
            gpu.ensure_imports_resident("Qwen35Gpu")?;
        }
        if cfg!(target_os = "macos")
            && !dflash
            && this.moe_streamer.is_none()
            && !matches!(
                std::env::var("LUNATIC_NO_WARMUP").ok().as_deref(),
                Some("1" | "true")
            )
        {
            this.warmup_metal(gpu, None)?;
        }
        Ok(this)
    }

    fn warmup_metal(&mut self, gpu: &Gpu, g_opt: Option<&Gguf>) -> Result<()> {
        let warm_toks = [1u32; 8];
        if self.prefill.is_some() {
            let _ = self.prefill_fast_ex(gpu, &warm_toks, self.has_mtp && self.dflash.is_none(), true, false);
        }
        if let (Some(df), Some(g)) = (&self.dflash, g_opt) {
            let _ = df.runner.inject(gpu, 0, warm_toks.len());
            let _ = df.runner.propose(gpu, g, 1, warm_toks.len() as u32, 8, 0);
        }
        let _ = self.step(gpu, 1, 0);
        self.reset_state(gpu)?;
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn moe_stream_stats(&self) -> Option<crate::moe_stream::MoeStreamStats> {
        self.moe_streamer.as_ref().map(|s| s.stats())
    }

    pub fn flush_moe_profile(&mut self) -> Result<bool> {
        match self.moe_streamer.as_mut() {
            Some(s) => s.flush_profile(),
            None => Ok(false),
        }
    }

    fn submit_streamed_trunk(&mut self, gpu: &Gpu, m: usize) -> Result<f64> {
        let streamer = self.moe_streamer.as_mut().context("not in MoE streaming mode")?;
        let bridges = self
            .stream_bridges
            .get(&m)
            .with_context(|| format!("missing Qwen35 MoE streaming bridge graph for m={m}"))?;
        let n_layer = self.cfg.n_layer() as usize;
        let k_exp = match self.cfg.ffn {
            Qwen35Ffn::Moe { n_expert_used, .. } => n_expert_used as usize,
            _ => 1,
        };
        let sh_only_m = self.stream_shexp_only.get(&m).context("missing stream_shexp_only")?;
        let hit_sh_m = self.stream_hit_shexp.get(&m).context("missing stream_hit_shexp")?;
        let miss_gu_m = self.stream_miss_gate_up.get(&m).context("missing stream_miss_gate_up")?;
        let miss_dn_next_m = self
            .stream_miss_down_and_next
            .get(&m)
            .context("missing stream_miss_down_and_next")?;
        let miss_next_m = self.stream_miss_and_next.get(&m).context("missing stream_miss_and_next")?;
        // SAFETY: every command uses this graph's storage, which outlives the scoped guard.
        let submit = |cmd: &RecordedCmd| unsafe { gpu.submit_recorded_async(cmd) }
            .map(|tk| crate::moe_stream::StreamWork::new(gpu, tk));
        let mut secs = submit(&bridges[0])?.wait()?;
        for il in 0..n_layer {
            let plan = if m == 1 {
                streamer.prepare_decode_m1_pipelined(
                    gpu,
                    &self.keep,
                    il,
                    self.i_exp_ids,
                    self.i_exp_rw,
                    k_exp,
                )?
            } else {
                streamer.prepare_verify_dedup_pipelined(
                    gpu,
                    &self.keep,
                    il,
                    self.i_exp_dedup,
                    self.i_exp_ids,
                    self.i_exp_rw,
                    m,
                    k_exp,
                )?
            };
            let dst_ids_buf = if m == 1 { self.i_exp_ids } else { self.i_exp_dedup };
            match plan {
                crate::moe_stream::DecodeM1Plan::AllHit { pin_gen: _ } => {
                    let la_snap = if m == 1 {
                        streamer.snapshot_lookahead(
                            gpu,
                            &self.keep,
                            il,
                            self.la_horizons[il],
                            self.i_la_ids,
                            self.i_la_rw,
                            k_exp,
                        )?
                    } else {
                        None
                    };
                    let next_gpu = submit(&bridges[il + 1])?;
                    if let Some(ref snap) = la_snap {
                        streamer.enqueue_lookahead_snapshot(&self.keep, snap)?;
                    }
                    secs += next_gpu.wait()?;
                }
                crate::moe_stream::DecodeM1Plan::SplitHitMiss {
                    class_idx,
                    has_any_hit,
                    miss_ids,
                    pending_slots,
                    pin_gen,
                } => {
                    // Stage A: GPU computes Shared Expert + all `SLOT_ALL_READY` Hit Experts
                    // while SSD streams `pending_slots` (`w13 + up` prioritized ahead of `down`)!
                    let hit_cmd = if has_any_hit { &hit_sh_m[il] } else { &sh_only_m[il] };
                    let hits = submit(hit_cmd)?;
                    if m == 1 {
                        streamer.enqueue_deep_lookahead(
                            gpu,
                            &self.keep,
                            il,
                            self.la_horizons[il],
                            self.i_la_ids,
                            self.i_la_rw,
                            k_exp,
                            pin_gen,
                        )?;
                    }
                    secs += hits.wait()?;
                    let all_ready = streamer.wait_slots_gate_up_ready(class_idx, &pending_slots)?;
                    gpu.write_buf_at(&self.keep[dst_ids_buf], 0, bytemuck::cast_slice(&miss_ids))?;

                    if all_ready {
                        secs += submit(&miss_next_m[il])?.wait()?;
                    } else {
                        // Stage B1: `gate + up` are in memory while `down` is STILL streaming from SSD!
                        // Launch `w_gate_exps + w_up_exps + SwiGLU` on GPU in parallel with `down` SSD I/O!
                        secs += submit(&miss_gu_m[il])?.wait()?;
                        streamer.wait_slots_all_ready(class_idx, &pending_slots)?;
                        secs += submit(&miss_dn_next_m[il])?.wait()?;
                    }
                }
            }
        }
        Ok(secs)
    }

    pub fn load_dflash(&mut self, gpu: &Gpu, g: &Gguf, sc: &Sidecar, path: &std::path::Path) -> Result<()> {
        anyhow::ensure!(
            (cfg!(target_os = "macos") || (use_qsa_wave32(gpu) && !self.cfg.is_moe()))
                && self.cmd_ver_m4.is_some()
                && self.dflash.is_none(),
            "DFlash requires Metal 4 or dense Wave32 burst verification"
        );
        let draft = Gguf::open(path)?;
        let cfg = crate::dflash_gpu::DFlashConfig::from_gguf(&draft)?;
        let req_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
        let dsc = crate::weight_image::open(&draft, gpu, req_align, sc.working_set())?;
        let pf = self.prefill.as_mut().context("DFlash requires batched prefill")?;
        let cap = pf.chunk_cap();
        let taps = pf.init_taps(gpu, &cfg.target_layers)?;
        let runner = crate::dflash_gpu::DFlashGpu::build(None, self.ctx as usize, self.cfg.n_embd as usize,
            self.cfg.vocab_size as usize, taps, g, sc, &draft, &dsc, gpu, cap)?;
        self.dflash = Some(WaveDraft { runner, plain_us: 0.0, injected: Vec::new(), _sc: dsc });
        gpu.ensure_imports_resident("Qwen35Gpu + DFlash")?;
        if cfg!(target_os = "macos")
            && self.moe_streamer.is_none()
            && !matches!(
                std::env::var("LUNATIC_NO_WARMUP").ok().as_deref(),
                Some("1" | "true")
            )
        {
            self.warmup_metal(gpu, Some(g))?;
        }
        Ok(())
    }

    /// Switch strategies only at request boundaries, where each engine can
    /// validate its own recurrent checkpoint and KV coverage. No migration of
    /// speculative state between verification algorithms.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_adaptive(&mut self, gpu: &Gpu, g: &Gguf, ids: &[u32], max_new: usize,
        n_draft: usize, sample: Option<(&SampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        use std::time::{Duration, Instant};
        let sampled = sample.is_some_and(|(cfg, _)| cfg.temp > 0.0);
        let bucket = usize::from(sampled);
        let mode = if max_new <= 8 { WaveMode::Plain } else {
            self.costs[bucket].select(self.has_mtp && !sampled, self.has_dflash())
        };
        let mut last = None;
        let mut elapsed = Duration::ZERO;
        let mut emitted = 0usize;
        let mut timed = |id| {
            if let Some(start) = last { elapsed += Instant::now().duration_since(start); }
            emitted += 1;
            let more = sink(id);
            last = Some(Instant::now());
            more
        };
        if mode == WaveMode::Dflash {
            self.generate_dflash(gpu, g, ids, max_new, n_draft, sample, &mut timed)?;
        } else {
            let hit = self.restore_prefix_for_chat(gpu, ids, mode == WaveMode::Mtp)?;
            if mode == WaveMode::Mtp {
                self.generate_stream_mtp(gpu, &ids[hit..], max_new, 1, &mut timed)?;
            } else {
                self.generate_stream(gpu, &ids[hit..], max_new, sample, &mut timed)?;
            }
        }
        let tokens = emitted.saturating_sub(1);
        let us = elapsed.as_secs_f64() * 1e6;
        self.costs[bucket].observe(mode, us, tokens);
        if std::env::var_os("LUNATIC_SPEC_PROFILE").is_some() {
            eprintln!("spec auto mode={mode:?} tokens={tokens} decode_us={us:.0}");
        }
        Ok(())
    }

    /// Greedy linear verification. Only reuse checkpoints covered by both the
    /// target KV and the injected draft KV, never rejected proposal rows.
    pub fn generate_stream_dflash(&mut self, gpu: &Gpu, g: &Gguf, ids: &[u32], max_new: usize,
        n_draft: usize, sink: &mut dyn FnMut(u32) -> bool) -> Result<usize> {
        self.generate_dflash(gpu, g, ids, max_new, n_draft, None, sink)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_dflash(&mut self, gpu: &Gpu, g: &Gguf, ids: &[u32], max_new: usize,
        n_draft: usize, sample: Option<(&SampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<usize> {
        if ids.is_empty() || max_new == 0 { return Ok(0); }
        let mut sampler = sample.filter(|(cfg, _)| cfg.temp > 0.0).map(|(cfg, seed)| WaveSampler {
            cfg, rng: Rng::new(seed), logits: vec![0.0; self.cfg.vocab_size as usize],
        });
        anyhow::ensure!(ids.len() <= self.ctx as usize, "prompt exceeds DFlash context");
        let max_new = max_new.min(self.ctx as usize - ids.len());
        if max_new == 0 { return Ok(0); }
        let (width, cap) = {
            let df = self.dflash.as_ref().context("missing DFlash runner")?;
            (df.runner.cfg.block_size.min(n_draft.saturating_add(1)), df.runner.max_inject)
        };
        let hit = self.restore_prefix_or_reset_inner(gpu, ids, false, ids.len(), true, false, true)?;
        let mut pos = hit as u32;
        if hit < ids.len() {
            let think_split = self.think_tok_id.and_then(|tid| {
                let tail_lo = ids.len().saturating_sub(8);
                ids[tail_lo..]
                    .iter()
                    .position(|&t| t == tid)
                    .map(|rel| tail_lo + rel)
                    .filter(|&sp| sp > hit && sp < ids.len())
            });
            let mut targets = self
                .prompt_hints
                .plan_prefill_anchors(ids.len(), hit, 1, Q35_BANK_GROW_STRIDE, 0);
            if let Some(sp) = self.prompt_hints.pre_gen_end.or(think_split) {
                if sp > hit && sp < ids.len() && !targets.iter().any(|&(p, _)| p == sp) {
                    targets.push((sp, prefix_cache::AnchorKind::PromptEnd));
                    targets.sort_unstable_by_key(|&(p, _)| p);
                }
            }
            let mut next_target_idx = 0usize;
            let mut cur = hit;
            while cur < ids.len() {
                cancel::check()?;
                let mut chunk_end = (cur + cap).min(ids.len());
                if let Some(&(tp, _)) = targets.get(next_target_idx) {
                    if cur < tp && chunk_end > tp {
                        chunk_end = tp;
                    }
                }
                let chunk = &ids[cur..chunk_end];
                self.run_pf_slice(gpu, chunk, pos, false)?;
                {
                    let df = self.dflash.as_mut().unwrap();
                    let _ = df.runner.stage_shortlist_tokens(chunk);
                    df.runner.inject(gpu, pos, chunk.len())?;
                    df.injected.extend_from_slice(chunk);
                }
                self.tok_hist.extend_from_slice(chunk);
                self.record_kv_written(pos as usize, chunk, false);
                pos += chunk.len() as u32;
                cur = chunk_end;
                let mut hit_target = false;
                while let Some(&(tp, _)) = targets.get(next_target_idx) {
                    if cur >= tp {
                        if cur < ids.len() && cur == tp {
                            hit_target = true;
                        }
                        next_target_idx += 1;
                    } else {
                        break;
                    }
                }
                let remaining = ids.len() - cur;
                if remaining == 0 {
                    self.save_prefix_ckpt_ex(gpu, false, true)?;
                } else if hit_target || Some(cur) == think_split || cur % Q35_BANK_GROW_STRIDE == 0 || (use_qsa_wave32(gpu) && (64..64 + cap).contains(&remaining)) {
                    self.save_prefix_ckpt_ex(gpu, false, false)?;
                }
            }
        }
        let (first, _) = self.prefill_head(gpu, sampler.is_some())?;
        let mut pending = if let Some(s) = &mut sampler {
            self.read_full_logits(gpu, &mut s.logits)?;
            s.draw()
        } else { first };

        let pred_tokens = self.prediction_tokens.take();
        let shadow_views = std::mem::take(&mut self.shadow_views);
        let mut burst_drafter = ShadowBurstDrafter::new(&self.tok_hist, pred_tokens.as_deref(), &shadow_views);
        let pf_chunk_cap = self.prefill.as_ref().map_or(16, |p| p.chunk_cap());
        let mut burst_full_streak = 0usize;
        let mut wide_strikes = 0usize;
        let is_moe = self.cfg.is_moe();

        let mut inject = 0usize;
        let parallel = !cfg!(target_os = "macos")
            && sampler.is_none()
            && std::env::var("LUNATIC_WEAVER").as_deref() == Ok("parallel");
        let mut budget = WaveBudget::default();
        let mut active = width;
        let mut side: Option<Vec<u32>> = None;
        let mut emitted = 1usize;
        if !sink(pending) || emitted >= max_new {
            return Ok(emitted);
        }
        let mut rounds = 0usize;
        let mut committed = 0usize;
        let mut prev_acc = width;
        let mut drafting = true;
        let profile = std::env::var_os("LUNATIC_SPEC_PROFILE").is_some();

        while emitted < max_new && pos + 1 < self.ctx {
            let rem_new = max_new - emitted;
            let rem_ctx = (self.ctx - pos) as usize;
            let max_d_cap = rem_new.saturating_sub(1).min(rem_ctx.saturating_sub(1));

            // 0. Check high-confidence `ShadowBurstDrafter` BEFORE running `DFlash` (`0.00 ms` draft cost, escalates to `W = 64`!)
            let can_wide = cfg!(target_os = "macos")
                && self.moe_streamer.is_none()
                && wide_strikes < 3
                && burst_full_streak >= 2
                && max_d_cap >= 63
                && pf_chunk_cap >= 64;
            let burst_lim = if can_wide { 63 } else { max_d_cap.min(15) };
            let burst_prop = if burst_lim >= 2 {
                burst_drafter.propose(pending, burst_lim)
            } else {
                None
            };
            let strong_burst = burst_prop.as_ref().is_some_and(|bp| {
                bp.locked_cursor
                    || (bp.from_prediction && bp.match_len >= 5)
                    || (bp.from_prompt && bp.match_len >= 6 && bp.tokens.len() >= 4)
                    || (bp.match_len >= 8 && bp.consistency >= 0.75)
            });

            if strong_burst {
                let d = {
                    let bp = burst_prop.as_ref().unwrap();
                    if can_wide && (bp.locked_cursor || bp.from_prediction) && bp.tokens.len() >= 63 {
                        63
                    } else {
                        bp.tokens.len().min(max_d_cap.min(15))
                    }
                };
                if d >= 2 {
                    let bp = burst_prop.unwrap();
                    side = None;
                    if inject > 0 {
                        self.dflash.as_ref().unwrap().runner.inject(gpu, pos - inject as u32, inject)?;
                        inject = 0;
                    }
                    let mut ver_burst = Vec::with_capacity(1 + d);
                    ver_burst.push(pending);
                    ver_burst.extend_from_slice(&bp.tokens[..d]);
                    let (accepted, bonus) = self.verify_and_commit_burst(gpu, &mut ver_burst, pos, false, sampler.as_mut(), None)?;
                    let commit_n = accepted + 1;
                    {
                        let df = self.dflash.as_mut().unwrap();
                        df.runner.inject(gpu, pos, commit_n)?;
                        df.injected.truncate(pos as usize);
                        df.injected.extend_from_slice(&ver_burst[..commit_n]);
                    }
                    if accepted == d && d >= 6 {
                        burst_full_streak = burst_full_streak.saturating_add(1);
                    } else {
                        if d > 15 && accepted < d {
                            wide_strikes += 1;
                        }
                        burst_full_streak = 0;
                    }
                    burst_drafter.record_outcome(&bp, accepted, bonus);
                    burst_drafter.push_committed(&ver_burst[..commit_n]);
                    let mut stopped = false;
                    for &token in &ver_burst[1..commit_n] {
                        emitted += 1;
                        if !sink(token) || emitted >= max_new {
                            stopped = true;
                            break;
                        }
                    }
                    pos += commit_n as u32;
                    prev_acc = accepted.max(4);
                    if stopped {
                        break;
                    }
                    emitted += 1;
                    pending = bonus;
                    if !sink(pending) || emitted >= max_new {
                        break;
                    }
                    continue;
                }
            } else {
                burst_full_streak = 0;
            }

            let eff_active = if cfg!(target_os = "macos") && is_moe {
                if prev_acc >= 4 {
                    width
                } else {
                    8.min(width)
                }
            } else {
                active
            };
            let n = eff_active.min(1 + max_d_cap);
            if !drafting || n < 2 || (parallel && n <= 4) {
                if inject > 0 && cfg!(target_os = "macos") {
                    self.dflash.as_ref().unwrap().runner.inject(gpu, pos - inject as u32, inject)?;
                    inject = 0;
                }
                let start = parallel.then(std::time::Instant::now);
                let cur_tok = pending;
                if cfg!(target_os = "macos") && n < 2 {
                    // Single remaining token: commit via 1-row prefill + tap inject so DFlash KV stays 100% synced!
                    self.run_pf_slice(gpu, &[cur_tok], pos, false)?;
                    {
                        let df = self.dflash.as_mut().unwrap();
                        df.runner.inject(gpu, pos, 1)?;
                        df.injected.truncate(pos as usize);
                        df.injected.push(cur_tok);
                    }
                    self.tok_hist.truncate(pos as usize);
                    self.tok_hist.push(cur_tok);
                    self.record_kv_written(pos as usize, &[cur_tok], false);
                    let (arg, _) = self.prefill_head(gpu, sampler.is_some())?;
                    pending = if let Some(s) = &mut sampler {
                        self.read_full_logits(gpu, &mut s.logits)?;
                        s.draw()
                    } else {
                        arg
                    };
                } else {
                    pending = if let Some(s) = &mut sampler {
                        self.step_sample(gpu, cur_tok, pos, &mut s.logits)?;
                        s.draw()
                    } else {
                        self.step(gpu, cur_tok, pos)?.0
                    };
                }
                burst_drafter.push_committed(&[cur_tok]);
                if let Some(start) = start {
                    let us = start.elapsed().as_secs_f64() * 1e6;
                    let avg = &mut self.dflash.as_mut().unwrap().plain_us;
                    *avg = if *avg > 0.0 { (*avg * 7.0 + us) / 8.0 } else { us };
                }
                pos += 1;
                emitted += 1;
                if !sink(pending) || emitted >= max_new {
                    break;
                }
                continue;
            }

            let start = (profile || parallel).then(std::time::Instant::now);
            let mut burst = vec![pending];
            let mut fork = None;
            let mut used_agree_bp = None;
            if let Some(tail) = side.take() {
                self.dflash.as_ref().unwrap().runner.inject(gpu, pos - inject as u32, inject)?;
                burst.extend(tail.into_iter().take(n - 1));
                if profile { eprintln!("spec weaver side_rows={}", burst.len()); }
            } else {
                let (proposal, _) = self.dflash.as_ref().unwrap().runner.propose(gpu, g, pending, pos, n, inject)?;
                if let Some(bp) = burst_prop.filter(|bp| bp.match_len >= 4 && !proposal.top1.is_empty() && !bp.tokens.is_empty() && proposal.top1[0] == bp.tokens[0]) {
                    let d = bp.tokens.len().min(n - 1);
                    burst.extend_from_slice(&bp.tokens[..d]);
                    used_agree_bp = Some(bp);
                } else {
                    if sampler.is_none() { fork = proposal.wave_fork(); }
                    if parallel && n > 14 {
                        if let Some((i, _)) = fork {
                            let tail = proposal.p1[i..].iter().product::<f32>();
                            if tail >= proposal.p2[i] { fork = None; }
                        }
                    }
                    // Trim low-confidence DFlash tail on macOS MoE when trailing `p1 < 0.18` (`BN=16` verify).
                    let take_df = if cfg!(target_os = "macos") && is_moe && sampler.is_none() {
                        proposal.p1.iter().take_while(|&&p| p >= 0.18).count().clamp(2.min(proposal.top1.len()), proposal.top1.len())
                    } else {
                        proposal.top1.len()
                    };
                    burst.extend_from_slice(&proposal.top1[..take_df]);
                    if fork.is_some_and(|(fi, _)| fi >= take_df) {
                        fork = None;
                    }
                }
            }
            let tree = if parallel {
                fork.take().and_then(|(i, alt)| WaveTree::append(&mut burst, i, alt, (self.ctx - pos) as usize))
            } else { None };
            let verify = profile.then(std::time::Instant::now);
            let (accepted, bonus) = self.verify_and_commit_burst(gpu, &mut burst, pos, false, sampler.as_mut(), tree)?;
            let commit_n = accepted + 1;
            {
                let df = self.dflash.as_mut().unwrap();
                df.injected.truncate(pos as usize);
                df.injected.extend_from_slice(&burst[..commit_n]);
            }
            if let Some(ref bp) = used_agree_bp {
                burst_drafter.record_outcome(bp, accepted, bonus);
            }
            burst_drafter.push_committed(&burst[..commit_n]);

            if parallel {
                let us = start.unwrap().elapsed().as_secs_f64() * 1e6;
                let plain_us = self.dflash.as_ref().unwrap().plain_us;
                active = budget.next(width, accepted + 1, us, plain_us);
                if profile { eprintln!("spec width rows={n} next={active} plain_us={plain_us:.0}"); }
            }
            if let Some((index, alt)) = fork {
                if accepted == index && bonus == alt {
                    side = Some(burst[index + 2..].to_vec());
                }
            }
            if let (Some(start), Some(verify)) = (start, verify) {
                eprintln!("spec dflash proposed={} accepted={accepted} draft_us={} verify_commit_us={}",
                    burst.len() - 1, (verify - start).as_micros(), verify.elapsed().as_micros());
            }
            let mut stopped = false;
            for &token in &burst[1..commit_n] {
                emitted += 1;
                if !sink(token) || emitted >= max_new {
                    stopped = true;
                    break;
                }
            }
            rounds += 1;
            committed += commit_n;
            prev_acc = accepted;
            if !(cfg!(target_os = "macos") && is_moe) {
                let minimum = if width > 8 { width.div_ceil(2) } else { width.min(6) };
                drafting = parallel || side.is_some() || (rounds < 2 && committed >= minimum.div_ceil(2)) || committed >= rounds * minimum;
            }
            inject = commit_n;
            pos += commit_n as u32;
            if stopped {
                if inject > 0 && cfg!(target_os = "macos") {
                    let _ = self.dflash.as_ref().unwrap().runner.inject(gpu, pos - inject as u32, inject);
                }
                break;
            }
            emitted += 1;
            pending = bonus;
            if !sink(pending) || emitted >= max_new {
                if inject > 0 && cfg!(target_os = "macos") {
                    let _ = self.dflash.as_ref().unwrap().runner.inject(gpu, pos - inject as u32, inject);
                }
                break;
            }
        }
        if self.tok_hist.len() > ids.len() && self.dflash.as_ref().is_some_and(|d| d.injected.len() == self.tok_hist.len()) {
            let _ = self.save_prefix_ckpt_ex(gpu, false, false);
        }
        Ok(emitted)
    }

    pub fn reset_state(&mut self, gpu: &Gpu) -> Result<()> {
        gpu.write_buf(&self.keep[self.i_gdn_state], &vec![0u8; self.n_state_slots * self.gdn_state_bytes])?;
        gpu.write_buf(&self.keep[self.i_gdn_conv], &vec![0u8; self.n_state_slots * self.gdn_conv_bytes])?;
        gpu.write_buf(&self.keep[self.i_mtp_h_in], &vec![0u8; self.cfg.n_embd as usize * 4])?;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.gpu_mtp_kv_tokens.clear();
        self.active_bank = None;
        self.last_prefix_hit = 0;
        self.mrope_delta.set(0);
        if let Some(df) = &mut self.dflash { df.injected.clear(); }
        self.history_cache.clear();
        for snap in &mut self.slot_prefix_snaps {
            snap.tokens.clear();
        }
        self.last_batch_prefix_hits.clear();
        Ok(())
    }

    /// Concurrent decode slots (`--slots N`, N > 1, Linux Vulkan); 0 for the single-sequence engine.
    pub fn n_conc_slots(&self) -> usize {
        self.n_conc_slots
    }

    /// Per-slot context window (`--ctx`).
    pub fn ctx_cap(&self) -> u32 {
        self.ctx
    }

    /// Zero the recurrent state (GDN state, GDN conv) of one slot region.
    fn reset_region_state(&self, gpu: &Gpu, region: usize) -> Result<()> {
        let r = region as u64;
        gpu.run_items(
            &[
                Item::Fill(&self.keep[self.i_gdn_state], r * self.gdn_state_bytes as u64, self.gdn_state_bytes as u64, 0, false),
                Item::Fill(&self.keep[self.i_gdn_conv], r * self.gdn_conv_bytes as u64, self.gdn_conv_bytes as u64, 0, false),
            ],
            1,
        )?;
        Ok(())
    }

    /// Push per-layer KV copies for token range `[start_tok..end_tok)` between disjoint slot regions.
    fn push_kv_range_copy<'a>(
        &'a self,
        items: &mut Vec<Item<'a>>,
        from: usize,
        to: usize,
        start_tok: usize,
        end_tok: usize,
    ) {
        if end_tok <= start_tok {
            return;
        }
        let n_attn = self.cfg.n_attn() as usize;
        let kv_reg = self.ms_kv_stride as u64 * self.kv_row_bytes as u64;
        let layer_bytes = self.ctx as u64 * self.kv_row_bytes as u64;
        let off0 = start_tok as u64 * self.kv_row_bytes as u64;
        let len = (end_tok - start_tok) as u64 * self.kv_row_bytes as u64;
        let (f, t) = (from as u64 * kv_reg, to as u64 * kv_reg);
        let buf = &self.keep[self.i_kv_cache];
        for l in 0..n_attn as u64 {
            items.push(Item::Copy(buf, f + l * layer_bytes + off0, buf, t + l * layer_bytes + off0, len));
        }
    }

    /// Return the candidate slot holding the longest strict proper cached prefix of `ids`
    /// (`>= Q35_BATCH_PREFIX_MIN` tokens), or `None` when no candidate matches.
    pub fn batched_slot_hint(&self, ids: &[u32], candidates: &[usize]) -> Option<usize> {
        if self.slot_prefix_snaps.is_empty() || ids.len() <= Q35_BATCH_PREFIX_MIN {
            return None;
        }
        candidates
            .iter()
            .copied()
            .filter_map(|sl| {
                let cached = &self.slot_prefix_snaps.get(sl)?.tokens;
                if cached.len() >= Q35_BATCH_PREFIX_MIN && ids.len() > cached.len() && ids.starts_with(cached) {
                    Some((cached.len(), sl))
                } else {
                    None
                }
            })
            .max_by_key(|&(len, _)| len)
            .map(|(_, sl)| sl)
    }

    /// Cached prefix length reused by the most recent `prefill_ragged_slots` slot (0 on cold prefill).
    pub fn last_batch_prefix_hit(&self) -> usize {
        self.last_batch_prefix_hits.last().copied().unwrap_or(0)
    }

    /// Per-slot cached prefix lengths reused by the most recent `prefill_ragged_slots` call.
    pub fn last_batch_prefix_hits(&self) -> &[usize] {
        &self.last_batch_prefix_hits
    }

    /// Drop the single-sequence bookkeeping so the c=1 path never restores stale prefix state
    /// from region 0 after a batched pass.
    fn clear_sequence_bookkeeping(&mut self) {
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.gpu_mtp_kv_tokens.clear();
        self.mrope_delta.set(0);
        self.live_slot = 0;
        if let Some(df) = &mut self.dflash {
            df.injected.clear();
        }
    }

    /// Zero sequence `slot` (`0..n_conc_slots`) live recurrent state and forget its active prompt
    /// history. Leaves `i_kv_cache` region `slot + 1` and `slot_prefix_snaps[slot]` intact so the
    /// immediately following `prefill_ragged_slots` can reuse a strict proper prefix hit.
    pub fn reset_seq_slot(&mut self, gpu: &Gpu, slot: usize) -> Result<()> {
        if self.n_conc_slots == 0 {
            return Ok(());
        }
        if slot >= self.n_conc_slots {
            bail!("reset_seq_slot slot={slot} >= n_conc_slots={}", self.n_conc_slots);
        }
        self.reset_region_state(gpu, slot + 1)?;
        self.slot_hist[slot].clear();
        self.clear_sequence_bookkeeping();
        Ok(())
    }

    /// Prefill each `(slot, prompt)` into its own KV region and return each slot's first greedy
    /// token. Prompts run one at a time through region 0, reusing `slot_prefix_snaps[slot]` when
    /// `ids` strictly extends the slot's cached prompt, then syncing the new KV slice to `slot + 1`.
    pub fn prefill_ragged_slots(&mut self, gpu: &Gpu, reqs: &[(usize, &[u32])]) -> Result<Vec<u32>> {
        if self.n_conc_slots == 0 {
            bail!("prefill_ragged_slots requires --slots > 1");
        }
        anyhow::ensure!(self.prefill.is_some(), "prefill_ragged_slots requires the Qwen35 prefill plan");
        let mut out = Vec::with_capacity(reqs.len());
        self.last_batch_prefix_hits.clear();
        self.last_batch_prefix_hits.reserve(reqs.len());
        for &(slot, ids) in reqs {
            if slot >= self.n_conc_slots {
                bail!("prefill_ragged_slots slot={slot} >= n_conc_slots={}", self.n_conc_slots);
            }
            if ids.is_empty() {
                bail!("prefill_ragged_slots: empty prompt for slot {slot}");
            }
            let region = slot + 1;
            // Clear the snapshot tag BEFORE mutating GPU buffers so an error/cancel mid-prefill
            // never leaves a stale tag pointing to overwritten KV/state.
            let hit_cached: Option<(Vec<u32>, usize, usize)> = self.slot_prefix_snaps.get_mut(slot).and_then(|snap| {
                let prev = std::mem::take(&mut snap.tokens);
                if prev.len() >= Q35_BATCH_PREFIX_MIN && ids.len() > prev.len() && ids.starts_with(&prev) {
                    Some((prev, snap.i_gdn_state, snap.i_gdn_conv))
                } else {
                    None
                }
            });

            let saved_live = self.live_slot;
            self.clear_sequence_bookkeeping();
            let pos0 = if let Some((cached, i_gs, i_gc)) = hit_cached {
                let n = cached.len();
                let mut items = Vec::with_capacity(self.cfg.n_attn() as usize + 2);
                self.push_kv_range_copy(&mut items, region, 0, 0, n);
                items.push(Item::Copy(
                    &self.keep[i_gs],
                    0,
                    &self.keep[self.i_gdn_state],
                    (region * self.gdn_state_bytes) as u64,
                    self.gdn_state_bytes as u64,
                ));
                items.push(Item::Copy(
                    &self.keep[i_gc],
                    0,
                    &self.keep[self.i_gdn_conv],
                    (region * self.gdn_conv_bytes) as u64,
                    self.gdn_conv_bytes as u64,
                ));
                gpu.run_items(&items, 1)?;
                self.tok_hist = cached.clone();
                self.gpu_kv_tokens = cached;
                n
            } else {
                self.reset_region_state(gpu, region)?;
                0
            };

            self.live_slot = region;
            let save_snap = slot < self.slot_prefix_snaps.len();
            // ChatML `reasoning_effort: "none"` appends `<think>\n\n</think>\n\n` to the prompt
            // tail and strips it when that turn moves into history; snapshot right before `<think>`
            // so the next chat turn strictly extends the cached prefix.
            let snap_end = if save_snap {
                self.think_tok_id
                    .and_then(|tid| {
                        let tail_lo = ids.len().saturating_sub(8);
                        ids[tail_lo..]
                            .iter()
                            .position(|&t| t == tid)
                            .map(|rel| tail_lo + rel)
                            .filter(|&sp| sp > pos0 && sp < ids.len() && sp >= Q35_BATCH_PREFIX_MIN)
                    })
                    .unwrap_or(ids.len())
            } else {
                ids.len()
            };

            let run_span = |this: &mut Self, span: &[u32], start: usize, run_head: bool| -> Result<u32> {
                if span.len() >= 8 {
                    this.prefill_fast_ex(gpu, span, false, run_head, false).map(|(p, _)| p)
                } else {
                    let mut pred = 0u32;
                    for (i, &tok) in span.iter().enumerate() {
                        pred = this.step(gpu, tok, (start + i) as u32)?.0;
                    }
                    Ok(pred)
                }
            };

            let res: Result<(u32, bool)> = if snap_end < ids.len() {
                run_span(self, &ids[pos0..snap_end], pos0, false).and_then(|_| {
                    let snap = &self.slot_prefix_snaps[slot];
                    gpu.run_items(
                        &[
                            Item::Copy(
                                &self.keep[self.i_gdn_state],
                                (region * self.gdn_state_bytes) as u64,
                                &self.keep[snap.i_gdn_state],
                                0,
                                self.gdn_state_bytes as u64,
                            ),
                            Item::Copy(
                                &self.keep[self.i_gdn_conv],
                                (region * self.gdn_conv_bytes) as u64,
                                &self.keep[snap.i_gdn_conv],
                                0,
                                self.gdn_conv_bytes as u64,
                            ),
                        ],
                        1,
                    )?;
                    run_span(self, &ids[snap_end..], snap_end, true).map(|p| (p, true))
                })
            } else {
                run_span(self, &ids[pos0..], pos0, true).map(|p| (p, false))
            };
            self.live_slot = saved_live;
            let (pred, snap_already_copied) = res?;

            // Copy only the newly prefilled KV slice `[pos0..ids.len())` to `region` and (when not
            // already saved at `snap_end`) snapshot post-prefill GDN/conv state in one submission.
            let record_snap = save_snap && snap_end >= Q35_BATCH_PREFIX_MIN;
            let mut items = Vec::with_capacity(self.cfg.n_attn() as usize + 2);
            self.push_kv_range_copy(&mut items, 0, region, pos0, ids.len());
            if record_snap && !snap_already_copied {
                let snap = &self.slot_prefix_snaps[slot];
                items.push(Item::Copy(
                    &self.keep[self.i_gdn_state],
                    (region * self.gdn_state_bytes) as u64,
                    &self.keep[snap.i_gdn_state],
                    0,
                    self.gdn_state_bytes as u64,
                ));
                items.push(Item::Copy(
                    &self.keep[self.i_gdn_conv],
                    (region * self.gdn_conv_bytes) as u64,
                    &self.keep[snap.i_gdn_conv],
                    0,
                    self.gdn_conv_bytes as u64,
                ));
            }
            gpu.run_items(&items, 1)?;
            if record_snap {
                self.slot_prefix_snaps[slot].tokens = ids[..snap_end].to_vec();
            }
            self.last_batch_prefix_hits.push(pos0);
            self.slot_hist[slot] = ids.to_vec();
            self.clear_sequence_bookkeeping();
            out.push(pred);
        }
        Ok(out)
    }

    /// Batched greedy decode: feed `toks[m]` at `positions[m]` in `slot_ids[m]` as one `M = B` trunk
    /// pass with a multislot frame (per-row position and sequence slot). Returns the next token per row.
    pub fn step_decode_slots(
        &mut self,
        gpu: &Gpu,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
    ) -> Result<Vec<u32>> {
        const RMODE_MULTISLOT: u32 = 0x0400_0000;
        if self.n_conc_slots == 0 {
            bail!("step_decode_slots requires --slots > 1");
        }
        let b = slot_ids.len();
        if toks.len() != b || positions.len() != b {
            bail!("step_decode_slots: slot/tok/pos length mismatch ({b}/{}/{})", toks.len(), positions.len());
        }
        if b == 0 || b > 8 {
            bail!("step_decode_slots expected 1..=8 rows, got {b}");
        }
        for m in 0..b {
            if slot_ids[m] >= self.n_conc_slots {
                bail!("step_decode_slots row {m}: slot {} >= n_conc_slots {}", slot_ids[m], self.n_conc_slots);
            }
            if positions[m] >= self.ctx as usize {
                bail!("step_decode_slots row {m}: pos {} exceeds ctx {}", positions[m], self.ctx);
            }
        }
        // Smallest recorded trunk graph that fits the active rows (state is written in place per row).
        let m_graph = if b <= 1 {
            1
        } else if b <= 2 && self.cmd_m2.is_some() {
            2
        } else if b <= 4 && self.cmd_m4.is_some() {
            4
        } else if self.cmd_m8.is_some() {
            8
        } else {
            bail!("step_decode_slots: no M=8 graph recorded (cmd_m8 missing)");
        };
        let mut padded: Vec<u32> = Vec::with_capacity(m_graph);
        padded.extend_from_slice(toks);
        while padded.len() < m_graph {
            padded.push(toks[b - 1]);
        }
        self.embed_tokens_into_buf(gpu, &self.keep[self.i_h], &padded)?;
        let mut frame = [0u32; 32];
        frame[2] = self.n_state_slots as u32;
        frame[6] = RMODE_MULTISLOT | b as u32;
        frame[13] = self.ms_kv_stride;
        for m in 0..b {
            frame[16 + m] = positions[m] as u32;
            frame[24 + m] = (slot_ids[m] + 1) as u32;
        }
        for m in b..m_graph {
            frame[16 + m] = 0;
            frame[24 + m] = (slot_ids[0] + 1) as u32;
        }
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        if self.moe_streamer.is_some() {
            self.submit_streamed_trunk(gpu, m_graph)?;
        } else {
            let cmd: &RecordedCmd = match m_graph {
                1 => &self.cmd_m1,
                2 if self.cmd_m2.is_some() => self.cmd_m2.as_ref().unwrap(),
                4 if self.cmd_m4.is_some() => self.cmd_m4.as_ref().unwrap(),
                _ => self.cmd_m8.as_ref().unwrap(),
            };
            gpu.submit_recorded(cmd)?;
        }
        let mut out = vec![0u32; m_graph];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out))?;
        for m in 0..b {
            self.slot_hist[slot_ids[m]].push(toks[m]);
        }
        out.truncate(b);
        Ok(out)
    }

    fn clear_live_state(&mut self, gpu: &Gpu) -> Result<()> {
        gpu.write_buf(&self.keep[self.i_gdn_state], &vec![0u8; self.gdn_state_bytes])?;
        gpu.write_buf(&self.keep[self.i_gdn_conv], &vec![0u8; self.gdn_conv_bytes])?;
        gpu.write_buf(&self.keep[self.i_mtp_h_in], &vec![0u8; self.cfg.n_embd as usize * 4])?;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.mrope_delta.set(0);
        Ok(())
    }

    fn record_kv_written(&mut self, pos0: usize, toks: &[u32], with_mtp: bool) {
        if self.gpu_kv_tokens.len() > pos0 {
            self.gpu_kv_tokens.truncate(pos0);
        }
        if self.gpu_kv_tokens.len() == pos0 {
            self.gpu_kv_tokens.extend_from_slice(toks);
        } else {
            self.gpu_kv_tokens.clear();
        }
        if with_mtp {
            if self.gpu_mtp_kv_tokens.len() > pos0 {
                self.gpu_mtp_kv_tokens.truncate(pos0);
            }
            if self.gpu_mtp_kv_tokens.len() == pos0 {
                self.gpu_mtp_kv_tokens.extend_from_slice(toks);
            } else {
                self.gpu_mtp_kv_tokens.clear();
            }
        }
    }

    fn select_or_create_cold_bank(&mut self) -> usize {
        self.history_cache.tick += 1;
        let t = self.history_cache.tick;
        if self.history_cache.banks.len() < self.history_cache.max_banks {
            self.history_cache.banks.push(Q35HistoryBank {
                tokens: Vec::new(),
                mtp_kv_len: 0,
                df_kv_len: 0,
                cap_rows: 0,
                kv_bank: None,
                df_kv_bufs: Vec::new(),
                anchors: Vec::new(),
                kv_bytes: 0,
                last_used_tick: t,
            });
            let bi = self.history_cache.banks.len() - 1;
            self.active_bank = Some(bi);
            bi
        } else {
            let victim = self
                .history_cache
                .banks
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| b.last_used_tick)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let b = &mut self.history_cache.banks[victim];
            b.tokens.clear();
            b.mtp_kv_len = 0;
            b.df_kv_len = 0;
            b.anchors.clear();
            b.last_used_tick = t;
            self.history_cache.recompute_bytes();
            self.active_bank = Some(victim);
            victim
        }
    }

    fn save_prefix_ckpt(&mut self, gpu: &Gpu, with_mtp: bool) -> Result<()> {
        self.save_prefix_ckpt_ex(gpu, with_mtp, false)
    }

    fn save_prefix_ckpt_ex(&mut self, gpu: &Gpu, with_mtp: bool, save_h_end: bool) -> Result<()> {
        if self.n_conc_slots > 0 {
            return Ok(());
        }
        let len = self.tok_hist.len();
        if len < 8 || len > self.ctx as usize || self.gpu_kv_tokens.len() < len {
            return Ok(());
        }
        let mut bi = match self.active_bank {
            Some(idx) if idx < self.history_cache.banks.len() => idx,
            _ => self.select_or_create_cold_bank(),
        };

        let e_bytes = self.cfg.n_embd as usize * 4;
        let has_df_here = self
            .dflash
            .as_ref()
            .is_some_and(|d| d.injected.len() >= len && d.injected[..len] == self.tok_hist[..]);
        let (n_df, df_row_b) = match &self.dflash {
            Some(df) if has_df_here => (df.runner.cfg.n_layer, df.runner.kv_row_bytes()),
            _ => (0, 0),
        };
        let cur_cap = self.history_cache.banks[bi].cap_rows;
        let need_cap = if len > cur_cap {
            len.max(Q35_BANK_GROW_STRIDE)
                .div_ceil(Q35_BANK_GROW_STRIDE)
                .saturating_mul(Q35_BANK_GROW_STRIDE)
                .min(self.ctx as usize)
        } else {
            cur_cap
        };
        let need_df_alloc = n_df > 0 && self.history_cache.banks[bi].df_kv_bufs.is_empty();
        // Old buffers stay live until their GPU copies finish. Admit the entire replacement.
        let mut grow_bytes = 0;
        if need_cap > cur_cap {
            grow_bytes += (need_cap * self.total_kv_layers * self.kv_row_bytes).max(16);
        }
        if need_cap > cur_cap || need_df_alloc {
            grow_bytes += n_df * 2 * (need_cap * df_row_b).max(16);
        }
        let anchor_unit = self.gdn_state_bytes.max(16) + self.gdn_conv_bytes.max(16)
            + e_bytes.max(16) + (2 * e_bytes).max(16);
        let existing_same = self.history_cache.banks[bi]
            .anchors
            .iter()
            .any(|a| a.len == len && common_prefix_len_u32(&self.history_cache.banks[bi].tokens, &self.tok_hist) >= len);
        let need_bytes = grow_bytes + if existing_same { 0 } else { anchor_unit };
        let admitted = self.history_cache.make_room(need_bytes, !existing_same, &mut bi);
        self.active_bank = Some(bi);
        if !admitted {
            return Ok(());
        }

        let common = common_prefix_len_u32(&self.history_cache.banks[bi].tokens, &self.tok_hist);
        if common < self.history_cache.banks[bi].tokens.len() {
            let b = &mut self.history_cache.banks[bi];
            b.tokens.truncate(common);
            b.mtp_kv_len = b.mtp_kv_len.min(common);
            b.df_kv_len = b.df_kv_len.min(common);
            b.anchors.retain(|a| a.len <= common);
        }

        // Grow bank KV storage on demand in `512`-row increments via GPU-to-GPU blits.
        if need_cap > cur_cap || need_df_alloc {
            let eff_cap = need_cap;
            let mut replacement_kv = None;
            if eff_cap > self.history_cache.banks[bi].cap_rows || self.history_cache.banks[bi].kv_bank.is_none() {
                let new_kv_b = gpu.alloc((self.total_kv_layers * eff_cap * self.kv_row_bytes).max(16) as u64)?;
                if common > 0 {
                    if let Some(ref old_kv) = self.history_cache.banks[bi].kv_bank {
                        let old_cap = self.history_cache.banks[bi].cap_rows;
                        let cp_len = (common * self.kv_row_bytes) as u64;
                        let mut g_items = Vec::with_capacity(self.total_kv_layers);
                        for l in 0..self.total_kv_layers {
                            g_items.push(Item::Copy(
                                old_kv,
                                (l * old_cap * self.kv_row_bytes) as u64,
                                &new_kv_b,
                                (l * eff_cap * self.kv_row_bytes) as u64,
                                cp_len,
                            ));
                        }
                        let _ = gpu.run_items(&g_items, 1)?;
                    }
                }
                replacement_kv = Some(new_kv_b);
            }
            if n_df > 0 && (eff_cap > self.history_cache.banks[bi].cap_rows || self.history_cache.banks[bi].df_kv_bufs.is_empty()) {
                let mut new_df = Vec::with_capacity(n_df);
                for _ in 0..n_df {
                    let kb = gpu.alloc((eff_cap * df_row_b).max(16) as u64)?;
                    let vb = gpu.alloc((eff_cap * df_row_b).max(16) as u64)?;
                    new_df.push((kb, vb));
                }
                let df_keep = common.min(self.history_cache.banks[bi].df_kv_len);
                if df_keep > 0 && !self.history_cache.banks[bi].df_kv_bufs.is_empty() {
                    let cp_df = (df_keep * df_row_b) as u64;
                    let mut g_items = Vec::with_capacity(n_df * 2);
                    for ((ok, ov), (nk, nv)) in self.history_cache.banks[bi].df_kv_bufs.iter().zip(&new_df) {
                        g_items.push(Item::Copy(ok, 0, nk, 0, cp_df));
                        g_items.push(Item::Copy(ov, 0, nv, 0, cp_df));
                    }
                    let _ = gpu.run_items(&g_items, 1)?;
                }
                self.history_cache.banks[bi].df_kv_bufs = new_df;
            }
            let bank = &mut self.history_cache.banks[bi];
            if replacement_kv.is_some() {
                bank.kv_bank = replacement_kv;
            }
            bank.cap_rows = eff_cap;
            bank.kv_bytes = (self.total_kv_layers * eff_cap * self.kv_row_bytes).max(16)
                + bank.df_kv_bufs.iter().map(|(k, v)| (k.size + v.size) as usize).sum::<usize>();
            self.history_cache.recompute_bytes();
        }

        self.history_cache.tick += 1;
        let tick = self.history_cache.tick;
        let ai = if let Some(idx) = self.history_cache.banks[bi].anchors.iter().position(|a| a.len == len) {
            idx
        } else {
            let gdn_state = gpu.alloc(self.gdn_state_bytes.max(16) as u64)?;
            let gdn_conv = gpu.alloc(self.gdn_conv_bytes.max(16) as u64)?;
            let mtp_h = gpu.alloc(e_bytes.max(16) as u64)?;
            let h_end = gpu.alloc((2 * e_bytes).max(16) as u64)?;
            self.history_cache.banks[bi].anchors.push(Q35RecAnchor {
                len,
                gdn_state,
                gdn_conv,
                has_mtp_h: false,
                mtp_h,
                has_h_end: false,
                h_end,
                has_df_kv: false,
                approx_bytes: anchor_unit,
                last_used_tick: tick,
            });
            self.history_cache.recompute_bytes();
            self.history_cache.banks[bi].anchors.len() - 1
        };

        let mtp_valid_here = with_mtp && self.has_mtp && self.gpu_mtp_kv_tokens.len() >= len;
        let delta_kv = len.saturating_sub(common);
        let mtp_prev = self.history_cache.banks[bi].mtp_kv_len.min(common);
        let delta_mtp = if mtp_valid_here { len.saturating_sub(mtp_prev) } else { 0 };
        let df_prev = self.history_cache.banks[bi].df_kv_len.min(common);
        let delta_df = if has_df_here { len.saturating_sub(df_prev) } else { 0 };

        let gdn_off = (self.live_slot * self.gdn_state_bytes) as u64;
        let conv_off = (self.live_slot * self.gdn_conv_bytes) as u64;
        let n_attn = self.cfg.n_attn() as usize;
        let cap_rows = self.history_cache.banks[bi].cap_rows;

        {
            let bank = &self.history_cache.banks[bi];
            let anchor = &bank.anchors[ai];
            let kv_dst = bank.kv_bank.as_ref().unwrap();
            let mut items: Vec<Item> = Vec::with_capacity(5 + self.total_kv_layers + n_df * 2);
            items.push(Item::Copy(
                &self.keep[self.i_gdn_state],
                gdn_off,
                &anchor.gdn_state,
                0,
                self.gdn_state_bytes as u64,
            ));
            items.push(Item::Copy(
                &self.keep[self.i_gdn_conv],
                conv_off,
                &anchor.gdn_conv,
                0,
                self.gdn_conv_bytes as u64,
            ));
            if with_mtp && self.has_mtp {
                items.push(Item::Copy(&self.keep[self.i_mtp_h_in], 0, &anchor.mtp_h, 0, e_bytes as u64));
            }
            if save_h_end {
                items.push(Item::Copy(&self.keep[self.i_h], 0, &anchor.h_end, 0, e_bytes as u64));
                items.push(Item::Copy(&self.keep[self.i_h_norm], 0, &anchor.h_end, e_bytes as u64, e_bytes as u64));
            }
            if delta_kv > 0 {
                let cp_len = (delta_kv * self.kv_row_bytes) as u64;
                for l in 0..n_attn {
                    let s_off = ((l * self.ctx as usize + common) * self.kv_row_bytes) as u64;
                    let d_off = ((l * cap_rows + common) * self.kv_row_bytes) as u64;
                    items.push(Item::Copy(&self.keep[self.i_kv_cache], s_off, kv_dst, d_off, cp_len));
                }
            }
            if delta_mtp > 0 && self.total_kv_layers > n_attn {
                let l = n_attn;
                let cp_len = (delta_mtp * self.kv_row_bytes) as u64;
                let s_off = ((l * self.ctx as usize + mtp_prev) * self.kv_row_bytes) as u64;
                let d_off = ((l * cap_rows + mtp_prev) * self.kv_row_bytes) as u64;
                items.push(Item::Copy(&self.keep[self.i_kv_cache], s_off, kv_dst, d_off, cp_len));
            }
            if delta_df > 0 {
                if let Some(ref df) = self.dflash {
                    let s_off = (df_prev * df_row_b) as u64;
                    let cp_len = (delta_df * df_row_b) as u64;
                    for ((sk, sv), (bk, bv)) in df.runner.kv_bufs().into_iter().zip(&bank.df_kv_bufs) {
                        items.push(Item::Copy(sk, s_off, bk, s_off, cp_len));
                        items.push(Item::Copy(sv, s_off, bv, s_off, cp_len));
                    }
                }
            }
            gpu.run_items(&items, 1)?;
        }

        {
            let bank = &mut self.history_cache.banks[bi];
            bank.last_used_tick = tick;
            if len > bank.tokens.len() {
                bank.tokens.extend_from_slice(&self.tok_hist[common..]);
            }
            if mtp_valid_here {
                bank.mtp_kv_len = bank.mtp_kv_len.max(len);
            }
            if has_df_here {
                bank.df_kv_len = bank.df_kv_len.max(len);
            }
            let a = &mut bank.anchors[ai];
            a.last_used_tick = tick;
            a.has_mtp_h |= with_mtp && self.has_mtp;
            if save_h_end {
                a.has_h_end = true;
            }
            a.has_df_kv |= has_df_here;
        }
        Ok(())
    }

    pub fn set_prefill_chunk_cap(&mut self, cap: Option<usize>) {
        if let Some(ref mut pf) = self.prefill {
            pf.set_chunk_override(cap);
        }
    }

    /// Override the `--kv-snapshot` destination path and GGUF identity (used by tests).
    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, q35_kv_snapshot_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> Vec<u8> {
        let mut w = Vec::with_capacity(8 * 15);
        q35_put_u64(
            &mut w,
            Q35_KV_SNAPSHOT_MAGIC as u64 | ((Q35_KV_SNAPSHOT_VERSION as u64) << 32),
        );
        for v in ident.into_iter().chain([
            self.ctx as u64,
            self.kv_q8 as u64,
            self.n_conc_slots as u64,
            self.total_kv_layers as u64,
            self.kv_row_bytes as u64,
            self.gdn_state_bytes as u64,
            self.gdn_conv_bytes as u64,
            self.cfg.n_embd as u64,
            self.has_mtp as u64,
            self.dflash.is_some() as u64,
            self.cfg.n_attn() as u64,
        ]) {
            q35_put_u64(&mut w, v);
        }
        w
    }

    /// Dump the active conversation KV + recurrent state to `<path>.tmp`, then atomically rename
    /// onto `<path>` so the next `serve` / proxy start skips cold re-prefill.
    /// Supports both single-slot `Q35HistoryCache` banks (`--slots 1`) and batched per-slot
    /// snapshots (`--slots > 1`). Skips DFlash runs (which keep separate draft KV).
    pub fn save_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        if self.dflash.is_some() {
            eprintln!("Qwen35: kv snapshot skipped: DFlash draft KV is not snapshotted");
            return Ok(false);
        }
        if self.n_conc_slots > 0 {
            return self.save_kv_snapshot_batched(gpu, &path, ident);
        }
        let t0 = std::time::Instant::now();
        let Some(bi) = self
            .history_cache
            .banks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.tokens.len() >= prefix_cache::MIN_ANCHOR_LEN
                    && b.kv_bank.is_some()
                    && !b.anchors.is_empty()
            })
            .max_by_key(|(_, b)| (b.last_used_tick, b.tokens.len()))
            .map(|(bi, _)| bi)
        else {
            eprintln!("Qwen35: kv snapshot skipped: no conversation bank is populated");
            return Ok(false);
        };

        let bank = &self.history_cache.banks[bi];
        // Pick up to `Q35_KV_SNAPSHOT_MAX_ANCHORS` distinct anchors: the 3 longest (covering
        // gen-end, prompt-end, and pre-`<think>` pre-gen-end for reasoning_effort=none) plus the
        // shortest base anchor if another slot remains.
        let mut by_len: Vec<usize> = bank
            .anchors
            .iter()
            .enumerate()
            .filter(|(_, a)| a.len >= prefix_cache::MIN_ANCHOR_LEN)
            .map(|(i, _)| i)
            .collect();
        by_len.sort_by(|&a, &b| {
            bank.anchors[b]
                .len
                .cmp(&bank.anchors[a].len)
                .then_with(|| bank.anchors[b].last_used_tick.cmp(&bank.anchors[a].last_used_tick))
        });
        let mut anchor_idxs: Vec<usize> = Vec::with_capacity(Q35_KV_SNAPSHOT_MAX_ANCHORS);
        let top_k = Q35_KV_SNAPSHOT_MAX_ANCHORS.saturating_sub(1);
        for &idx in by_len.iter().take(top_k) {
            anchor_idxs.push(idx);
        }
        if let Some(&shortest) = by_len.last() {
            if anchor_idxs.len() < Q35_KV_SNAPSHOT_MAX_ANCHORS && !anchor_idxs.contains(&shortest) {
                anchor_idxs.push(shortest);
            }
        }
        if anchor_idxs.is_empty() {
            eprintln!("Qwen35: kv snapshot skipped: no valid anchors in bank");
            return Ok(false);
        }

        let bank_len = bank.tokens.len();
        let mtp_kv_len = bank.mtp_kv_len.min(bank_len);
        let cap_rows = bank.cap_rows as u64;
        let n_attn = self.cfg.n_attn() as usize;
        let e_bytes = (self.cfg.n_embd as u64) * 4;
        let kv_layer_bytes = bank_len as u64 * self.kv_row_bytes as u64;
        let anchor_bytes = (self.gdn_state_bytes + self.gdn_conv_bytes) as u64 + 3 * e_bytes;
        let stage_bytes = kv_layer_bytes.max(anchor_bytes).max(16);
        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        let mut w = Vec::with_capacity(64);

        out.write_all(&self.kv_snapshot_header(ident))?;
        for v in [cap_rows, bank_len as u64, mtp_kv_len as u64, bank.last_used_tick] {
            q35_put_u64(&mut w, v);
        }
        out.write_all(&w)?;
        out.write_all(bytemuck::cast_slice(&bank.tokens))?;

        let kv_src = bank.kv_bank.as_ref().unwrap();
        for l in 0..self.total_kv_layers {
            let rows = if l < n_attn { bank_len } else { mtp_kv_len };
            let bytes = rows as u64 * self.kv_row_bytes as u64;
            let src_off = l as u64 * cap_rows * self.kv_row_bytes as u64;
            q35_snapshot_read_out(
                gpu,
                &stage,
                &mut buf,
                &[Item::Copy(kv_src, src_off, &stage, 0, bytes)],
                bytes,
                &mut out,
            )?;
        }

        w.clear();
        q35_put_u64(&mut w, anchor_idxs.len() as u64);
        out.write_all(&w)?;
        for &ai in &anchor_idxs {
            let a = &bank.anchors[ai];
            w.clear();
            for v in [a.len as u64, a.has_mtp_h as u64, a.has_h_end as u64, a.last_used_tick] {
                q35_put_u64(&mut w, v);
            }
            out.write_all(&w)?;
            let mut items = Vec::with_capacity(4);
            let mut off = 0u64;
            items.push(Item::Copy(&a.gdn_state, 0, &stage, off, self.gdn_state_bytes as u64));
            off += self.gdn_state_bytes as u64;
            items.push(Item::Copy(&a.gdn_conv, 0, &stage, off, self.gdn_conv_bytes as u64));
            off += self.gdn_conv_bytes as u64;
            if a.has_mtp_h {
                items.push(Item::Copy(&a.mtp_h, 0, &stage, off, e_bytes));
                off += e_bytes;
            }
            if a.has_h_end {
                items.push(Item::Copy(&a.h_end, 0, &stage, off, 2 * e_bytes));
                off += 2 * e_bytes;
            }
            q35_snapshot_read_out(gpu, &stage, &mut buf, &items, off, &mut out)?;
        }

        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "Qwen35: wrote kv snapshot {} ({bank_len} tokens, {} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            anchor_idxs.len(),
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    fn save_kv_snapshot_batched(&mut self, gpu: &Gpu, path: &Path, ident: [u64; 3]) -> Result<bool> {
        let t0 = std::time::Instant::now();
        let populated: Vec<usize> = self
            .slot_prefix_snaps
            .iter()
            .enumerate()
            .filter(|(_, s)| s.tokens.len() >= Q35_BATCH_PREFIX_MIN)
            .map(|(i, _)| i)
            .collect();
        if populated.is_empty() {
            eprintln!("Qwen35: kv snapshot skipped: no batched slot snapshot is populated");
            return Ok(false);
        }
        let max_len = populated
            .iter()
            .map(|&s| self.slot_prefix_snaps[s].tokens.len())
            .max()
            .unwrap_or(0);
        let n_attn = self.cfg.n_attn() as usize;
        let kv_reg = self.ms_kv_stride as u64 * self.kv_row_bytes as u64;
        let layer_bytes = self.ctx as u64 * self.kv_row_bytes as u64;
        let rec_bytes = (self.gdn_state_bytes + self.gdn_conv_bytes) as u64;
        let stage_bytes = (max_len as u64 * self.kv_row_bytes as u64).max(rec_bytes).max(16);
        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        let mut w = Vec::with_capacity(32);

        out.write_all(&self.kv_snapshot_header(ident))?;
        q35_put_u64(&mut w, populated.len() as u64);
        out.write_all(&w)?;

        let mut total_toks = 0usize;
        for &s in &populated {
            let snap = &self.slot_prefix_snaps[s];
            let len = snap.tokens.len();
            total_toks += len;
            w.clear();
            q35_put_u64(&mut w, s as u64);
            q35_put_u64(&mut w, len as u64);
            out.write_all(&w)?;
            out.write_all(bytemuck::cast_slice(&snap.tokens))?;
            q35_snapshot_read_out(
                gpu,
                &stage,
                &mut buf,
                &[
                    Item::Copy(&self.keep[snap.i_gdn_state], 0, &stage, 0, self.gdn_state_bytes as u64),
                    Item::Copy(
                        &self.keep[snap.i_gdn_conv],
                        0,
                        &stage,
                        self.gdn_state_bytes as u64,
                        self.gdn_conv_bytes as u64,
                    ),
                ],
                rec_bytes,
                &mut out,
            )?;
            let reg_base = (s + 1) as u64 * kv_reg;
            let bytes = len as u64 * self.kv_row_bytes as u64;
            for l in 0..n_attn as u64 {
                q35_snapshot_read_out(
                    gpu,
                    &stage,
                    &mut buf,
                    &[Item::Copy(&self.keep[self.i_kv_cache], reg_base + l * layer_bytes, &stage, 0, bytes)],
                    bytes,
                    &mut out,
                )?;
            }
        }

        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "Qwen35: wrote batched kv snapshot {} ({} slots, {total_toks} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            populated.len(),
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a KV snapshot saved by the previous process. Missing files are ordinary cold starts;
    /// header mismatches or corrupt files are logged and ignored.
    pub fn restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        if self.dflash.is_some() {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        let Ok(bytes) = std::fs::read(&path) else {
            return Ok(false);
        };
        let header = self.kv_snapshot_header(ident);
        let mut c = Q35SnapCursor { b: &bytes, pos: 0 };
        match c.bytes(header.len()) {
            Ok(h) if h == header.as_slice() => {}
            _ => {
                eprintln!(
                    "Qwen35: kv snapshot {} ignored: written for a different model, context, slots or KV geometry",
                    path.display()
                );
                return Ok(false);
            }
        }
        let res = if self.n_conc_slots > 0 {
            self.apply_kv_snapshot_batched(gpu, &mut c, &path, bytes.len(), t0)
        } else {
            self.apply_kv_snapshot_banked(gpu, &mut c, &path, bytes.len(), t0)
        };
        match res {
            Ok(ok) => Ok(ok),
            Err(e) => {
                eprintln!("Qwen35: kv snapshot {} ignored: {e:#}", path.display());
                Ok(false)
            }
        }
    }

    fn apply_kv_snapshot_banked(
        &mut self,
        gpu: &Gpu,
        c: &mut Q35SnapCursor<'_>,
        path: &Path,
        file_bytes: usize,
        t0: std::time::Instant,
    ) -> Result<bool> {
        let cap_saved = c.u64()? as usize;
        let len = c.u64()? as usize;
        let mtp_kv_len = c.u64()? as usize;
        let tick = c.u64()?;
        ensure!(
            len >= prefix_cache::MIN_ANCHOR_LEN
                && len <= self.ctx as usize
                && cap_saved >= len
                && mtp_kv_len <= len,
            "bank holds {len} tokens in {cap_saved} rows (ctx {})",
            self.ctx
        );
        let tokens = c.tokens(len)?;
        let n_attn = self.cfg.n_attn() as usize;
        let mut layers: Vec<&[u8]> = Vec::with_capacity(self.total_kv_layers);
        for l in 0..self.total_kv_layers {
            let rows = if l < n_attn { len } else { mtp_kv_len };
            layers.push(c.bytes(rows * self.kv_row_bytes)?);
        }
        let n_anchors = c.u64()? as usize;
        ensure!(n_anchors >= 1 && n_anchors <= Q35_KV_SNAPSHOT_MAX_ANCHORS, "{n_anchors} anchors");
        let e_bytes = self.cfg.n_embd as usize * 4;
        struct ParsedAnchor<'a> {
            len: usize,
            has_mtp_h: bool,
            has_h_end: bool,
            tick: u64,
            gdn: &'a [u8],
            conv: &'a [u8],
            mtp_h: Option<&'a [u8]>,
            h_end: Option<&'a [u8]>,
        }
        let mut parsed = Vec::with_capacity(n_anchors);
        for _ in 0..n_anchors {
            let a_len = c.u64()? as usize;
            let has_mtp_h = c.u64()? != 0;
            let has_h_end = c.u64()? != 0;
            let a_tick = c.u64()?;
            ensure!(
                a_len >= prefix_cache::MIN_ANCHOR_LEN && a_len <= len,
                "anchor holds {a_len} of {len} tokens"
            );
            let gdn = c.bytes(self.gdn_state_bytes)?;
            let conv = c.bytes(self.gdn_conv_bytes)?;
            let mtp_h = if has_mtp_h { Some(c.bytes(e_bytes)?) } else { None };
            let h_end = if has_h_end { Some(c.bytes(2 * e_bytes)?) } else { None };
            parsed.push(ParsedAnchor { len: a_len, has_mtp_h, has_h_end, tick: a_tick, gdn, conv, mtp_h, h_end });
        }
        ensure!(c.pos == c.b.len(), "{} trailing bytes", c.b.len() - c.pos);

        let cap_rows = len
            .max(Q35_BANK_GROW_STRIDE)
            .div_ceil(Q35_BANK_GROW_STRIDE)
            .saturating_mul(Q35_BANK_GROW_STRIDE)
            .min(self.ctx as usize);
        let kv_bytes = (self.total_kv_layers * cap_rows * self.kv_row_bytes).max(16);
        let anchor_unit = self.gdn_state_bytes.max(16)
            + self.gdn_conv_bytes.max(16)
            + e_bytes.max(16)
            + (2 * e_bytes).max(16);
        ensure!(
            kv_bytes + n_anchors * anchor_unit <= self.history_cache.max_bytes,
            "snapshot needs {} MiB > history cache budget {} MiB",
            (kv_bytes + n_anchors * anchor_unit) >> 20,
            self.history_cache.max_bytes >> 20
        );

        let kv_bank = gpu.alloc(kv_bytes as u64)?;
        for (l, data) in layers.iter().enumerate() {
            if !data.is_empty() {
                gpu.write_buf_at(&kv_bank, (l * cap_rows * self.kv_row_bytes) as u64, data)?;
            }
        }
        let mut anchors = Vec::with_capacity(n_anchors);
        for a in parsed {
            let gdn_state = gpu.alloc(self.gdn_state_bytes.max(16) as u64)?;
            let gdn_conv = gpu.alloc(self.gdn_conv_bytes.max(16) as u64)?;
            let mtp_h = gpu.alloc(e_bytes.max(16) as u64)?;
            let h_end = gpu.alloc((2 * e_bytes).max(16) as u64)?;
            gpu.write_buf_at(&gdn_state, 0, a.gdn)?;
            gpu.write_buf_at(&gdn_conv, 0, a.conv)?;
            if let Some(m) = a.mtp_h {
                gpu.write_buf_at(&mtp_h, 0, m)?;
            }
            if let Some(h) = a.h_end {
                gpu.write_buf_at(&h_end, 0, h)?;
            }
            anchors.push(Q35RecAnchor {
                len: a.len,
                gdn_state,
                gdn_conv,
                has_mtp_h: a.has_mtp_h,
                mtp_h,
                has_h_end: a.has_h_end,
                h_end,
                has_df_kv: false,
                approx_bytes: anchor_unit,
                last_used_tick: a.tick,
            });
        }

        self.history_cache.banks.clear();
        self.history_cache.banks.push(Q35HistoryBank {
            tokens,
            mtp_kv_len,
            df_kv_len: 0,
            cap_rows,
            kv_bank: Some(kv_bank),
            df_kv_bufs: Vec::new(),
            anchors,
            kv_bytes,
            last_used_tick: tick,
        });
        self.history_cache.tick = tick;
        self.history_cache.recompute_bytes();
        self.active_bank = Some(0);
        eprintln!(
            "Qwen35: restored kv snapshot {} ({len} tokens, {n_anchors} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            file_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    fn apply_kv_snapshot_batched(
        &mut self,
        gpu: &Gpu,
        c: &mut Q35SnapCursor<'_>,
        path: &Path,
        file_bytes: usize,
        t0: std::time::Instant,
    ) -> Result<bool> {
        ensure!(!self.slot_prefix_snaps.is_empty(), "batched prefix snapshots are disabled");
        let n_saved = c.u64()? as usize;
        ensure!(n_saved >= 1 && n_saved <= self.slot_prefix_snaps.len(), "{n_saved} slots");
        let n_attn = self.cfg.n_attn() as usize;
        struct ParsedSlot<'a> {
            slot: usize,
            tokens: Vec<u32>,
            gdn: &'a [u8],
            conv: &'a [u8],
            layers: Vec<&'a [u8]>,
        }
        let mut parsed = Vec::with_capacity(n_saved);
        let mut seen = vec![false; self.slot_prefix_snaps.len()];
        for _ in 0..n_saved {
            let slot = c.u64()? as usize;
            let len = c.u64()? as usize;
            ensure!(slot < self.slot_prefix_snaps.len() && !seen[slot], "invalid or duplicate slot {slot}");
            seen[slot] = true;
            ensure!(
                len >= Q35_BATCH_PREFIX_MIN && len <= self.ctx as usize,
                "slot {slot} holds {len} tokens (ctx {})",
                self.ctx
            );
            let tokens = c.tokens(len)?;
            let gdn = c.bytes(self.gdn_state_bytes)?;
            let conv = c.bytes(self.gdn_conv_bytes)?;
            let mut layers = Vec::with_capacity(n_attn);
            for _ in 0..n_attn {
                layers.push(c.bytes(len * self.kv_row_bytes)?);
            }
            parsed.push(ParsedSlot { slot, tokens, gdn, conv, layers });
        }
        ensure!(c.pos == c.b.len(), "{} trailing bytes", c.b.len() - c.pos);

        let kv_reg = self.ms_kv_stride as u64 * self.kv_row_bytes as u64;
        let layer_bytes = self.ctx as u64 * self.kv_row_bytes as u64;
        let mut total_toks = 0usize;
        for ps in parsed {
            let snap = &self.slot_prefix_snaps[ps.slot];
            gpu.write_buf_at(&self.keep[snap.i_gdn_state], 0, ps.gdn)?;
            gpu.write_buf_at(&self.keep[snap.i_gdn_conv], 0, ps.conv)?;
            let reg_base = (ps.slot + 1) as u64 * kv_reg;
            for (l, data) in ps.layers.iter().enumerate() {
                gpu.write_buf_at(&self.keep[self.i_kv_cache], reg_base + l as u64 * layer_bytes, data)?;
            }
            total_toks += ps.tokens.len();
            self.slot_prefix_snaps[ps.slot].tokens = ps.tokens;
        }
        eprintln!(
            "Qwen35: restored batched kv snapshot {} ({n_saved} slots, {total_toks} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            file_bytes as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    pub fn reusable_prefix_len(&self, prompt: &[u32], with_mtp: bool) -> usize {
        self.history_cache
            .find_best(
                prompt,
                prompt.len(),
                with_mtp && self.has_mtp,
                self.has_dflash(),
                false,
                true,
            )
            .map_or(0, |(_, _, l)| l)
    }

    pub fn restore_prefix_or_reset(&mut self, gpu: &Gpu, prompt: &[u32], with_mtp: bool) -> Result<usize> {
        self.restore_prefix_or_reset_inner(gpu, prompt, with_mtp, prompt.len(), false, false, false)
    }

    /// Restore cached prefix for chat generation, allowing exact-prompt hits (`hit == prompt.len()`)
    /// whenever the anchor saved `(i_h, i_h_norm)` so `prefill_head` runs in `~2 ms` with 0 trunk layers!
    pub fn restore_prefix_for_chat(&mut self, gpu: &Gpu, prompt: &[u32], with_mtp: bool) -> Result<usize> {
        self.restore_prefix_or_reset_inner(gpu, prompt, with_mtp, prompt.len(), true, false, false)
    }

    fn restore_prefix_or_reset_ex(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        with_mtp: bool,
        limit: usize,
        allow_exact_state_only: bool,
    ) -> Result<usize> {
        self.restore_prefix_or_reset_inner(gpu, prompt, with_mtp, limit, false, allow_exact_state_only, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_prefix_or_reset_inner(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        with_mtp: bool,
        limit: usize,
        allow_exact_h_end: bool,
        allow_exact_state_only: bool,
        need_df: bool,
    ) -> Result<usize> {
        let need_mtp = with_mtp && self.has_mtp;
        let best = self.history_cache.find_best(
            prompt,
            limit,
            need_mtp,
            need_df,
            allow_exact_state_only,
            allow_exact_h_end,
        );
        self.last_prefix_report = prefix_cache::build_simple_report(
            prompt,
            best.map_or(0, |(_, _, l)| l),
            self.history_cache.banks.iter().map(|b| b.tokens.as_slice()),
            false,
            false,
            false,
        );
        let Some((bi, ai, l)) = best else {
            self.clear_live_state(gpu)?;
            self.gpu_kv_tokens.clear();
            self.gpu_mtp_kv_tokens.clear();
            if let Some(ref mut df) = self.dflash {
                df.injected.clear();
            }
            let _ = self.select_or_create_cold_bank();
            self.last_prefix_hit = 0;
            return Ok(0);
        };

        let live_kv_ok = self.active_bank == Some(bi)
            && self.gpu_kv_tokens.len() >= l
            && self.gpu_kv_tokens[..l] == prompt[..l]
            && (!need_mtp || (self.gpu_mtp_kv_tokens.len() >= l && self.gpu_mtp_kv_tokens[..l] == prompt[..l]));
        let live_df_ok = !need_df
            || self
                .dflash
                .as_ref()
                .is_some_and(|d| d.injected.len() >= l && d.injected[..l] == prompt[..l]);

        let e_bytes = (self.cfg.n_embd as usize * 4) as u64;
        let n_attn = self.cfg.n_attn() as usize;
        {
            let bank = &self.history_cache.banks[bi];
            let anchor = &bank.anchors[ai];
            let mut items = Vec::with_capacity(5 + self.total_kv_layers + bank.df_kv_bufs.len() * 2);
            items.push(Item::Copy(&anchor.gdn_state, 0, &self.keep[self.i_gdn_state], 0, self.gdn_state_bytes as u64));
            items.push(Item::Copy(&anchor.gdn_conv, 0, &self.keep[self.i_gdn_conv], 0, self.gdn_conv_bytes as u64));
            if need_mtp && anchor.has_mtp_h {
                items.push(Item::Copy(&anchor.mtp_h, 0, &self.keep[self.i_mtp_h_in], 0, e_bytes));
            }
            if anchor.has_h_end {
                items.push(Item::Copy(&anchor.h_end, 0, &self.keep[self.i_h], 0, e_bytes));
                items.push(Item::Copy(&anchor.h_end, e_bytes, &self.keep[self.i_h_norm], 0, e_bytes));
            }
            if !live_kv_ok && l > 0 {
                let kv_src = bank.kv_bank.as_ref().unwrap();
                let cp_len = (l * self.kv_row_bytes) as u64;
                let layers_to_copy = if need_mtp { self.total_kv_layers } else { n_attn };
                for lay in 0..layers_to_copy {
                    let s_off = (lay * bank.cap_rows * self.kv_row_bytes) as u64;
                    let d_off = (lay * self.ctx as usize * self.kv_row_bytes) as u64;
                    items.push(Item::Copy(kv_src, s_off, &self.keep[self.i_kv_cache], d_off, cp_len));
                }
            }
            if need_df && !live_df_ok && l > 0 {
                if let Some(ref df) = self.dflash {
                    let df_row_b = df.runner.kv_row_bytes();
                    let cp_df = (l * df_row_b) as u64;
                    for ((dk, dv), (bk, bv)) in df.runner.kv_bufs().into_iter().zip(&bank.df_kv_bufs) {
                        items.push(Item::Copy(bk, 0, dk, 0, cp_df));
                        items.push(Item::Copy(bv, 0, dv, 0, cp_df));
                    }
                }
            }
            gpu.run_items(&items, 1)?;
        }

        self.history_cache.tick += 1;
        let t = self.history_cache.tick;
        self.history_cache.banks[bi].last_used_tick = t;
        self.history_cache.banks[bi].anchors[ai].last_used_tick = t;
        self.active_bank = Some(bi);
        self.live_slot = 0;
        self.mrope_delta.set(0);
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.gpu_kv_tokens.clear();
        self.gpu_kv_tokens.extend_from_slice(&prompt[..l]);
        if need_mtp {
            self.gpu_mtp_kv_tokens.clear();
            self.gpu_mtp_kv_tokens.extend_from_slice(&prompt[..l]);
        } else {
            self.gpu_mtp_kv_tokens.clear();
        }
        if let Some(ref mut df) = self.dflash {
            if need_df {
                df.injected.clear();
                df.injected.extend_from_slice(&prompt[..l]);
            } else if df.injected.len() > l {
                df.injected.truncate(l);
            }
        }
        self.last_prefix_hit = l;
        Ok(l)
    }

    fn embed_token(&self, tok: u32, out: &mut [f32]) {
        let off = tok as usize * self.emb_row_bytes;
        let eb = self.emb_bytes.as_bytes();
        dequant_row(self.emb_canon, &eb[off..off + self.emb_row_bytes], out);
        if self.emb_scale != 1.0 {
            for v in out.iter_mut() { *v *= self.emb_scale; }
        }
    }

    fn embed_tokens_into_buf(&self, gpu: &Gpu, dst_buf: &Buf, tokens: &[u32]) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let eb = self.emb_bytes.as_bytes();
        let (canon, rb, esc) = (self.emb_canon, self.emb_row_bytes, self.emb_scale);
        let byte_len = tokens.len() * e * std::mem::size_of::<f32>();
        gpu.write_buf_with(dst_buf, 0, byte_len, |dst_bytes| {
            let dst_f32: &mut [f32] = bytemuck::cast_slice_mut(dst_bytes);
            if tokens.len() >= 128 {
                let n_workers = 4usize.min(tokens.len().div_ceil(64)).max(1);
                let rows_per = tokens.len().div_ceil(n_workers);
                std::thread::scope(|s| {
                    for (tok_ch, out_ch) in tokens.chunks(rows_per).zip(dst_f32.chunks_mut(rows_per * e)) {
                        s.spawn(move || {
                            for (mi, &tok) in tok_ch.iter().enumerate() {
                                let off = tok as usize * rb;
                                let row = &mut out_ch[mi * e..(mi + 1) * e]; dequant_row(canon, &eb[off..off + rb], row); if esc != 1.0 { for v in row.iter_mut() { *v *= esc; } }
                            }
                        });
                    }
                });
            } else {
                for (mi, &tok) in tokens.iter().enumerate() {
                    let off = tok as usize * rb;
                    let row = &mut dst_f32[mi * e..(mi + 1) * e]; dequant_row(canon, &eb[off..off + rb], row); if esc != 1.0 { for v in row.iter_mut() { *v *= esc; } }
                }
            }
        })
    }

    fn write_inputs_m(&self, gpu: &Gpu, tokens: &[u32], pos0: u32) -> Result<()> {
        self.write_inputs_m_flags(gpu, tokens, pos0, 0)
    }

    fn write_inputs_m_flags(&self, gpu: &Gpu, tokens: &[u32], pos0: u32, rmode: u32) -> Result<()> {
        self.embed_tokens_into_buf(gpu, &self.keep[self.i_h], tokens)?;
        let delta = self.mrope_delta.get();
        let frame = if delta != 0 {
            let rpos = (pos0 as i32 - delta).max(0) as u32;
            [pos0, self.live_slot as u32, self.n_state_slots as u32, 0x8000_0000u32, 1u32, rpos, rmode, 0u32]
        } else {
            [pos0, self.live_slot as u32, self.n_state_slots as u32, 0u32, 0u32, 0u32, rmode, 0u32]
        };
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        Ok(())
    }

    fn commit_ssm_state(&mut self, gpu: &Gpu, n_kept: usize) -> Result<()> {
        if let Some(ref mut streamer) = self.moe_streamer {
            streamer.commit_verified_tokens(n_kept);
        }
        if self.replay_ssm {
            let rmode = 0x5000_0000u32 | (n_kept as u32);
            let frame = [0u32, self.live_slot as u32, self.n_state_slots as u32, 0u32, 0u32, 0u32, rmode, 0u32];
            gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
            let _ = gpu.submit_recorded(self.cmd_replay_ssm.as_ref().unwrap())?;
        } else {
            self.live_slot = (self.live_slot + n_kept) % self.n_state_slots;
        }
        Ok(())
    }

    pub fn step(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, f64)> {
        if pos >= self.ctx {
            bail!("pos {pos} exceeds ctx {}", self.ctx);
        }
        self.write_inputs_m(gpu, &[tok], pos)?;
        let secs = if self.moe_streamer.is_some() {
            self.submit_streamed_trunk(gpu, 1)?
        } else {
            gpu.submit_recorded(&self.cmd_m1)?
        };
        let mut out_tok = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out_tok))?;
        self.commit_token(tok, pos);
        Ok((out_tok[0], secs))
    }

    fn step_sample(&mut self, gpu: &Gpu, tok: u32, pos: u32, logits: &mut [f32]) -> Result<()> {
        let Some(cmd) = &self.cmd_sample else {
            self.step(gpu, tok, pos)?;
            return self.read_full_logits(gpu, logits);
        };
        anyhow::ensure!(pos < self.ctx, "pos {pos} exceeds ctx {}", self.ctx);
        self.write_inputs_m(gpu, &[tok], pos)?;
        gpu.submit_recorded(cmd)?;
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(logits))?;
        self.commit_token(tok, pos);
        Ok(())
    }

    fn commit_token(&mut self, tok: u32, pos: u32) {
        if self.tok_hist.len() <= pos as usize {
            self.tok_hist.resize(pos as usize + 1, 0);
        }
        self.tok_hist[pos as usize] = tok;
        self.record_kv_written(pos as usize, &[tok], false);
    }

    fn read_full_logits(&self, gpu: &Gpu, dst: &mut [f32]) -> Result<()> {
        if let Some(ref cmd) = self.cmd_lm_full_m1 {
            let _ = gpu.submit_recorded(cmd)?;
        }
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(dst))
    }

    pub fn step_logits(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, Vec<f32>, f64)> {
        let (arg, secs) = self.step(gpu, tok, pos)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        self.read_full_logits(gpu, &mut logits)?;
        Ok((arg, logits, secs))
    }

    fn prefill_head(&self, gpu: &Gpu, logits: bool) -> Result<(u32, f64)> {
        if let Some(cmd) = self.cmd_out_logits_prep.as_ref().filter(|_| logits) {
            return Ok((0, gpu.submit_recorded(cmd)?));
        }
        let secs = gpu.submit_recorded(&self.cmd_out_head)?;
        let mut pred = [0u32];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
        Ok((pred[0], secs))
    }

    pub fn prefill_fast(&mut self, gpu: &Gpu, tokens: &[u32], with_mtp: bool, logits: bool) -> Result<(u32, f64)> {
        self.prefill_fast_ex(gpu, tokens, with_mtp, true, logits)
    }

    fn prefill_fast_ex(&mut self, gpu: &Gpu, tokens: &[u32], with_mtp: bool, run_out_head: bool, logits: bool) -> Result<(u32, f64)> {
        let e = self.cfg.n_embd as usize;
        let mut pos = self.tok_hist.len();
        if pos + tokens.len() > self.ctx as usize {
            bail!("prompt length {} exceeds ctx {}", pos + tokens.len(), self.ctx);
        }
        let think_split = self.think_tok_id.and_then(|tid| {
            let tail_lo = tokens.len().saturating_sub(8);
            tokens[tail_lo..]
                .iter()
                .position(|&t| t == tid)
                .map(|rel| tail_lo + rel)
                .filter(|&sp| sp > 0 && sp < tokens.len())
        });
        let pos0 = pos;
        let total_len = pos0 + tokens.len();
        let mut targets = self
            .prompt_hints
            .plan_prefill_anchors(total_len, pos0, 1, Q35_BANK_GROW_STRIDE, 0);
        if let Some(sp_abs) = self
            .prompt_hints
            .pre_gen_end
            .or_else(|| think_split.map(|sp| pos0 + sp))
        {
            if sp_abs > pos0 && sp_abs < total_len && !targets.iter().any(|&(p, _)| p == sp_abs) {
                targets.push((sp_abs, prefix_cache::AnchorKind::PromptEnd));
                targets.sort_unstable_by_key(|&(p, _)| p);
            }
        }
        let mut next_target_idx = 0usize;
        let chunk_cap = self.prefill.as_ref().unwrap().chunk_cap();
        let mut off = 0usize;
        let mut total_secs = 0.0;
        while off < tokens.len() {
            cancel::check()?;
            let mut chunk_end = (off + chunk_cap).min(tokens.len());
            if let Some(&(tp_abs, _)) = targets.get(next_target_idx) {
                let sp_rel = tp_abs.saturating_sub(pos0);
                if off < sp_rel && chunk_end > sp_rel {
                    chunk_end = sp_rel;
                }
            }
            let chunk_n = chunk_end - off;
            let slice = &tokens[off..chunk_end];
            {
                let pf = self.prefill.as_ref().unwrap();
                self.embed_tokens_into_buf(gpu, pf.buf(pf.i_pf_h), slice)?;
                if with_mtp && self.has_mtp {
                    let byte_len = chunk_n * e * std::mem::size_of::<f32>();
                    let src_h = pf.buf(pf.i_pf_h);
                    let dst_tok = pf.buf(pf.i_pf_tok_emb);
                    gpu.write_buf_with(dst_tok, 0, byte_len, |dst| {
                        gpu.read_buf_at(src_h, 0, dst).expect("copy pf_h -> pf_tok_emb");
                    })?;
                }
                let frame = [pos as u32, self.live_slot as u32, self.n_state_slots as u32, chunk_n as u32, 0, 0, 0, 0];
                gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
                total_secs += pf.run_chunk_stream(gpu, &self.keep, self.moe_streamer.as_mut(), pos, chunk_n, with_mtp && self.has_mtp)?;
            }
            self.tok_hist.extend_from_slice(slice);
            self.record_kv_written(pos, slice, with_mtp && self.has_mtp);
            pos += chunk_n;
            off = chunk_end;
            let mut hit_target = false;
            while let Some(&(tp_abs, _)) = targets.get(next_target_idx) {
                if pos >= tp_abs {
                    if pos < total_len && pos == tp_abs {
                        hit_target = true;
                    }
                    next_target_idx += 1;
                } else {
                    break;
                }
            }
            let rem_tail = tokens.len() - off;
            if rem_tail > 0
                && (hit_target
                    || Some(off) == think_split
                    || pos % Q35_BANK_GROW_STRIDE == 0
                    || (use_qsa_wave32(gpu) && (64..64 + chunk_cap).contains(&rem_tail)))
            {
                self.save_prefix_ckpt_ex(gpu, with_mtp, false)?;
            }
        }
        if !run_out_head {
            return Ok((0, total_secs));
        }
        let (pred, secs) = self.prefill_head(gpu, logits)?;
        Ok((pred, total_secs + secs))
    }

    pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32]) -> Result<usize> {
        if prefix.len() < 16 {
            return Ok(0);
        }
        let hit = self.restore_prefix_or_reset_ex(gpu, prefix, false, prefix.len(), true)?;
        let suffix = &prefix[hit..];
        if !suffix.is_empty() {
            let pos0 = self.tok_hist.len() as u32;
            if self.prefill.is_some() && suffix.len() >= 8 {
                let _ = self.prefill_fast_ex(gpu, suffix, false, false, false)?;
            } else {
                for (i, &tok) in suffix.iter().enumerate() {
                    let _ = self.step(gpu, tok, pos0 + i as u32)?;
                }
            }
            let _ = self.save_prefix_ckpt(gpu, false);
        }
        Ok(hit)
    }

    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        let hit = self.restore_prefix_for_chat(gpu, ids, false)?;
        let suffix = &ids[hit..];
        if suffix.is_empty() {
            let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
            let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
            gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
            return Ok((logits, hit));
        }
        let pos0 = self.tok_hist.len() as u32;
        if self.prefill.is_some() && suffix.len() >= 8 {
            let _ = self.prefill_fast_ex(gpu, suffix, false, false, false)?;
            let _ = self.save_prefix_ckpt_ex(gpu, false, true);
            let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
        } else if !suffix.is_empty() {
            for (i, &tok) in suffix.iter().enumerate() {
                let _ = self.step(gpu, tok, pos0 + i as u32)?;
            }
            let _ = self.save_prefix_ckpt_ex(gpu, false, false);
        }
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        if self.prefill.is_some() && suffix.len() >= 8 {
            gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
        } else {
            self.read_full_logits(gpu, &mut logits)?;
        }
        Ok((logits, hit))
    }

    /// Evaluate multiple independent `suffixes` sharing a common `prefix` in segmented read-only
    /// prefill passes (`Q` questions share `prefix` state without mutating GDN/conv/prefix KV).
    pub fn eval_logits_batch(
        &mut self,
        gpu: &Gpu,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if suffixes.iter().any(|s| s.is_empty()) {
            bail!("empty suffix in eval_logits_batch");
        }
        let pos0 = prefix.len();
        if pos0 >= self.ctx as usize || suffixes.iter().any(|s| pos0 + s.len() > self.ctx as usize) {
            bail!("prompt exceeds ctx {}", self.ctx);
        }
        if self.prefill.is_none() || suffixes.len() <= 1 || prefix.is_empty() {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_cached = 0usize;
            for suf in suffixes {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let (logits, hit) = self.eval_logits(gpu, &full)?;
                total_cached += hit;
                out.push(logits);
            }
            return Ok((out, total_cached));
        }

        let ensure_prefix_live = |this: &mut Self| -> Result<()> {
            if this.live_slot != 0
                || this.tok_hist.as_slice() != prefix
                || this.gpu_kv_tokens.as_slice() != prefix
                || this.mrope_delta.get() != 0
            {
                if prefix.len() >= 16 {
                    let _ = this.prime_prefix(gpu, prefix)?;
                } else {
                    let hit = this.restore_prefix_or_reset_ex(gpu, prefix, false, prefix.len(), true)?;
                    let tail = &prefix[hit..];
                    if !tail.is_empty() {
                        let p0 = this.tok_hist.len() as u32;
                        if tail.len() >= 8 {
                            let _ = this.prefill_fast_ex(gpu, tail, false, false, false)?;
                        } else {
                            for (i, &tok) in tail.iter().enumerate() {
                                let _ = this.step(gpu, tok, p0 + i as u32)?;
                            }
                        }
                    }
                }
            }
            if this.tok_hist.as_slice() != prefix {
                bail!(
                    "prefix state mismatch after prime_prefix (got {} vs {})",
                    this.tok_hist.len(),
                    prefix.len()
                );
            }
            Ok(())
        };
        ensure_prefix_live(self)?;

        let (chunk_cap, n_cap, seg_table_off) = {
            let pf = self.prefill.as_ref().unwrap();
            (pf.chunk_cap(), pf.n_cap(), pf.seg_table_off())
        };
        // Keep segmented sub-batches <= 511 so `bn_moe` stays at PF_MOE_BN_SMALL (matching single-question `eval_logits`).
        let eff_chunk_cap = chunk_cap.min(n_cap).min(511);
        let ctx_total = self.ctx as usize;
        let fits_alone = |len: usize| -> bool { len > 0 && len <= eff_chunk_cap && pos0 + len <= ctx_total };

        let e = self.cfg.n_embd as usize;
        let vocab = self.cfg.vocab_size as usize;
        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut total_cached = 0usize;
        let mut idx = 0usize;

        while idx < suffixes.len() {
            if !fits_alone(suffixes[idx].len()) {
                let mut full = Vec::with_capacity(pos0 + suffixes[idx].len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suffixes[idx]);
                let (logits, hit) = self.eval_logits(gpu, &full)?;
                results[idx] = Some(logits);
                total_cached += hit;
                idx += 1;
                continue;
            }

            let mut sub_indices: Vec<usize> = Vec::new();
            let mut sub_n = 0usize;
            let mut sub_max_len = 0usize;
            while idx < suffixes.len() && sub_indices.len() < PF_MAX_SEGS {
                let len_j = suffixes[idx].len();
                if len_j == 0 {
                    break;
                }
                let new_n = sub_n + len_j;
                if new_n > eff_chunk_cap || pos0 + new_n > ctx_total {
                    break;
                }
                sub_indices.push(idx);
                sub_n = new_n;
                sub_max_len = sub_max_len.max(len_j);
                idx += 1;
            }

            ensure_prefix_live(self)?;
            let q_sub = sub_indices.len();
            let mut embs = vec![0.0f32; sub_n * e];
            let mut frame_buf = vec![0u32; seg_table_off + q_sub * 4];
            frame_buf[0] = pos0 as u32;
            frame_buf[1] = self.live_slot as u32;
            frame_buf[2] = self.n_state_slots as u32;
            frame_buf[3] = (sub_n as u32) | 0x8000_0000 | 0x4000_0000 | 0x2000_0000;
            frame_buf[4] = 2;
            frame_buf[5] = q_sub as u32;
            frame_buf[6] = seg_table_off as u32;
            frame_buf[7] = 0;

            let mut cur_off = 0usize;
            let mut seg_ends = Vec::with_capacity(q_sub);
            for (qi, &orig_idx) in sub_indices.iter().enumerate() {
                let suf = suffixes[orig_idx];
                let seg_len = suf.len();
                let stab = seg_table_off + qi * 4;
                frame_buf[stab] = cur_off as u32;
                frame_buf[stab + 1] = seg_len as u32;
                frame_buf[stab + 2] = 0;
                frame_buf[stab + 3] = 0;
                for (local_j, &tok) in suf.iter().enumerate() {
                    let gtok = cur_off + local_j;
                    self.embed_token(tok, &mut embs[gtok * e..(gtok + 1) * e]);
                    let rp = (pos0 + local_j) as u32;
                    let mb = 8 + gtok * 3;
                    frame_buf[mb] = rp;
                    frame_buf[mb + 1] = rp;
                    frame_buf[mb + 2] = rp;
                }
                seg_ends.push(cur_off + seg_len - 1);
                cur_off += seg_len;
            }

            self.gpu_kv_tokens.truncate(pos0);
            self.gpu_mtp_kv_tokens.truncate(pos0);
            {
                let pf = self.prefill.as_ref().unwrap();
                gpu.write_buf(pf.buf(pf.i_pf_h), bytemuck::cast_slice(&embs))?;
                gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame_buf))?;
                let _ = pf.run_chunk_segmented_stream(gpu, &self.keep, self.moe_streamer.as_mut(), pos0, sub_n, q_sub, sub_max_len)?;
            }

            let e_bytes = (e * 4) as u64;
            for (qi, &orig_idx) in sub_indices.iter().enumerate() {
                let end_tok = seg_ends[qi];
                {
                    let pf = self.prefill.as_ref().unwrap();
                    gpu.run_items(
                        &[Item::Copy(
                            pf.buf(pf.i_pf_h),
                            end_tok as u64 * e_bytes,
                            &self.keep[self.i_h],
                            0,
                            e_bytes,
                        )],
                        1,
                    )?;
                }
                let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
                let mut logits = vec![0.0f32; vocab];
                gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
                results[orig_idx] = Some(logits);
                total_cached += pos0;
            }
        }

        results
            .into_iter()
            .enumerate()
            .map(|(i, v)| v.ok_or_else(|| anyhow::anyhow!("missing logits for segment {i}")))
            .collect::<Result<Vec<_>>>()
            .map(|out| (out, total_cached))
    }

    /// Attach optional OpenAI `"prediction"` tokens (`BurstEdit`) for the next generation call.
    pub fn set_prediction_tokens(&mut self, pred: Option<&[u32]>) {
        self.prediction_tokens = pred.filter(|p| !p.is_empty()).map(|p| p.to_vec());
    }

    /// Attach re-tokenized shadow views (JSON-escaped / diff-prefixed) for the next generation call.
    pub fn set_shadow_views(&mut self, views: Vec<Vec<u32>>) {
        self.shadow_views = views;
    }

    fn backup_ver_state(&self, gpu: &Gpu, with_mtp: bool) -> Result<()> {
        let gdn_off = (self.live_slot * self.gdn_state_bytes) as u64;
        let conv_off = (self.live_slot * self.gdn_conv_bytes) as u64;
        let mut items = vec![
            Item::Copy(&self.keep[self.i_gdn_state], gdn_off, &self.keep[self.i_ver_gdn_state], 0, self.gdn_state_bytes as u64),
            Item::Copy(&self.keep[self.i_gdn_conv], conv_off, &self.keep[self.i_ver_gdn_conv], 0, self.gdn_conv_bytes as u64),
        ];
        if with_mtp && self.has_mtp {
            items.push(Item::Copy(&self.keep[self.i_mtp_h_in], 0, &self.keep[self.i_ver_mtp_h], 0, (self.cfg.n_embd as usize * 4) as u64));
        }
        let _ = gpu.run_items(&items, 1)?;
        Ok(())
    }

    fn restore_ver_state(&self, gpu: &Gpu, with_mtp: bool) -> Result<()> {
        let gdn_off = (self.live_slot * self.gdn_state_bytes) as u64;
        let conv_off = (self.live_slot * self.gdn_conv_bytes) as u64;
        let mut items = vec![
            Item::Copy(&self.keep[self.i_ver_gdn_state], 0, &self.keep[self.i_gdn_state], gdn_off, self.gdn_state_bytes as u64),
            Item::Copy(&self.keep[self.i_ver_gdn_conv], 0, &self.keep[self.i_gdn_conv], conv_off, self.gdn_conv_bytes as u64),
        ];
        if with_mtp && self.has_mtp {
            items.push(Item::Copy(&self.keep[self.i_ver_mtp_h], 0, &self.keep[self.i_mtp_h_in], 0, (self.cfg.n_embd as usize * 4) as u64));
        }
        let _ = gpu.run_items(&items, 1)?;
        Ok(())
    }

    fn run_pf_slice(&mut self, gpu: &Gpu, toks: &[u32], pos: u32, with_mtp: bool) -> Result<()> {
        self.run_pf_rows(gpu, toks, pos, with_mtp, None)
    }

    fn run_pf_rows(&mut self, gpu: &Gpu, toks: &[u32], pos: u32, with_mtp: bool, tree: Option<WaveTree>) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let w = toks.len();
        let mut embs = vec![0.0f32; w * e];
        for (mi, &tok) in toks.iter().enumerate() {
            self.embed_token(tok, &mut embs[mi * e..(mi + 1) * e]);
        }
        let pf = self.prefill.as_ref().unwrap();
        gpu.write_buf(pf.buf(pf.i_pf_h), bytemuck::cast_slice(&embs))?;
        if with_mtp && self.has_mtp {
            gpu.write_buf(pf.buf(pf.i_pf_tok_emb), bytemuck::cast_slice(&embs))?;
        }
        let mut frame = [pos, self.live_slot as u32, self.n_state_slots as u32, w as u32, 0, 0, 0, 0];
        if let Some(WaveTree { fork, side }) = tree {
            anyhow::ensure!(!with_mtp && self.dflash.is_some() && fork > 0 && fork < side && side < w
                && w <= 16 && w - side <= side - fork && pos as usize + w <= self.ctx as usize, "invalid Weaver tree");
            // Frame-only metadata keeps the recorded graph reusable across forks.
            frame[3] |= 0x9000_0000 | (fork as u32) << 16 | (side as u32) << 8;
            frame[4] = 3;
        }
        gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
        let _ = pf.run_chunk_stream(gpu, &self.keep, self.moe_streamer.as_mut(), pos as usize, w, with_mtp && self.has_mtp)?;
        Ok(())
    }

    /// Verify in one batched prefill and at most ceil(W/4) LM head sweeps.
    /// Returns the number of accepted proposals and the next target token.
    fn verify_and_commit_burst(&mut self, gpu: &Gpu, burst: &mut [u32], pos: u32, with_mtp: bool,
        mut sampler: Option<&mut WaveSampler<'_>>, tree: Option<WaveTree>) -> Result<(usize, u32)> {
        let e = self.cfg.n_embd as usize;
        let row_bytes = (e * 4) as u64;
        let w = burst.len();
        let max_w = self.prefill.as_ref().map_or(16, |p| p.chunk_cap().min(128));
        anyhow::ensure!((1..=max_w).contains(&w) && (tree.is_none() || w <= 16), "invalid verification width {w}");

        // Fast `M in {2, 4, 8}` `ReplaySSM` verification on Apple Silicon Metal:
        // uses `DenseW::pipe_m` (`pipe_q4_mm_q8` / `pipe_q8_m_mma`) + 2-row deduplicated `ExpsW::pipe_m`
        // (`48..74 ms` vs `135 ms` `Qwen35Prefill`!) + `0.3 ms` `cmd_replay_ssm` commit!
        if self.replay_ssm
            && tree.is_none()
            && (2..=8).contains(&w)
            && !self.q6kp_active
            && (pos as usize + 8) <= self.ctx as usize
        {
            let b_m = if w <= 2 && self.cmd_m2.is_some() {
                2usize
            } else if w <= 4 && self.cmd_m4.is_some() {
                4usize
            } else {
                8usize
            };
            let mut padded = Vec::with_capacity(b_m);
            padded.extend_from_slice(burst);
            let pad_tok = *burst.last().unwrap();
            while padded.len() < b_m {
                padded.push(pad_tok);
            }
            let rmode = 0x2000_0000u32 | (w as u32);
            self.write_inputs_m_flags(gpu, &padded, pos, rmode)?;
            if self.moe_streamer.is_some() {
                let _ = self.submit_streamed_trunk(gpu, b_m)?;
            } else {
                let cmd = match b_m {
                    2 => self.cmd_m2.as_ref().unwrap(),
                    4 => self.cmd_m4.as_ref().unwrap(),
                    _ => self.cmd_m8.as_ref().unwrap(),
                };
                let _ = gpu.submit_recorded(cmd)?;
            }

            let mut am_all = [0u32; 8];
            if sampler.is_none() {
                gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut am_all[..b_m]))?;
            }
            let mut last = 0usize;
            let mut bonus = 0u32;
            for row in 0..w {
                let target = if let Some(s) = &mut sampler {
                    let offset = (row * s.logits.len() * 4) as u64;
                    gpu.read_buf_at(&self.keep[self.i_logits], offset, bytemuck::cast_slice_mut(&mut s.logits))?;
                    s.draw()
                } else {
                    am_all[row]
                };
                if ends_burst(target, burst.get(row + 1)) {
                    last = row;
                    bonus = target;
                    break;
                }
            }
            let commit_n = last + 1;
            self.commit_ssm_state(gpu, commit_n)?;

            if with_mtp && self.has_mtp {
                // Advance MTP KV across `burst[..commit_n]` using `i_h_norm[0..commit_n]`!
                let mut emb_tmp = vec![0.0f32; e];
                for (k, &tok) in burst[..commit_n].iter().enumerate() {
                    if k > 0 {
                        gpu.run_items(
                            &[Item::Copy(
                                &self.keep[self.i_h_norm],
                                (k - 1) as u64 * row_bytes,
                                &self.keep[self.i_mtp_h_in],
                                0,
                                row_bytes,
                            )],
                            1,
                        )?;
                    }
                    self.embed_token(tok, &mut emb_tmp);
                    gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb_tmp))?;
                    let mf = [pos + k as u32, 0, 1, 0, 0, 0, 0, 0];
                    gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf))?;
                    let _ = gpu.submit_recorded(self.cmd_mtp_kv_only.as_ref().unwrap())?;
                }
                gpu.run_items(
                    &[Item::Copy(
                        &self.keep[self.i_h_norm],
                        (commit_n - 1) as u64 * row_bytes,
                        &self.keep[self.i_mtp_h_in],
                        0,
                        row_bytes,
                    )],
                    1,
                )?;
            } else if let (Some((i_dtaps, tap_stride)), Some(pf)) = (self.i_dec_taps, self.prefill.as_ref()) {
                if let Some((pf_taps, _)) = pf.tap_buf_and_stride() {
                    gpu.run_items(
                        &[Item::Copy(
                            &self.keep[i_dtaps],
                            0,
                            pf_taps,
                            0,
                            (commit_n as u64) * tap_stride,
                        )],
                        1,
                    )?;
                }
            }

            self.tok_hist.truncate(pos as usize);
            self.tok_hist.extend_from_slice(&burst[..commit_n]);
            self.record_kv_written(pos as usize, &burst[..commit_n], with_mtp && self.has_mtp);
            return Ok((commit_n - 1, bonus));
        }

        if tree.is_none() { self.backup_ver_state(gpu, with_mtp)?; }
        self.run_pf_rows(gpu, burst, pos, with_mtp, tree)?;
        let mut end = tree.map_or(w, |t| t.side);
        let mut alternate = false;

        // A rejection makes every later LM sweep redundant. The target token
        // on the first mismatch (or final row) is already the bonus.
        let mut am4 = [0u32; 4];
        let greedy_cmd = self.cmd_ver_m4.as_ref().unwrap();
        // Non-planar heads already leave full FP32 logits in i_ver_logits.
        let cmd_v4 = if sampler.is_some() { self.cmd_ver_logits.as_ref().unwrap_or(greedy_cmd) } else { greedy_cmd };
        let mut c0 = 0usize;
        let (last, bonus) = 'verify: loop {
            let cnt = (w - c0).min(4);
            {
                let pf = self.prefill.as_ref().unwrap();
                let _ = gpu.run_items(
                    &[Item::Copy(pf.buf(pf.i_pf_h), c0 as u64 * row_bytes, &self.keep[self.i_ver_h4], 0, cnt as u64 * row_bytes)],
                    1,
                )?;
            }
            let _ = gpu.submit_recorded(cmd_v4)?;
            if sampler.is_none() {
                gpu.read_buf(&self.keep[self.i_ver_am4], bytemuck::cast_slice_mut(&mut am4))?;
            }
            let group = c0;
            for (row, &winner) in am4[..cnt].iter().enumerate() {
                if group + row < c0 { continue; } // skipped sibling in this sweep
                // A deterministic draft is a point mass. Drawing once from p
                // and accepting iff the draw matches d gives P(accept)=p(d)
                // and the exact conditional residual on rejection. Never draw
                // for unreachable rows or sample from the draft shortlist.
                let target = if let Some(s) = &mut sampler {
                    let offset = (row * s.logits.len() * 4) as u64;
                    gpu.read_buf_at(&self.keep[self.i_ver_logits], offset, bytemuck::cast_slice_mut(&mut s.logits))?;
                    s.draw()
                } else { winner };
                if let Some(t) = tree {
                    if c0 + 1 == t.fork && target == burst[t.side] {
                        alternate = true;
                        end = w;
                        c0 = t.side;
                        if c0 >= group + cnt { continue 'verify; }
                        continue;
                    }
                }
                if ends_burst(target, burst[..end].get(c0 + 1)) {
                    break 'verify (c0, target);
                }
                c0 += 1;
            }
        };
        let mut commit_n = last + 1;
        if let Some(t) = tree {
            let pf = self.prefill.as_ref().unwrap();
            if alternate {
                let count = commit_n - t.side;
                pf.compact_branch(gpu, &self.keep, pos, t.fork, t.side, count)?;
                burst.copy_within(t.side..commit_n, t.fork);
                commit_n = t.fork + count;
            }
            pf.replay_accepted(gpu, pos, self.live_slot, self.n_state_slots, commit_n)?;
            if std::env::var_os("LUNATIC_SPEC_PROFILE").is_some() {
                eprintln!("spec weaver fork={} side={} alternate={alternate} committed={commit_n}", t.fork, t.side);
            }
        } else if commit_n < w {
            // Only the accepted prefix may advance recurrent state.
            self.restore_ver_state(gpu, with_mtp)?;
            if self.prefill.as_ref().is_some_and(|p| p.has_fast_replay()) && !with_mtp && w <= 16 {
                let start = std::env::var_os("LUNATIC_SPEC_PROFILE").map(|_| std::time::Instant::now());
                self.prefill.as_ref().unwrap().replay_accepted(gpu, pos, self.live_slot, self.n_state_slots, commit_n)?;
                if let Some(start) = start {
                    eprintln!("spec dflash replay_us={}", start.elapsed().as_micros());
                }
            } else if commit_n >= 3 {
                self.run_pf_slice(gpu, &burst[..commit_n], pos, with_mtp)?;
            } else {
                let mut emb_tmp = vec![0.0f32; e];
                for (k, &tok) in burst[..commit_n].iter().enumerate() {
                    let cur_p = pos + k as u32;
                    if with_mtp && self.has_mtp {
                        self.embed_token(tok, &mut emb_tmp);
                        gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb_tmp))?;
                        let mf = [cur_p, 0, 1, 0, 0, 0, 0, 0];
                        gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf))?;
                        let _ = gpu.submit_recorded(self.cmd_mtp_kv_only.as_ref().unwrap())?;
                    }
                    let _ = self.step(gpu, tok, cur_p)?;
                    if with_mtp && self.has_mtp {
                        let _ = gpu.run_items(&[Item::Copy(&self.keep[self.i_h_norm], 0, &self.keep[self.i_mtp_h_in], 0, row_bytes)], 1)?;
                    }
                }
            }
        }
        self.tok_hist.truncate(pos as usize);
        self.tok_hist.extend_from_slice(&burst[..commit_n]);
        self.record_kv_written(pos as usize, &burst[..commit_n], with_mtp && self.has_mtp);
        Ok((commit_n - 1, bonus))
    }

    pub fn generate_stream(
        &mut self,
        gpu: &Gpu,
        suffix: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        if max_new == 0 || (suffix.is_empty() && self.tok_hist.is_empty()) {
            return Ok(0);
        }
        let greedy = sample.map(|(sc, _)| sc.is_greedy_plain()).unwrap_or(true);
        let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.vocab_size as usize);
        let mut logits_buf = if !greedy { vec![0.0f32; self.cfg.vocab_size as usize] } else { Vec::new() };
        let pos0 = self.tok_hist.len() as u32;
        let prefilled_fast = self.prefill.is_some() && suffix.len() >= 8;
        let mut next_tok = if suffix.is_empty() {
            self.prefill_head(gpu, !greedy)?.0
        } else if prefilled_fast {
            let (p, _) = self.prefill_fast(gpu, suffix, false, !greedy)?;
            p
        } else {
            let mut p = 0u32;
            for (i, &tok) in suffix.iter().enumerate() {
                let (arg, _) = self.step(gpu, tok, pos0 + i as u32)?;
                p = arg;
            }
            p
        };
        if !suffix.is_empty() {
            let _ = self.save_prefix_ckpt_ex(gpu, false, prefilled_fast);
        }
        if !greedy {
            let (sc, _) = sample.unwrap();
            self.read_full_logits(gpu, &mut logits_buf)?;
            next_tok = sample_penalized(&logits_buf, sc, rng.as_mut().unwrap(), &presence);
        }

        let prompt_end = self.tok_hist.len();
        let mut pos = prompt_end as u32;
        let mut emitted = 1usize;
        presence.record(next_tok);
        if !sink(next_tok) || emitted >= max_new || pos >= self.ctx {
            return Ok(emitted);
        }

        let pred_tokens = self.prediction_tokens.take();
        let shadow_views = std::mem::take(&mut self.shadow_views);
        let can_burst = !has_pp
            && self.prefill.is_some()
            && self.cmd_ver_m4.is_some()
            && (greedy || cfg!(target_os = "macos") || use_qsa_wave32(gpu));
        if can_burst {
            self.governor.reset_for_request();
            let mut drafter = ShadowBurstDrafter::new(&self.tok_hist, pred_tokens.as_deref(), &shadow_views);
            let mut sampler = sample.filter(|(cfg, _)| cfg.temp > 0.0).map(|(cfg, _)| WaveSampler {
                cfg,
                rng: rng.take().unwrap(),
                logits: std::mem::take(&mut logits_buf),
            });
            let pf_chunk_cap = self.prefill.as_ref().map_or(16, |p| p.chunk_cap());
            let mut burst_full_streak = 0usize;
            let mut wide_strikes = 0usize;

            let min_prompt_mlen = if prompt_end >= 128 { 5 } else { 8 };
            while emitted < max_new && pos + 1 < self.ctx {
                let rem_new = max_new - emitted;
                let rem_ctx = (self.ctx - pos) as usize;
                let max_d_cap = rem_new.saturating_sub(1).min(rem_ctx.saturating_sub(1));
                let can_wide = cfg!(target_os = "macos")
                    && self.moe_streamer.is_none()
                    && wide_strikes < 3
                    && burst_full_streak >= 2
                    && max_d_cap >= 63
                    && pf_chunk_cap >= 64;
                let narrow_lim = if let Some(ref st) = self.moe_streamer {
                    if st.model_residency_ratio() < 0.68 { 7 } else { 15 }
                } else if self.replay_ssm {
                    7
                } else {
                    15
                };
                let max_d = if can_wide { 63 } else { max_d_cap.min(narrow_lim) };
                let prop = if max_d >= 2 {
                    drafter.propose(next_tok, max_d).filter(|bp| {
                        self.governor.allow_spec(bp)
                            && (bp.from_prediction
                                || bp.locked_cursor
                                || (bp.from_prompt && bp.match_len >= min_prompt_mlen && bp.tokens.len() >= 3)
                                || (bp.match_len >= 12 && bp.consistency >= 0.85))
                    })
                } else {
                    None
                };

                if let Some(bp) = prop {
                    let t_step = std::time::Instant::now();
                    let d = if can_wide && (bp.locked_cursor || bp.from_prediction) && bp.tokens.len() >= 63 {
                        63
                    } else {
                        bp.tokens.len().min(max_d_cap.min(narrow_lim))
                    };
                    let mut burst = Vec::with_capacity(1 + d);
                    burst.push(next_tok);
                    burst.extend_from_slice(&bp.tokens[..d]);
                    let (n_acc, bonus) = self.verify_and_commit_burst(gpu, &mut burst, pos, false, sampler.as_mut(), None)?;
                    let commit_n = n_acc + 1;
                    self.governor.record_spec_step(t_step.elapsed().as_secs_f64() * 1e3, commit_n);
                    if n_acc == d && d >= 6 {
                        burst_full_streak = burst_full_streak.saturating_add(1);
                    } else {
                        if d > 15 && n_acc < d {
                            wide_strikes += 1;
                        }
                        burst_full_streak = 0;
                    }
                    drafter.record_outcome(&bp, n_acc, bonus);
                    drafter.push_committed(&burst[..commit_n]);
                    let mut stopped = false;
                    for &t in &burst[1..commit_n] {
                        emitted += 1;
                        if !sink(t) || emitted >= max_new {
                            stopped = true;
                            break;
                        }
                    }
                    pos += commit_n as u32;
                    if stopped {
                        break;
                    }
                    emitted += 1;
                    next_tok = bonus;
                    if !sink(next_tok) || emitted >= max_new {
                        break;
                    }
                } else {
                    burst_full_streak = 0;
                    let t_m1 = std::time::Instant::now();
                    let cur_tok = next_tok;
                    next_tok = if let Some(s) = &mut sampler {
                        self.step_sample(gpu, cur_tok, pos, &mut s.logits)?;
                        s.draw()
                    } else {
                        self.step(gpu, cur_tok, pos)?.0
                    };
                    self.governor.record_plain_step(t_m1.elapsed().as_secs_f64() * 1e3);
                    drafter.push_committed(&[cur_tok]);
                    pos += 1;
                    emitted += 1;
                    if !sink(next_tok) || emitted >= max_new {
                        break;
                    }
                }
            }
            if self.tok_hist.len() > prompt_end {
                let _ = self.save_prefix_ckpt_ex(gpu, false, false);
            }
            return Ok(emitted);
        }

        while emitted < max_new && pos < self.ctx {
            next_tok = if greedy {
                self.step(gpu, next_tok, pos)?.0
            } else {
                let (sc, _) = sample.unwrap();
                self.step_sample(gpu, next_tok, pos, &mut logits_buf)?;
                sample_penalized(&logits_buf, sc, rng.as_mut().unwrap(), &presence)
            };
            pos += 1;
            emitted += 1;
            presence.record(next_tok);
            if !sink(next_tok) || emitted >= max_new {
                break;
            }
        }
        if self.tok_hist.len() > prompt_end {
            let _ = self.save_prefix_ckpt_ex(gpu, false, false);
        }
        Ok(emitted)
    }

    /// Greedy streaming generation with native 1-layer MTP (`n_draft = 1`, `M = 2` verification,
    /// zero-copy circular GDN state rollback) + `ShadowBurstDrafter` wide bursts (`W = 5..=64`).
    pub fn generate_stream_mtp(
        &mut self,
        gpu: &Gpu,
        suffix: &[u32],
        max_new: usize,
        _n_draft: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        if !self.has_mtp || self.cmd_m2.is_none() || self.cmd_mtp_draft.is_none() {
            return self.generate_stream(gpu, suffix, max_new, None, sink);
        }
        if max_new == 0 || (suffix.is_empty() && self.tok_hist.is_empty()) {
            return Ok(0);
        }
        let e = self.cfg.n_embd as usize;
        let e_bytes = (e * 4) as u64;
        let pos0 = self.tok_hist.len() as u32;
        let prefilled_fast = self.prefill.is_some() && suffix.len() >= 8;
        let mut next_tok = if suffix.is_empty() {
            self.prefill_head(gpu, false)?.0
        } else if prefilled_fast {
            let (p, _) = self.prefill_fast(gpu, suffix, true, false)?;
            p
        } else {
            let mut p = 0u32;
            for (i, &tok) in suffix.iter().enumerate() {
                let cur_pos = pos0 + i as u32;
                let mut emb = vec![0.0f32; e];
                self.embed_token(tok, &mut emb);
                gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb))?;
                let mf = [cur_pos, 0, 1, 0, 0, 0, 0, 0];
                gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf))?;
                let _ = gpu.submit_recorded(self.cmd_mtp_kv_only.as_ref().unwrap())?;
                let (arg, _) = self.step(gpu, tok, cur_pos)?;
                gpu.run_items(&[Item::Copy(&self.keep[self.i_h_norm], 0, &self.keep[self.i_mtp_h_in], 0, e_bytes)], 1)?;
                p = arg;
            }
            self.gpu_mtp_kv_tokens = self.tok_hist.clone();
            p
        };
        if !suffix.is_empty() {
            let _ = self.save_prefix_ckpt_ex(gpu, true, prefilled_fast);
        }

        let prompt_end = self.tok_hist.len();
        let mut pos = prompt_end as u32;
        let mut emitted = 1usize;
        if !sink(next_tok) || emitted >= max_new || pos + 1 >= self.ctx {
            return Ok(emitted);
        }

        let mut emb_tmp = vec![0.0f32; e];
        let pred_tokens = self.prediction_tokens.take();
        let shadow_views = std::mem::take(&mut self.shadow_views);
        let mut drafter = if self.prefill.is_some() && self.cmd_ver_m4.is_some() {
            Some(ShadowBurstDrafter::new(&self.tok_hist, pred_tokens.as_deref(), &shadow_views))
        } else {
            None
        };
        let pf_chunk_cap = self.prefill.as_ref().map_or(16, |p| p.chunk_cap());
        let mut burst_full_streak = 0usize;
        let mut wide_strikes = 0usize;

        let profile = std::env::var_os("LUNATIC_SPEC_PROFILE").is_some();
        let min_prompt_mlen = if prompt_end >= 128 { 5 } else { 8 };
        while emitted < max_new && pos + 1 < self.ctx {
            // 0. If ShadowBurstDrafter has a high-confidence prompt/prediction burst (`W = 4..=64`),
            //    verify via `cmd_m4 / cmd_m8` (`ReplaySSM`, `48..74 ms`) or wide `W = 64` prefill!
            if let Some(ref mut dr) = drafter {
                let rem_new = max_new - emitted;
                let rem_ctx = (self.ctx - pos) as usize;
                let max_d_cap = rem_new.saturating_sub(1).min(rem_ctx.saturating_sub(1));
                let can_wide = cfg!(target_os = "macos")
                    && self.moe_streamer.is_none()
                    && wide_strikes < 3
                    && burst_full_streak >= 2
                    && max_d_cap >= 63
                    && pf_chunk_cap >= 64;
                let narrow_lim = if let Some(ref st) = self.moe_streamer {
                    if st.model_residency_ratio() < 0.68 { 7 } else { 15 }
                } else if self.replay_ssm {
                    7
                } else {
                    15
                };
                let max_d = if can_wide { 63 } else { max_d_cap.min(narrow_lim) };
                let prop = if max_d >= 3 {
                    dr.propose(next_tok, max_d).filter(|bp| {
                        bp.from_prediction
                            || bp.locked_cursor
                            || (bp.from_prompt && bp.match_len >= min_prompt_mlen && bp.tokens.len() >= 3)
                    })
                } else {
                    None
                };
                if let Some(bp) = prop {
                    let d = if can_wide && (bp.locked_cursor || bp.from_prediction) && bp.tokens.len() >= 63 {
                        63
                    } else {
                        bp.tokens.len().min(max_d_cap.min(narrow_lim))
                    };
                    let mut burst = Vec::with_capacity(1 + d);
                    burst.push(next_tok);
                    burst.extend_from_slice(&bp.tokens[..d]);
                    let (n_acc, bonus) = self.verify_and_commit_burst(gpu, &mut burst, pos, true, None, None)?;
                    let commit_n = n_acc + 1;
                    if n_acc == d && d >= 6 {
                        burst_full_streak = burst_full_streak.saturating_add(1);
                    } else {
                        if d > 15 && n_acc < d {
                            wide_strikes += 1;
                        }
                        burst_full_streak = 0;
                    }
                    dr.record_outcome(&bp, n_acc, bonus);
                    dr.push_committed(&burst[..commit_n]);
                    let mut stopped = false;
                    for &t in &burst[1..commit_n] {
                        emitted += 1;
                        if !sink(t) || emitted >= max_new {
                            stopped = true;
                            break;
                        }
                    }
                    pos += commit_n as u32;
                    if stopped {
                        break;
                    }
                    emitted += 1;
                    next_tok = bonus;
                    if !sink(next_tok) || emitted >= max_new {
                        break;
                    }
                    continue;
                }
            }
            burst_full_streak = 0;

            let start = profile.then(std::time::Instant::now);
            // 1. Draft `d0` using MTP on `(next_tok, h_norm[pos - 1])` at MTP KV slot `pos`!
            self.embed_token(next_tok, &mut emb_tmp);
            gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb_tmp))?;
            let mf = [pos, 0, 1, 0, 0, 0, 0, 0];
            gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf))?;
            let _ = gpu.submit_recorded(self.cmd_mtp_draft.as_ref().unwrap())?;
            let mut d0 = [0u32; 1];
            gpu.read_buf(&self.keep[self.i_mtp_argmax], bytemuck::cast_slice_mut(&mut d0))?;
            let draft_tok = self.mtp_id_map.as_ref().map(|m| m[d0[0] as usize]).unwrap_or(d0[0]);

            let verify = profile.then(std::time::Instant::now);
            // 2. Verify `[next_tok, draft_tok]` in ONE M=2 pass (`rem_new >= 2` checked before emitting bonus)!
            let rem_new = max_new - emitted;
            let rmode_m2 = if self.replay_ssm { 0x2000_0000u32 | 2 } else { 0 };
            self.write_inputs_m_flags(gpu, &[next_tok, draft_tok], pos, rmode_m2)?;
            if self.moe_streamer.is_some() {
                let _ = self.submit_streamed_trunk(gpu, 2)?;
            } else {
                let _ = gpu.submit_recorded(self.cmd_m2.as_ref().unwrap())?;
            }
            let mut ver = [0u32; 2];
            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut ver))?;

            if let (Some(start), Some(verify)) = (start, verify) {
                eprintln!("spec mtp proposed=1 accepted={} draft_us={} verify_us={}",
                    u32::from(ver[0] == draft_tok), (verify - start).as_micros(), verify.elapsed().as_micros());
            }
            if ver[0] == draft_tok && rem_new >= 1 {
                self.commit_ssm_state(gpu, 2)?;
                self.tok_hist.push(next_tok);
                self.tok_hist.push(draft_tok);
                self.record_kv_written(pos as usize, &[next_tok, draft_tok], true);
                self.embed_token(draft_tok, &mut emb_tmp);
                gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb_tmp))?;
                let mf1 = [pos + 1, 0, 1, 0, 0, 0, 0, 0];
                gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&mf1))?;
                let _ = gpu.submit_recorded(self.cmd_mtp_kv_only.as_ref().unwrap())?;
                if let Some(ref mut dr) = drafter {
                    dr.push_committed(&[next_tok, draft_tok]);
                }
                pos += 2;
                emitted += 1;
                if !sink(draft_tok) || emitted >= max_new {
                    break;
                }
                next_tok = ver[1];
                emitted += 1;
                if !sink(next_tok) || emitted >= max_new {
                    break;
                }
            } else {
                self.commit_ssm_state(gpu, 1)?;
                self.tok_hist.push(next_tok);
                self.record_kv_written(pos as usize, &[next_tok], true);
                if let Some(ref mut dr) = drafter {
                    dr.push_committed(&[next_tok]);
                }
                pos += 1;
                next_tok = ver[0];
                emitted += 1;
                if !sink(next_tok) || emitted >= max_new {
                    break;
                }
            }
        }
        if self.tok_hist.len() > prompt_end {
            let _ = self.save_prefix_ckpt_ex(gpu, true, false);
        }
        Ok(emitted)
    }

    // ---- Multimodal Vision (`qwen3vl` mmproj + 3D interleaved M-RoPE `[11, 11, 10, 0]`) ----

    fn prefill_fast_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
        logits: bool,
    ) -> Result<(u32, usize)> {
        let e = self.cfg.n_embd as usize;
        let mut all_embs: Vec<f32> = Vec::new();
        let mut all_mrope: Vec<(u32, u32, u32)> = Vec::new();
        let mut rpos = 0u32;
        let mut emb_tmp = vec![0.0f32; e];
        for seg in segs {
            match seg {
                crate::vision::InputSegment::Text(ids) => {
                    for &tok in *ids {
                        self.embed_token(tok, &mut emb_tmp);
                        all_embs.extend_from_slice(&emb_tmp);
                        all_mrope.push((rpos, rpos, rpos));
                        rpos += 1;
                    }
                }
                crate::vision::InputSegment::Image(img) => {
                    if img.embds.len() != img.n_tokens * e {
                        bail!("qwen35 image embd dim mismatch: {} vs {}*{e}", img.embds.len(), img.n_tokens);
                    }
                    all_embs.extend_from_slice(&img.embds);
                    let base = rpos;
                    for i in 0..img.n_tokens {
                        let iy = (i / img.nx) as u32;
                        let ix = (i % img.nx) as u32;
                        all_mrope.push((base, base + iy, base + ix));
                    }
                    rpos += img.nx.max(img.ny) as u32;
                }
            }
        }
        let total = all_mrope.len();
        if total == 0 {
            bail!("empty multimodal prompt");
        }
        if total > self.ctx as usize {
            bail!("multimodal prompt len {total} exceeds ctx {}", self.ctx);
        }
        if self.prefill.is_none() {
            bail!("Qwen35Gpu multimodal prefill requires XMX or Wave32 cooperative matrix prefill");
        }
        self.reset_state(gpu)?;
        let chunk_cap = self.prefill.as_ref().unwrap().chunk_cap();

        let mut pos = 0usize;
        while pos < total {
            let chunk_n = (total - pos).min(chunk_cap);
            let mut frame = vec![0u32; 8 + chunk_n * 3];
            frame[0] = pos as u32;
            frame[1] = self.live_slot as u32;
            frame[2] = self.n_state_slots as u32;
            frame[3] = (chunk_n as u32) | 0x8000_0000u32;
            frame[4] = 2u32; // per-token 3D M-RoPE table at frame[8..]
            for mi in 0..chunk_n {
                let (pt, py, px) = all_mrope[pos + mi];
                frame[8 + mi * 3] = pt;
                frame[8 + mi * 3 + 1] = py;
                frame[8 + mi * 3 + 2] = px;
            }
            {
                let pf = self.prefill.as_ref().unwrap();
                gpu.write_buf(pf.buf(pf.i_pf_h), bytemuck::cast_slice(&all_embs[pos * e..(pos + chunk_n) * e]))?;
                gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
                let _ = pf.run_chunk_stream(gpu, &self.keep, self.moe_streamer.as_mut(), pos, chunk_n, false)?;
            }
            pos += chunk_n;
        }
        self.tok_hist.resize(total, 0);
        self.mrope_delta.set(total as i32 - rpos as i32);
        let (pred, _) = self.prefill_head(gpu, logits)?;
        Ok((pred, total))
    }

    pub fn eval_logits_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
    ) -> Result<(Vec<f32>, usize)> {
        let (_, _) = self.prefill_fast_mm(gpu, segs, true)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        self.read_full_logits(gpu, &mut logits)?;
        Ok((logits, 0))
    }

    pub fn generate_stream_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        let greedy = sample.map(|(sc, _)| sc.is_greedy_plain()).unwrap_or(true);
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.vocab_size as usize);
        let mut logits_buf = if !greedy { vec![0.0f32; self.cfg.vocab_size as usize] } else { Vec::new() };
        let (mut next_tok, total) = self.prefill_fast_mm(gpu, segs, !greedy)?;
        if !greedy {
            let (sc, _) = sample.unwrap();
            self.read_full_logits(gpu, &mut logits_buf)?;
            next_tok = sample_penalized(&logits_buf, sc, rng.as_mut().unwrap(), &presence);
        }
        let mut pos = total as u32;
        let mut emitted = 0usize;
        for i in 0..max_new {
            emitted += 1;
            presence.record(next_tok);
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx {
                break;
            }
            next_tok = if greedy {
                self.step(gpu, next_tok, pos)?.0
            } else {
                let (sc, _) = sample.unwrap();
                self.step_sample(gpu, next_tok, pos, &mut logits_buf)?;
                sample_penalized(&logits_buf, sc, rng.as_mut().unwrap(), &presence)
            };
            pos += 1;
        }
        Ok(emitted)
    }
}
