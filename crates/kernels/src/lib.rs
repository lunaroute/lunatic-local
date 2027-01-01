//! GPU decode kernels over the sidecar's two streams.
//!
//! Two shaders:
//! - `gemv_l4t` — dp4a IQ4_XS decode GEMV kernel, measured
//!   at 100-103.5 GB/s at grid scale (llama.cpp: 82). Used for the flagship
//!   format, which is 56% of this model's bytes.
//! - `gemv` — the generic decode-then-dot kernel for every other format.

pub mod caramel_vk;
pub mod cohere_asr;
pub mod nemotron_asr;
pub mod whisper;
pub mod nemotron3_diar;
pub mod nemotron_pee;
pub mod nemotron_decision;
pub mod nemotron_h;
#[cfg(not(target_os = "macos"))] // the Dory SPIR-V variants are built by the Linux build script only
pub mod dory2;
pub mod elementwise;
#[cfg(not(target_os = "macos"))]
pub mod hunyuan;
#[cfg(not(target_os = "macos"))]
pub mod tts;
pub mod voice_id;
#[cfg(not(target_os = "macos"))]
pub const DFLASH35_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dflash35.spv"));
pub mod flint;
pub mod glimmer;
pub mod inkling;
pub mod qwen4;
pub mod qwen4_lm_head;
pub mod vision;
pub use qwen4::Q4_GDN_CHUNK_GY;

use anyhow::{anyhow, Result};
use quant::Canonical;
use sidecar::Sidecar;
use vk::{Buf, Gpu, Pipe};

pub const GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv.spv"));
pub const GEMV_SC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_sc.spv"));

/// `LUNATIC_GEMV_NATIVE` (default ON): native Metal port of `gemv.comp`.
/// `=0` reverts to the SPIRV-Cross path (restores the pre-native numerics/canaries).
fn gemv_spv() -> &'static [u8] {
    static NATIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let native = *NATIVE.get_or_init(|| {
        std::env::var("LUNATIC_GEMV_NATIVE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    if native { GEMV_SPV } else { GEMV_SC_SPV }
}
pub const L4T_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_l4t.spv"));
pub const IQ3_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_iq3.spv"));
#[cfg(target_os = "linux")]
pub const GLIMMER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/glimmer.spv"));
#[cfg(target_os = "linux")]
pub const GLIMMER_VERIFY_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/glimmer_verify.spv"));
pub const KQ_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_kq.spv"));

/// (FORMAT id, codes bytes per block, params bytes per block, weights per block)
pub fn layout(c: Canonical) -> Option<(u32, u32, u32, u32)> {
    use Canonical::*;
    Some(match c {
        F32 => (0, 128, 0, 32),
        F16 => (1, 64, 0, 32),
        Q8 => (2, 32, 2, 32),
        Q2K => (3, 64, 20, 256),
        Q3K => (4, 96, 14, 256),
        Q4K => (5, 128, 16, 256),
        Q5K => (6, 160, 16, 256),
        Q6K => (7, 192, 18, 256),
        Iq4Xs => (14, 128, 8, 256),
        Iq2Xxs => (8, 64, 2, 256),
        Iq2Xs => (9, 64, 10, 256),
        Iq2S => (10, 64, 18, 256),
        Iq3Xxs => (11, 96, 2, 256),
        Iq3S => (12, 64, 46, 256),
        Iq4Nl => (13, 16, 2, 32),
        Bf16 => (15, 64, 0, 32),
        Q5_0 => (16, 16, 6, 32),
        Nvfp4 => (17, 32, 4, 64),
        Q4_0 => (18, 16, 2, 32),
        Q4_1 => (19, 16, 4, 32),
        Q5_1 => (20, 16, 8, 32),
        Iq1S => (21, 32, 18, 256),
        Iq1M => (22, 32, 24, 256),
        Mxfp4 => (23, 16, 1, 32),
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Pc {
    pub n_rows: u32,
    pub blocks_per_row: u32,
    pub weights_per_row: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PcL4t {
    pub n_rows: u32,
    pub n_blocks: u32,
}

/// The activation side of a GEMV: f32 source, int8 form and per-32 scales.
/// Packed grid-format lookup tables for the GEMV shader, u32-indexed.
/// Offsets MUST match the T_* constants in gemv.comp. These live in a storage
/// buffer because dynamic indexing of GLSL const arrays makes the compiler
/// copy the whole table into per-thread scratch — 4.5 MB per workgroup —
/// which faults the GPU under real load.
/// Build a generic `gemv.comp` pipeline supporting ALL 23 canonical GGML formats with `gl_WorkGroupID.y = tok` batching.
/// Used as a 0-VRAM-overhead fallback for any format without a specialized tile kernel.
#[allow(clippy::too_many_arguments)]
pub fn gemv_generic_pipe(
    gpu: &Gpu,
    canon: Canonical,
    n_rows: u32,
    k: u32,
    codes: &Buf,
    params: &Buf,
    x_f32: &Buf,
    out_f32: &Buf,
    q8_dummy: &Buf,
    sa_dummy: &Buf,
    tab: &Buf,
) -> Result<(Pipe, Vec<u8>, u32)> {
    let (fmt, cb, pb, we) = layout(canon)
        .ok_or_else(|| anyhow::anyhow!("gemv.comp unsupported format {canon:?}"))?;
    let pipe = gpu.new_pipe_sg(
        gemv_spv(),
        &[codes, params, x_f32, out_f32, q8_dummy, sa_dummy, tab],
        12,
        256,
        &[(0, fmt), (1, cb), (2, pb)],
        Some(32),
    )?;
    let pc = Pc {
        n_rows,
        blocks_per_row: k / we,
        weights_per_row: k,
    };
    Ok((pipe, bytemuck::bytes_of(&pc).to_vec(), n_rows.div_ceil(8)))
}

pub fn tables_u32() -> Vec<u32> {
    use quant::ggml_tables as t;
    let mut v: Vec<u32> = Vec::with_capacity(8584);
    v.extend(t::KMASK_IQ2XS.iter().map(|&b| b as u32));          // 8    @ 0
    v.extend(t::KSIGNS_IQ2XS.iter().map(|&b| b as u32));         // 128  @ 8
    v.extend(t::IQ2XXS_GRID.iter().map(|&g| g as u32));           // 256  @ 136
    v.extend(t::IQ2XXS_GRID.iter().map(|&g| (g >> 32) as u32));   // 256  @ 392
    v.extend(t::IQ2XS_GRID.iter().map(|&g| g as u32));             // 512  @ 648
    v.extend(t::IQ2XS_GRID.iter().map(|&g| (g >> 32) as u32));    // 512  @ 1160
    v.extend(t::IQ2S_GRID.iter().map(|&g| g as u32));              // 1024 @ 1672
    v.extend(t::IQ2S_GRID.iter().map(|&g| (g >> 32) as u32));    // 1024 @ 2696
    v.extend_from_slice(&t::IQ3XXS_GRID);                        // 256  @ 3720
    v.extend_from_slice(&t::IQ3S_GRID);                          // 512  @ 3976
    v.extend(t::IQ1S_GRID.iter().map(|&g| g as u32));             // 2048 @ 4488
    v.extend(t::IQ1S_GRID.iter().map(|&g| (g >> 32) as u32));    // 2048 @ 6536
    debug_assert_eq!(v.len(), 8584);
    v
}

pub struct Act {
    pub x: Buf,
    pub q8: Buf,
    pub sa: Buf,
}

/// A tensor resident on the GPU with its pipeline pre-built, ready to dispatch.
pub struct Resident {
    pub name: String,
    pub rows: u32,
    pub weights_per_row: u32,
    pub bytes: u64,
    pub canonical: Canonical,
    #[allow(dead_code)]
    codes: Buf,
    #[allow(dead_code)]
    params: Buf,
    out: Buf,
    #[allow(dead_code)]
    tab: Buf,
    #[allow(dead_code)]
    extra: Vec<Buf>,
    pipe: Pipe,
    push: Vec<u8>,
    groups: u32,
}

/// Zero-copy import a `.qsc` sidecar stream (`codes` or `params`) on Metal UMA when 4-byte aligned,
/// falling back to device allocation + upload when unaligned or on discrete GPUs.
pub fn upload_sidecar_stream(gpu: &Gpu, sc: &Sidecar, off: u64, bytes: &[u8]) -> Result<Buf> {
    upload_sidecar_stream_window(gpu, sc, 0..sc.raw_bytes().len() as u64, off, bytes)
}

/// Like `upload_sidecar_stream`, but bound the Metal parent to an existing
/// page-aligned byte range of the sidecar. `off` is absolute.
pub fn upload_sidecar_stream_window(
    gpu: &Gpu,
    sc: &Sidecar,
    window: std::ops::Range<u64>,
    off: u64,
    bytes: &[u8],
) -> Result<Buf> {
    let raw_len = bytes.len() as u64;
    let padded_len = raw_len.next_multiple_of(4).max(4);
    if raw_len > 0 && (off & 15) == 0 && off >= window.start && off + padded_len <= window.end {
        if let Some(image) = sc.raw_bytes().get(window.start as usize..window.end as usize) {
            if let Ok(buf) = gpu.import_from_mmap(image, off - window.start, padded_len) {
                sc.mark_zero_copy_pinned();
                return Ok(buf);
            }
        }
    }
    let b = gpu.alloc(padded_len)?;
    if !bytes.is_empty() {
        if raw_len == padded_len {
            gpu.write_buf(&b, bytes)?;
        } else {
            let mut pad = vec![0u8; padded_len as usize];
            pad[..bytes.len()].copy_from_slice(bytes);
            gpu.write_buf(&b, &pad)?;
        }
    }
    Ok(b)
}

impl Resident {
    pub fn upload(gpu: &Gpu, sc: &Sidecar, plan: &Plan, act: &Act) -> Result<Resident> {
        let e = sc
            .tensor(&plan.name)
            .ok_or_else(|| anyhow!("no tensor {} in sidecar", plan.name))?
            .clone();
        let k = plan.weights_per_row as u64;

        let codes = upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(&e))?;
        let params = if e.params_len > 0 {
            upload_sidecar_stream(gpu, sc, e.params_off, sc.params(&e))?
        } else {
            gpu.alloc(4)?
        };
        let out = gpu.alloc(e.rows * 4)?;
        let tv = tables_u32();
        let tab = gpu.alloc(tv.len() as u64 * 4)?;
        gpu.write_buf(&tab, bytemuck::cast_slice(&tv))?;

        let mut extra: Vec<Buf> = Vec::new();
        let (pipe, push, groups) = if plan.use_kq {
            // gemv_kq's own format ids (3 = Q3_K); layout()'s plan.fmt is the
            // generic kernel's numbering and does not match
            let fmt = match plan.canonical {
                Canonical::Q3K => 3,
                Canonical::Q4K => 5,
                Canonical::Q5K => 6,
                _ => 7,
            };
            let pipe = gpu.new_pipe(
                KQ_SPV,
                &[&codes, &params, &act.q8, &act.sa, &out],
                8,
                256,
                &[(0, fmt), (1, plan.cb), (2, plan.pb)],
            )?;
            let pc = PcL4t {
                n_rows: plan.rows,
                n_blocks: (k / 256) as u32,
            };
            (
                pipe,
                bytemuck::bytes_of(&pc).to_vec(),
                plan.rows.div_ceil(8),
            )
        } else if plan.use_l4t {
            let pipe = gpu.new_pipe(
                L4T_SPV,
                &[&codes, &params, &act.q8, &act.sa, &out],
                8,
                256,
                &[],
            )?;
            let pc = PcL4t {
                n_rows: plan.rows,
                n_blocks: (k / 256) as u32,
            };
            (
                pipe,
                bytemuck::bytes_of(&pc).to_vec(),
                plan.rows.div_ceil(8),
            )
        } else if cfg!(target_os = "macos")
            && matches!(
                plan.canonical,
                Canonical::Iq2Xxs
                    | Canonical::Iq2Xs
                    | Canonical::Iq2S
                    | Canonical::Iq3Xxs
                    | Canonical::Iq3S
            )
            && k % 256 == 0
        {
            let fmt: u32 = match plan.canonical {
                Canonical::Iq2Xxs => 15,
                Canonical::Iq2Xs => 16,
                Canonical::Iq2S => 17,
                Canonical::Iq3Xxs => 18,
                _ => 19,
            };
            let pipe = gpu.new_pipe(
                IQ3_SPV,
                &[&codes, &params, &act.q8, &act.sa, &out, &tab],
                8,
                256,
                &[(0, fmt), (1, plan.cb), (2, plan.pb)],
            )?;
            let pc = PcL4t {
                n_rows: plan.rows,
                n_blocks: (k / 256) as u32,
            };
            (
                pipe,
                bytemuck::bytes_of(&pc).to_vec(),
                plan.rows.div_ceil(8),
            )
        } else if matches!(plan.canonical, Canonical::F16 | Canonical::Bf16) && k % 4 == 0 {
            let one_row = plan.rows <= 264;
            let is_f16 = plan.canonical == Canonical::F16;
            let pipe = crate::qwen4::pipe_q4_op7(
                gpu,
                crate::qwen4::Q4_OP_GEMV_BF16,
                1,
                &codes,
                &act.x,
                &out,
                &params,
                &params,
                &params,
                &params,
            )?;
            let push = crate::qwen4::q4_op_push(
                crate::qwen4::Q4_OP_GEMV_BF16,
                plan.rows,
                k as u32,
                one_row as u32,
                is_f16 as u32,
                0,
                0.0,
                0.0,
            );
            let groups = if one_row { plan.rows } else { plan.rows.div_ceil(8) };
            (pipe, push, groups)
        } else if plan.canonical == Canonical::Q8 && k % 32 == 0 {
            let one_row = plan.rows < 128 && k >= 2048;
            let pipe = crate::qwen4::pipe_q8_m_opt(gpu, 1, one_row, &codes, &params, &act.q8, &act.sa, &out)?;
            let pc = crate::inkling::PcQ8 {
                n_rows: plan.rows,
                n_blocks: (k / 32) as u32,
                mode: 0,
            };
            let groups = if one_row { plan.rows } else { plan.rows.div_ceil(8) };
            (pipe, bytemuck::bytes_of(&pc).to_vec(), groups)
        } else if plan.canonical == Canonical::Nvfp4 && k % 64 == 0 {
            let z_ids = gpu.alloc(4)?;
            gpu.write_buf(&z_ids, bytemuck::bytes_of(&0u32))?;
            let o_rw = gpu.alloc(4)?;
            gpu.write_buf(&o_rw, bytemuck::bytes_of(&1.0f32))?;
            let o_ws = gpu.alloc(4)?;
            gpu.write_buf(&o_ws, bytemuck::bytes_of(&1.0f32))?;
            let pipe = crate::inkling::pipe_nvfp4_id_m(
                gpu, 1, &codes, &params, &act.q8, &act.sa, &z_ids, &o_ws, &o_rw, &out,
            )?;
            let pc = crate::inkling::PcNvfp4Id {
                n_rows: plan.rows,
                n_blocks64: (k / 64) as u32,
                act_stride_u32: 0,
                sa_stride: 0,
                apply_rw: 0,
            };
            extra.extend([z_ids, o_rw, o_ws]);
            (pipe, bytemuck::bytes_of(&pc).to_vec(), plan.rows.div_ceil(8))
        } else if let Some(misc_fmt) = crate::qwen4::canonical_misc_fmt(plan.canonical) {
            let z_ids = gpu.alloc(4)?;
            gpu.write_buf(&z_ids, bytemuck::bytes_of(&0u32))?;
            let o_rw = gpu.alloc(4)?;
            gpu.write_buf(&o_rw, bytemuck::bytes_of(&1.0f32))?;
            let pipe = crate::inkling::pipe_id_misc_m_tab(
                gpu, misc_fmt, 1, &codes, &params, &act.q8, &act.sa, &z_ids, &o_rw, &out, &tab,
            )?;
            let nb = if matches!(plan.canonical, Canonical::Bf16 | Canonical::F16) {
                (k / 32) as u32
            } else {
                (k / plan.canonical.block_elems()) as u32
            };
            let pc = crate::inkling::PcIdMisc {
                n_rows: plan.rows,
                n_blocks: nb,
                act_stride_u32: 0,
                sa_stride: 0,
                apply_rw: 0,
            };
            extra.extend([z_ids, o_rw]);
            (pipe, bytemuck::bytes_of(&pc).to_vec(), plan.rows.div_ceil(8))
        } else {
            let (fmt, cb, pb, we) = (plan.fmt, plan.cb, plan.pb, plan.we);
            let pipe = gpu.new_pipe(
                gemv_spv(),
                &[&codes, &params, &act.x, &out, &act.q8, &act.sa, &tab],
                12,
                256,
                &[(0, fmt), (1, cb), (2, pb)],
            )?;
            let pc = Pc {
                n_rows: plan.rows,
                blocks_per_row: (k / we as u64) as u32,
                weights_per_row: k as u32,
            };
            (
                pipe,
                bytemuck::bytes_of(&pc).to_vec(),
                plan.rows.div_ceil(8),
            )
        };

        Ok(Resident {
            name: e.name,
            rows: e.rows as u32,
            weights_per_row: k as u32,
            bytes: e.codes_len + e.params_len,
            canonical: e.canonical,
            codes,
            params,
            out,
            tab,
            extra,
            pipe,
            push,
            groups,
        })
    }

/// Dispatch `iters` times; returns seconds per iteration.
    pub fn run(&self, gpu: &Gpu, iters: u32) -> Result<f64> {
        gpu.run(&self.pipe, &self.push, self.groups, iters)
    }

    /// (pipe, push bytes, groups) for one-submission multi-dispatch benches.
    pub fn dispatch(&self) -> (&Pipe, &[u8], u32) {
        (&self.pipe, &self.push, self.groups)
    }

    pub fn read_out(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.rows as usize];
        gpu.read_buf(&self.out, bytemuck::cast_slice_mut(&mut v))?;
        Ok(v)
    }

    pub fn make_act(&self, gpu: &Gpu, x: &[f32]) -> Result<Act> {
        Resident::make_act_k(gpu, self.weights_per_row as usize, x)
    }

    pub fn make_act_k(gpu: &Gpu, k: usize, x: &[f32]) -> Result<Act> {
        let k = k;
        let (q, scales) = quant::quantize_acts(&x[..k]);
        let mut packed = vec![0u32; k / 4];
        for (i, v) in q.iter().enumerate() {
            packed[i / 4] |= (*v as u8 as u32) << ((i % 4) * 8);
        }
        let qb = gpu.alloc((k / 4 * 4) as u64)?;
        gpu.write_buf(&qb, bytemuck::cast_slice(&packed))?;
        let sb = gpu.alloc(scales.len() as u64 * 4)?;
        gpu.write_buf(&sb, bytemuck::cast_slice(&scales))?;
        let xb = gpu.alloc(k as u64 * 4)?;
        gpu.write_buf(&xb, bytemuck::cast_slice(&x[..k]))?;
        Ok(Act { x: xb, q8: qb, sa: sb })
    }
}

/// Convenience: plan, act, upload, run once, read back. Used by the parity tests.
/// Batched KQ matvec for verify sweeps: M act vectors, one weight read,
/// out[m][rows]. Only the KQ formats support M > 1.
pub fn gemv_m(gpu: &Gpu, sc: &Sidecar, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let m = xs.len() as u32;
    let plan = Resident::plan(sc, name)?;
    anyhow::ensure!(
        matches!(
            plan.canonical,
            Canonical::Iq4Xs | Canonical::Iq3Xxs | Canonical::Iq3S
                | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K
        ) && m >= 1 && m <= 8,
        "{name}: no batched path"
    );
    let e = sc.tensor(name).unwrap().clone();
    let k = plan.weights_per_row as usize;
    // build [M][k] packed q8 + [M][k/32] scales
    let mut q8 = vec![0u32; m as usize * k / 4];
    let mut sa = vec![0f32; m as usize * k / 32];
    let mut xf = vec![0f32; m as usize * k];
    for (mi, x) in xs.iter().enumerate() {
        let (q, sc_) = quant::quantize_acts(&x[..k]);
        for (i, v) in q.iter().enumerate() {
            q8[mi * k / 4 + i / 4] |= (*v as u8 as u32) << ((i % 4) * 8);
        }
        sa[mi * k / 32..(mi + 1) * k / 32].copy_from_slice(&sc_);
        xf[mi * k..(mi + 1) * k].copy_from_slice(&x[..k]);
    }
    let codes = upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(&e))?;
    let params = if e.params_len > 0 {
        upload_sidecar_stream(gpu, sc, e.params_off, sc.params(&e))?
    } else {
        gpu.alloc(4)?
    };
    let q8b = gpu.alloc(q8.len() as u64 * 4)?;
    gpu.write_buf(&q8b, bytemuck::cast_slice(&q8))?;
    let sab = gpu.alloc(sa.len() as u64 * 4)?;
    gpu.write_buf(&sab, bytemuck::cast_slice(&sa))?;
    let _out = gpu.alloc(m as u64 * e.rows * 4)?;
    let specs: Vec<(u32, u32)> = match plan.canonical {
        Canonical::Iq4Xs => vec![(0, m)],
        Canonical::Iq3Xxs => vec![(0, 18), (1, plan.cb), (2, plan.pb), (3, m)],
        Canonical::Iq3S => vec![(0, 19), (1, plan.cb), (2, plan.pb), (3, m)],
        Canonical::Q3K => vec![(0, 3), (1, plan.cb), (2, plan.pb), (3, m)],
        Canonical::Q4K => vec![(0, 5), (1, plan.cb), (2, plan.pb), (3, m)],
        Canonical::Q5K => vec![(0, 6), (1, plan.cb), (2, plan.pb), (3, m)],
        _ => vec![(0, 7), (1, plan.cb), (2, plan.pb), (3, m)],
    };
    let tab = {
        let tv = tables_u32();
        let b = gpu.alloc(tv.len() as u64 * 4)?;
        gpu.write_buf(&b, bytemuck::cast_slice(&tv))?;
        b
    };
    let nout = m as usize; // one out buffer per lane; M <= 8
    let mut outs = Vec::new();
    for _ in 0..nout.max(4) {
        let b = gpu.alloc(e.rows * 4)?;
        outs.push(b);
    }
    let ob: Vec<&Buf> = outs.iter().collect();
    let (spv, binds): (&[u8], Vec<&Buf>) = match plan.canonical {
        Canonical::Iq4Xs | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
            let mut v = vec![&codes, &params, &q8b, &sab];
            v.extend(outs.iter().take(nout));
            if plan.canonical == Canonical::Iq4Xs { (L4T_SPV, v) } else { (KQ_SPV, v) }
        }
        Canonical::Iq3Xxs | Canonical::Iq3S => {
            // iq3 keeps its grid tables at binding 5, between O0 and O1
            let mut v = vec![&codes, &params, &q8b, &sab, &outs[0], &tab];
            v.extend(outs.iter().take(nout).skip(1));
            (IQ3_SPV, v)
        }
        _ => unreachable!("filtered above"),
    };
    let pipe = gpu.new_pipe(spv, &binds, 8, 256, &specs)?;
    let pc = PcL4t { n_rows: plan.rows, n_blocks: (plan.weights_per_row / 256) as u32 };
    gpu.run(&pipe, bytemuck::bytes_of(&pc), plan.rows.div_ceil(8), 1)?;
    let _ = &ob;
    let rows = e.rows as usize;
    let mut res = Vec::new();
    for o in outs.iter().take(m as usize) {
        let mut v = vec![0f32; rows];
        gpu.read_buf(o, bytemuck::cast_slice_mut(&mut v))?;
        res.push(v);
    }
    Ok(res)
}

pub fn gemv(gpu: &Gpu, sc: &Sidecar, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let plan = Resident::plan(sc, name)?;
    let act = Resident::make_act_k(gpu, plan.weights_per_row as usize, x)?;
    let r = Resident::upload(gpu, sc, &plan, &act)?;
    r.run(gpu, 1)?;
    r.read_out(gpu)
}

/// One tensor's GPU residency. Shared across graphs (trunk, verify, MTP
/// draft) — a second upload would double the 14 GB and blow GTT.
use std::collections::HashMap;

pub struct Weights {
    pub plan: Plan,
    pub codes: Buf,
    pub params: Buf,
    pub tab: Buf,
}

#[derive(Default)]
pub struct WeightCache {
    map: HashMap<String, Weights>,
}

impl WeightCache {
    pub fn get(&mut self, gpu: &Gpu, sc: &Sidecar, name: &str) -> Result<&Weights> {
        if !self.map.contains_key(name) {
            let plan = Resident::plan(sc, name)?;
            let e = sc
                .tensor(name)
                .ok_or_else(|| anyhow!("no tensor {name} in sidecar"))?
                .clone();
            let codes = upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(&e))?;
            let params = if e.params_len > 0 {
                upload_sidecar_stream(gpu, sc, e.params_off, sc.params(&e))?
            } else {
                gpu.alloc(4)?
            };
            let tv = tables_u32();
            let tab = gpu.alloc(tv.len() as u64 * 4)?;
            gpu.write_buf(&tab, bytemuck::cast_slice(&tv))?;
            self.map.insert(
                name.to_string(),
                Weights { plan, codes, params, tab },
            );
        }
        Ok(self.map.get(name).unwrap())
    }
}

/// Everything about a tensor except the GPU objects.
pub struct Plan {
    pub name: String,
    pub rows: u32,
    pub weights_per_row: u32,
    pub bytes: u64,
    pub canonical: Canonical,
    pub use_l4t: bool,
    pub use_kq: bool,
    pub fmt: u32,
    pub cb: u32,
    pub pb: u32,
    pub we: u32,
}

impl Resident {
    /// Shape and kernel selection without allocating weight buffers — the
    /// pipeline binds the Act, so callers need the shape before the Act exists.
    pub fn plan(sc: &Sidecar, name: &str) -> Result<Plan> {
        let e = sc
            .tensor(name)
            .ok_or_else(|| anyhow!("no tensor {name} in sidecar"))?
            .clone();
        let k = e.n_blocks * e.canonical.block_elems() / e.rows;
        let l4t_align = if cfg!(target_os = "macos") { 256 * 2 } else { 256 * 4 };
        let use_l4t = e.canonical == Canonical::Iq4Xs && k % l4t_align == 0;
        let use_kq = matches!(e.canonical, Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K) && k % 256 == 0;
        let (fmt, cb, pb, we) = match layout(e.canonical) {
            Some(v) => v,
            None => anyhow::bail!("{}: format {:?} has no GPU kernel yet", e.name, e.canonical),
        };
        if !use_l4t && k % we as u64 != 0 {
            anyhow::bail!("{}: k={k} not a multiple of {we}", e.name);
        }
        Ok(Plan {
            name: e.name,
            rows: e.rows as u32,
            weights_per_row: k as u32,
            bytes: e.codes_len + e.params_len,
            canonical: e.canonical,
            use_l4t,
            use_kq,
            fmt,
            cb,
            pb,
            we,
        })
    }
}


// ===================== deltarule =====================

pub const DELTA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/deltarule.spv"));

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeltaPush {
    pub block: u32,
    pub s_v: u32,
    pub n_k_heads: u32,
    pub q_base: u32,
    pub k_base: u32,
    pub v_base: u32,
}

// ===================== attention decode =====================

pub const ATTN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn.spv"));

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AttnPush {
    pub op: u32,
    /// Full-width `pos0`, plus the shader's sentinels: `0xFFFFFFFF` reads `pos_buf[0]`,
    /// `0xFFFFFFFE` selects segmented prefill (segment geometry lives in the scratch
    /// frame), and bit `29` marks a plain (`hd != 256`) prefill placed at a frame slot
    /// (`scr[8]`), which the shader strips before using the position.
    pub pos: u32,
    pub ctx: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub hd: u32,
    pub scale: f32,
    /// `ATTEND_PREFILL`/`ATTEND_PLAIN_PREFILL`/`ATTEND_DFLASH` only:
    /// `n_tok | (l_main << 16) | (parent_b << 24)`.
    ///
    /// `pos` carries the full-width `pos0`, so token count and Weaver tree bits must
    /// live outside it; sharing the 16 bits above `pos0` capped the position at 65535
    /// and made a chunk of `>= 256` tokens read as `l_main != 0` (and `n_tok == 0` at
    /// 512, a no-op attention dispatch). Appended last so the first 28 bytes stay
    /// byte-identical for `APPEND`/`ATTEND` and for `attn.comp`.
    pub meta: u32,
}

/// Bindings: A, K cache, V cache, OUT, scores (+ optional dynamic pos_buf at slot 6 on Metal).
/// Specialization 3 of the attention shader skips a row's accumulator rescale when its alpha is
/// exactly 1, which changes no bit. On by default on the chips where it was measured in the
/// engine with exact outputs: the M1 family (Apple family 7: a base M1 takes 5.8 percent off the
/// first token of a 7,367-token prompt and 8.8 percent off a 663-token append through the
/// server), the M2 Ultra (5.1 percent off a 16,384-token prefill, 7.3 percent off the first token
/// of a 37,657-token prompt) and the M5 Ultra (36 percent off a 16,384-token prefill; through the
/// server 36 percent off the first token of a 17,322-token prompt and 42 percent off a 43,313-token
/// one). On the M5 Ultra the chip sustains about a ninth of this kernel's burst rate, and the
/// rescale is the largest part of what it sustains: sixty back-to-back batches of eight dispatches
/// take 342 ms without the skip and 180 ms with it, on the engine's own query, key and value
/// buffers. On the M6 the same guard as a runtime branch cost 4 to 11 percent of a 512-token
/// prefill, so that chip, and every chip not listed, keep the unguarded loop. A specialization
/// constant, not a runtime flag: every build without it compiles the loop exactly as before.
/// `LUNATIC_ATTN_RESCALE_SKIP=0` turns it off and `=1` requests it on any Metal device.
fn attn_rescale_skip(gpu: &Gpu) -> &'static [(u32, u32)] {
    if !cfg!(target_os = "macos") {
        return &[];
    }
    let on = match std::env::var("LUNATIC_ATTN_RESCALE_SKIP").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => gpu.apple_family() == 7 || matches!(gpu.device_name().as_str(), "Apple M2 Ultra" | "Apple M5 Ultra"),
    };
    if on { &[(3, 1)] } else { &[] }
}

pub fn attn_pipe(
    gpu: &Gpu,
    a: &Buf,
    b: &Buf,
    k: &Buf,
    v: &Buf,
    out: &Buf,
    scores: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe(ATTN_SPV, &[a, b, k, v, out, scores], std::mem::size_of::<AttnPush>() as u32, 256, attn_rescale_skip(gpu))
}

pub fn attn_pipe_pos(
    gpu: &Gpu,
    a: &Buf,
    b: &Buf,
    k: &Buf,
    v: &Buf,
    out: &Buf,
    scores: &Buf,
    pos_buf: &Buf,
) -> Result<Pipe> {
    gpu.new_pipe(ATTN_SPV, &[a, b, k, v, out, scores, pos_buf], std::mem::size_of::<AttnPush>() as u32, 256, attn_rescale_skip(gpu))
}

/// A generic-f32 GEMV bound to caller-owned input/output buffers: the decode
/// graph's matvec. `plan` supplies the shape; the fast dp4a paths are skipped
/// until GPU-side act quantization exists. Keeps its codes/params/tab
/// (and dummy q8/sa) buffers alive for the descriptor set's lifetime.
pub struct MatvecMeta {
    pub name: String,
    pub push: Vec<u8>,
    pub groups: u32,
    pub keep: Vec<Buf>,
}

/// Route a matvec to its best kernel: the dp4a kernels for IQ4_XS / IQ3_S /
/// IQ3_XXS (given int8-quantized activations), the generic f32 kernel
/// otherwise. `x` is always bound (the f32 path reads it; the dp4a paths
/// bind it as a dummy), `q8`/`sa` are the QUANT-op outputs for this role.
pub fn matvec_auto(
    gpu: &Gpu,
    sc: &Sidecar,
    plan: &Plan,
    x: &Buf,
    q8: &Buf,
    sa: &Buf,
    out: &Buf,
) -> Result<(Pipe, MatvecMeta)> {
    matvec_with_metal_tiles(gpu, sc, plan, x, q8, sa, out, false)
}

/// Fixed-width Hy-MT3 decode tiles require a graph that consumes `groups`
/// directly (no CPU row partition or verify packing).
#[allow(clippy::too_many_arguments)]
pub fn matvec_with_metal_tiles(
    gpu: &Gpu, sc: &Sidecar, plan: &Plan, x: &Buf, q8: &Buf, sa: &Buf, out: &Buf,
    hy_mt3: bool,
) -> Result<(Pipe, MatvecMeta)> {
    matvec_with_metal_tiles_opts(gpu, sc, plan, x, q8, sa, out, hy_mt3, hy_mt3, false)
}

/// `prefer_one_row` gives the K-quant matvec (`gemv_kq`) one output row per
/// simdgroup instead of two. The threadgroups are then twice as many and half as
/// long, so less of a matvec drains before the next dependent dispatch starts.
#[allow(clippy::too_many_arguments)]
pub fn matvec_with_metal_tiles_opts(
    gpu: &Gpu, sc: &Sidecar, plan: &Plan, x: &Buf, q8: &Buf, sa: &Buf, out: &Buf,
    hy_mt3: bool, allow_metal_2row: bool, prefer_one_row: bool,
) -> Result<(Pipe, MatvecMeta)> {
    let e = sc
        .tensor(&plan.name)
        .ok_or_else(|| anyhow!("no tensor {} in sidecar", plan.name))?
        .clone();
    let codes = upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(&e))?;
    let params = if e.params_len > 0 {
        upload_sidecar_stream(gpu, sc, e.params_off, sc.params(&e))?
    } else {
        gpu.alloc(4)?
    };
    let tab = {
        let tv = tables_u32();
        let b = gpu.alloc(tv.len() as u64 * 4)?;
        gpu.write_buf(&b, bytemuck::cast_slice(&tv))?;
        b
    };
    let k = plan.weights_per_row;
    if std::env::var_os("QWEN_MV_DEBUG").is_some() {
        eprintln!("mv {} {:?} kq={}", plan.name, plan.canonical, plan.use_kq);
    }
    let mut groups = plan.rows.div_ceil(8);
    let mut extra_keep: Vec<Buf> = Vec::new();
    let (pipe, push) = if plan.use_kq {
        // gemv_kq's own format ids (layout()'s plan.fmt is the generic
        // kernel's numbering; only 5/6/7 coincide by luck)
        let fmt = match plan.canonical {
            Canonical::Q3K => 3,
            Canonical::Q4K => 5,
            Canonical::Q5K => 6,
            _ => 7,
        };
        // Q4_K / Q5_K reuse each SIMD group's activation loads across two rows (`KQ_TWO = 1`).
        // Hy-MT3 Q6_K uses a larger 512-thread group; single-block (K=256) Q6_K uses 16 half-warps/WG.
        let hy_q6_512 = cfg!(target_os = "macos") && hy_mt3 && matches!(k, 2048 | 6144) && fmt == 7;
        let nb1_q6 = cfg!(target_os = "macos") && allow_metal_2row && fmt == 7 && k == 256;
        let two_rows = cfg!(target_os = "macos")
            && !prefer_one_row
            && ((hy_mt3 && matches!(k, 2048 | 6144) && fmt == 5)
                || (allow_metal_2row && matches!(fmt, 5 | 6) && plan.rows >= 512 && k % 256 == 0));
        let spec5 = if nb1_q6 {
            1
        } else if cfg!(target_os = "macos")
            && (hy_q6_512 || two_rows || (allow_metal_2row && matches!(fmt, 5 | 6 | 7) && k % 256 == 0))
            && (k / 256) <= 16
        {
            k / 256
        } else {
            0
        };
        let wg = if hy_q6_512 { 512 } else { 256 };
        let use_specs = hy_q6_512 || nb1_q6 || two_rows || spec5 > 0 || (cfg!(target_os = "macos") && fmt == 5 && wg == 256);
        // SPEC_7 = 1: 256-thread threadgroups, which the Q4_K block's scale table assumes.
        let specs = [(0, fmt), (1, plan.cb), (2, plan.pb), (5, spec5), (6, two_rows as u32), (7, (wg == 256) as u32)];
        if hy_q6_512 || nb1_q6 || two_rows {
            groups = plan.rows.div_ceil(16);
        }
        let p = gpu.new_pipe(
            KQ_SPV, &[&codes, &params, q8, sa, out], 8, wg,
            if use_specs { &specs } else { &specs[..3] },
        )?;
        let pc = PcL4t { n_rows: plan.rows, n_blocks: (k / 256) as u32 };
        (p, bytemuck::bytes_of(&pc).to_vec())
    } else { match plan.canonical {
        Canonical::Iq4Xs if k % (if cfg!(target_os = "macos") { 512 } else { 1024 }) == 0 => {
            let p = gpu.new_pipe(L4T_SPV, &[&codes, &params, q8, sa, out], 8, 256, &[])?;
            let pc = PcL4t { n_rows: plan.rows, n_blocks: (k / 256) as u32 };
            (p, bytemuck::bytes_of(&pc).to_vec())
        }
        Canonical::Q8 if k % 32 == 0 => {
            let one_row = plan.rows < 128 && k >= 2048;
            if one_row {
                groups = plan.rows;
            }
            let p = crate::qwen4::pipe_q8_m_opt(gpu, 1, one_row, &codes, &params, q8, sa, out)?;
            let pc = crate::inkling::PcQ8 { n_rows: plan.rows, n_blocks: (k / 32) as u32, mode: 0 };
            (p, bytemuck::bytes_of(&pc).to_vec())
        }
        Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
            let (fmt, cb, pb) = match plan.canonical {
                Canonical::Q3K => (3, 96, 14),
                Canonical::Q4K => (5, 128, 16),
                Canonical::Q5K => (6, 160, 16),
                _ => (7, 192, 18),
            };
            let nb1_q6 = cfg!(target_os = "macos") && allow_metal_2row && fmt == 7 && k == 256;
            let two_rows = cfg!(target_os = "macos")
                && !prefer_one_row
                && allow_metal_2row
                && matches!(fmt, 5 | 6)
                && plan.rows >= 512
                && k % 256 == 0;
            let spec5 = if nb1_q6 {
                1
            } else if cfg!(target_os = "macos")
                && allow_metal_2row
                && matches!(fmt, 5 | 6 | 7)
                && k % 256 == 0
                && (k / 256) <= 16
            {
                k / 256
            } else {
                0
            };
            if nb1_q6 || two_rows {
                groups = plan.rows.div_ceil(16);
            }
            let specs = [(0, fmt), (1, cb), (2, pb), (5, spec5), (6, two_rows as u32)];
            let use_specs = nb1_q6 || two_rows || spec5 > 0;
            let p = gpu.new_pipe(
                KQ_SPV,
                &[&codes, &params, q8, sa, out],
                8,
                256,
                if use_specs { &specs } else { &specs[..3] },
            )?;
            let pc = PcL4t { n_rows: plan.rows, n_blocks: (k / 256) as u32 };
            (p, bytemuck::bytes_of(&pc).to_vec())
        }
        Canonical::F16 | Canonical::Bf16 if k % 4 == 0 => {
            let one_row = plan.rows <= 264;
            if one_row {
                groups = plan.rows;
            }
            let is_f16 = plan.canonical == Canonical::F16;
            let p = crate::qwen4::pipe_q4_op7(
                gpu,
                crate::qwen4::Q4_OP_GEMV_BF16,
                1,
                &codes,
                x,
                out,
                &params,
                &params,
                &params,
                &params,
            )?;
            let push = crate::qwen4::q4_op_push(
                crate::qwen4::Q4_OP_GEMV_BF16,
                plan.rows,
                k,
                one_row as u32,
                is_f16 as u32,
                0,
                0.0,
                0.0,
            );
            (p, push)
        }
        Canonical::Iq2Xxs | Canonical::Iq2Xs | Canonical::Iq2S if cfg!(target_os = "macos") && k % 256 == 0 => {
            let fmt: u32 = match plan.canonical {
                Canonical::Iq2Xxs => 15,
                Canonical::Iq2Xs => 16,
                _ => 17,
            };
            let p = gpu.new_pipe(
                IQ3_SPV,
                &[&codes, &params, q8, sa, out, &tab],
                8,
                256,
                &[(0, fmt), (1, plan.cb), (2, plan.pb)],
            )?;
            let pc = PcL4t { n_rows: plan.rows, n_blocks: (k / 256) as u32 };
            (p, bytemuck::bytes_of(&pc).to_vec())
        }
        Canonical::Iq3Xxs | Canonical::Iq3S => {
            let fmt: u32 = if plan.canonical == Canonical::Iq3S { 19 } else { 18 };
            let p = gpu.new_pipe(
                IQ3_SPV,
                &[&codes, &params, q8, sa, out, &tab],
                8,
                256,
                &[(0, fmt), (1, plan.cb), (2, plan.pb)],
            )?;
            let pc = PcL4t { n_rows: plan.rows, n_blocks: (k / 256) as u32 };
            (p, bytemuck::bytes_of(&pc).to_vec())
        }
        Canonical::Nvfp4 if k % 64 == 0 => {
            let z_ids = gpu.alloc(4)?;
            gpu.write_buf(&z_ids, bytemuck::bytes_of(&0u32))?;
            let o_rw = gpu.alloc(4)?;
            gpu.write_buf(&o_rw, bytemuck::bytes_of(&1.0f32))?;
            let o_ws = gpu.alloc(4)?;
            gpu.write_buf(&o_ws, bytemuck::bytes_of(&1.0f32))?;
            let p = crate::inkling::pipe_nvfp4_id_m(
                gpu, 1, &codes, &params, q8, sa, &z_ids, &o_ws, &o_rw, out,
            )?;
            let pc = crate::inkling::PcNvfp4Id {
                n_rows: plan.rows,
                n_blocks64: k / 64,
                act_stride_u32: 0,
                sa_stride: 0,
                apply_rw: 0,
            };
            extra_keep.extend([z_ids, o_rw, o_ws]);
            (p, bytemuck::bytes_of(&pc).to_vec())
        }
        other if crate::qwen4::canonical_misc_fmt(other).is_some() => {
            let misc_fmt = crate::qwen4::canonical_misc_fmt(other).unwrap();
            let z_ids = gpu.alloc(4)?;
            gpu.write_buf(&z_ids, bytemuck::bytes_of(&0u32))?;
            let o_rw = gpu.alloc(4)?;
            gpu.write_buf(&o_rw, bytemuck::bytes_of(&1.0f32))?;
            let two_rows = cfg!(target_os = "macos")
                && allow_metal_2row
                && plan.rows >= 128
                && matches!(
                    other,
                    Canonical::Iq4Xs
                        | Canonical::Iq2S
                        | Canonical::Iq2Xs
                        | Canonical::Iq2Xxs
                        | Canonical::Iq1S
                        | Canonical::Iq1M
                );
            if two_rows {
                groups = plan.rows.div_ceil(16);
            }
            let p = crate::inkling::pipe_id_misc_m_tab_rows(
                gpu, misc_fmt, 1, two_rows, &codes, &params, q8, sa, &z_ids, &o_rw, out, &tab,
            )?;
            let nb = if matches!(other, Canonical::Bf16 | Canonical::F16) {
                k / 32
            } else {
                k / other.block_elems() as u32
            };
            let pc = crate::inkling::PcIdMisc {
                n_rows: plan.rows,
                n_blocks: nb,
                act_stride_u32: 0,
                sa_stride: 0,
                apply_rw: 0,
            };
            extra_keep.extend([z_ids, o_rw]);
            (p, bytemuck::bytes_of(&pc).to_vec())
        }
        _ => {
            let d1 = gpu.alloc(4)?;
            let d2 = gpu.alloc(4)?;
            let p = gpu.new_pipe(
                gemv_spv(),
                &[&codes, &params, x, out, &d1, &d2, &tab],
                12,
                256,
                &[(0, plan.fmt), (1, plan.cb), (2, plan.pb)],
            )?;
            let pc = Pc {
                n_rows: plan.rows,
                blocks_per_row: k / plan.we,
                weights_per_row: k,
            };
            extra_keep.extend([d1, d2]);
            (p, bytemuck::bytes_of(&pc).to_vec())
        }
    } };
    let mut keep = vec![codes, params, tab];
    keep.extend(extra_keep);
    Ok((
        pipe,
        MatvecMeta {
            name: plan.name.clone(),
            push,
            groups,
            keep,
        },
    ))
}

pub fn matvec_f32(
    gpu: &Gpu,
    sc: &Sidecar,
    plan: &Plan,
    x: &Buf,
    out: &Buf,
) -> Result<(Pipe, MatvecMeta)> {
    let e = sc
        .tensor(&plan.name)
        .ok_or_else(|| anyhow!("no tensor {} in sidecar", plan.name))?
        .clone();
    let codes = upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(&e))?;
    let params = if e.params_len > 0 {
        upload_sidecar_stream(gpu, sc, e.params_off, sc.params(&e))?
    } else {
        gpu.alloc(4)?
    };
    let tv = tables_u32();
    let tab = gpu.alloc(tv.len() as u64 * 4)?;
    gpu.write_buf(&tab, bytemuck::cast_slice(&tv))?;
    let d1 = gpu.alloc(4)?;
    let d2 = gpu.alloc(4)?;
    let pipe = gpu.new_pipe(
        gemv_spv(),
        &[&codes, &params, x, out, &d1, &d2, &tab],
        12,
        256,
        &[(0, plan.fmt), (1, plan.cb), (2, plan.pb)],
    )?;
    let pc = Pc {
        n_rows: plan.rows,
        blocks_per_row: plan.weights_per_row / plan.we,
        weights_per_row: plan.weights_per_row,
    };
    Ok((
        pipe,
        MatvecMeta {
            name: plan.name.clone(),
            push: bytemuck::bytes_of(&pc).to_vec(),
            groups: plan.rows.div_ceil(8),
            keep: vec![codes, params, tab, d1, d2],
        },
    ))
}

/// One pipeline per (q,k,v,gb,state,out) binding set; dispatch with
/// groups = 48 (one workgroup per v-head).
pub fn delta_pipe(gpu: &Gpu, q: &Buf, k: &Buf, v: &Buf, gb: &Buf, state: &Buf, out: &Buf) -> Result<Pipe> {
    gpu.new_pipe(DELTA_SPV, &[q, k, v, gb, state, out, out], 24, 128, &[])
}

pub fn delta_pipe_snap(gpu: &Gpu, q: &Buf, k: &Buf, v: &Buf, gb: &Buf, state: &Buf, out: &Buf, snap: &Buf) -> Result<Pipe> {
    gpu.new_pipe(DELTA_SPV, &[q, k, v, gb, state, out, snap], 24, 128, &[])
}
