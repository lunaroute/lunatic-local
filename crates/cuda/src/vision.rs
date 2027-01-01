//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a` Blackwell + `sm_121a` DGX Spark `GB10`)
//! Vision Encoder (`mmproj` & direct HF safetensors) supporting:
//! - **`Qwen3Vl`** (`Qwen4-35B-A3B`, `Qwen3.5` / `Qwen3.6` / `Qwen3.8`): 27L ViT (`E=1152, 16H×72D`,
//!   Vision 2D M-RoPE, 2×2 spatial merge, 2-layer GELU projector).
//! - **`Inkling2v`** (`Inkling-2-Mini`): 23L ViT (`E=1024, 16H×64D`, CLS + `pre_ln` + LayerScale +
//!   2D Normal RoPE + 2×2 patch merge + 2-layer exact-erf GELU projector).
//! - **`MuseGlimmer`** (`Meta Muse Glimmer 1.5 30B`): 50L ViT (`E=1536, 16H×96D`, `32×32` sparse
//!   window + full attention, zero-masked bilinear `pos_emb`, 1-indexed 2D NeoX RoPE, channel-major
//!   `2×2` pixel shuffle, 2-layer exact-erf GELU adapter + projection + weightless `perception_emb_norm`,
//!   loading either ModelOpt `MXFP8`/`W4A16_NVFP4`/`BF16` HF safetensors or GGUF `mmproj`).

use anyhow::{bail, ensure, Context as _, Result};
use gguf::Gguf;
use half::{bf16, f16};
use model::safetensors::{Dtype, Safetensors};
use model::vision::{
    has_tensor, preprocess_image_rgb8, read_f32_tensor, EncodedImage, VisionArch, VisionConfig,
};
use quant::{dequant_row, fp8_e4m3_to_f32, Canonical};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::cohere_asr::{alloc_buf, resolve_asr_device, upload_f32_buf};
use crate::params::AsrOpArgs;
use crate::qwen4::PinnedStage;
use crate::runtime::{Context, DeviceBuffer, Graph, GraphExec, Kernels, LaunchConfig, Stream};

const E2M1_VALS: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn fp8_lut() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    for (i, slot) in t.iter_mut().enumerate() {
        *slot = fp8_e4m3_to_f32(i as u8);
    }
    t
}

#[inline]
fn ue8m0_to_f32(e: u8) -> Result<f32> {
    if e == 0xFF {
        bail!("invalid UE8M0 NaN scale 0xFF");
    }
    Ok(if e == 0 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits((e as u32) << 23)
    })
}

/// F32 partial-plane scratch budget for Split-K (`split * N * M * 4` bytes). Only small token counts
/// split (their outputs are `N <= 1024` rows), so 48 MiB covers every vision matrix.
const VIT_SPLITK_BUDGET: usize = 48 << 20;

/// Fast (`< 1 ms`, zero weight mmap) check for a Muse Glimmer HF checkpoint directory with vision weights.
/// Returns `Ok(Some(text_config.hidden_size))` iff `config.json` declares
/// `vision_config.model_type == "muse_glimmer_vision"` and vision tensors exist on disk.
pub fn glimmer_hf_vision_proj_dim(dir: &Path) -> Result<Option<usize>> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(None);
    }
    let txt = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    let root: serde_json::Value =
        serde_json::from_str(&txt).with_context(|| format!("parse {}", cfg_path.display()))?;
    let Some(vcfg) = root.get("vision_config") else {
        return Ok(None);
    };
    if vcfg.get("model_type").and_then(|v| v.as_str()) != Some("muse_glimmer_vision") {
        return Ok(None);
    }
    let proj_dim = root
        .get("text_config")
        .and_then(|t| t.get("hidden_size"))
        .or_else(|| root.get("hidden_size"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    ensure!(proj_dim > 0, "muse_glimmer_vision config.json missing text_config.hidden_size");

    const REQ_A: &str = "model.vision_projection.weight";
    const REQ_B: &str = "model.vision_tower.patch_embedder.patch_embedding.weight";

    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let idx_txt = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let idx_root: serde_json::Value =
            serde_json::from_str(&idx_txt).context("parse model.safetensors.index.json")?;
        let Some(wmap) = idx_root.get("weight_map").and_then(|v| v.as_object()) else {
            return Ok(None);
        };
        let (Some(sa), Some(sb)) = (
            wmap.get(REQ_A).and_then(|v| v.as_str()),
            wmap.get(REQ_B).and_then(|v| v.as_str()),
        ) else {
            return Ok(None);
        };
        if dir.join(sa).is_file() && dir.join(sb).is_file() {
            return Ok(Some(proj_dim));
        }
        return Ok(None);
    }

    for cand in ["model-00001-of-00001.safetensors", "model.safetensors"] {
        let st_path = dir.join(cand);
        if st_path.is_file() {
            let mut f = File::open(&st_path).with_context(|| format!("open {}", st_path.display()))?;
            let mut len_b = [0u8; 8];
            if f.read_exact(&mut len_b).is_err() {
                return Ok(None);
            }
            let hlen = usize::try_from(u64::from_le_bytes(len_b)).context("safetensors header overflow")?;
            ensure!(hlen <= 64 * 1024 * 1024, "{}: header too large ({hlen})", st_path.display());
            let mut hbuf = vec![0u8; hlen];
            f.read_exact(&mut hbuf)
                .with_context(|| format!("read header {}", st_path.display()))?;
            let hdr: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&hbuf).context("parse safetensors header")?;
            if hdr.contains_key(REQ_A) && hdr.contains_key(REQ_B) {
                return Ok(Some(proj_dim));
            }
            return Ok(None);
        }
    }
    Ok(None)
}

fn open_glimmer_vision_safetensors(dir: &Path) -> Result<Safetensors> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let txt = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&txt).context("parse model.safetensors.index.json")?;
        let wmap = root
            .get("weight_map")
            .and_then(|v| v.as_object())
            .context("index.json missing weight_map")?;
        let mut files: Vec<String> = wmap
            .iter()
            .filter(|(k, _)| k.starts_with("model.vision_"))
            .filter_map(|(_, v)| v.as_str().map(str::to_string))
            .collect();
        files.sort();
        files.dedup();
        ensure!(!files.is_empty(), "no model.vision_* entries in {}", idx_path.display());
        let paths: Vec<PathBuf> = files.into_iter().map(|f| dir.join(f)).collect();
        return Safetensors::open_files(&paths);
    }
    Safetensors::open_dir(dir)
}

/// Dequantize an HF linear weight `<stem>.weight` (`[rows, cols]` in `BF16`/`F16`/`F32`, ModelOpt `MXFP8`,
/// or ModelOpt `W4A16_NVFP4`) into `dst[0..rows * k_pad]` as IEEE F16 bits, zero-padding `cols..k_pad`.
fn dequant_hf_rows_f16(
    st: &Safetensors,
    lut: &[f32; 256],
    stem: &str,
    rows: usize,
    cols: usize,
    dst: &mut [u16],
    k_pad: usize,
) -> Result<()> {
    ensure!(k_pad >= cols && dst.len() >= rows * k_pad, "bad dst shape for {stem}");
    let wname = format!("{stem}.weight");
    let (v, w_raw) = st.raw(&wname)?;
    match v.dtype {
        Dtype::F16 | Dtype::Bf16 | Dtype::F32 => {
            ensure!(v.shape == [rows, cols], "{wname}: expected [{rows}, {cols}], got {:?}", v.shape);
            match v.dtype {
                Dtype::F16 => {
                    parallel_row_chunks(dst, rows, k_pad, |start, sl| {
                        let n = sl.len() / k_pad;
                        for r in 0..n {
                            let out_r = &mut sl[r * k_pad..r * k_pad + cols];
                            let src_r = &w_raw[(start + r) * cols * 2..(start + r + 1) * cols * 2];
                            for (o, ch) in out_r.iter_mut().zip(src_r.chunks_exact(2)) {
                                *o = u16::from_le_bytes([ch[0], ch[1]]);
                            }
                        }
                        Ok(())
                    })?;
                }
                Dtype::Bf16 => {
                    parallel_row_chunks(dst, rows, k_pad, |start, sl| {
                        let n = sl.len() / k_pad;
                        for r in 0..n {
                            let out_r = &mut sl[r * k_pad..r * k_pad + cols];
                            let src_r = &w_raw[(start + r) * cols * 2..(start + r + 1) * cols * 2];
                            for (o, ch) in out_r.iter_mut().zip(src_r.chunks_exact(2)) {
                                let x = bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                                *o = f16::from_f32(x).to_bits();
                            }
                        }
                        Ok(())
                    })?;
                }
                Dtype::F32 => {
                    parallel_row_chunks(dst, rows, k_pad, |start, sl| {
                        let n = sl.len() / k_pad;
                        for r in 0..n {
                            let out_r = &mut sl[r * k_pad..r * k_pad + cols];
                            let src_r = &w_raw[(start + r) * cols * 4..(start + r + 1) * cols * 4];
                            for (o, ch) in out_r.iter_mut().zip(src_r.chunks_exact(4)) {
                                let x = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                                *o = f16::from_f32(x).to_bits();
                            }
                        }
                        Ok(())
                    })?;
                }
                _ => unreachable!(),
            }
        }
        Dtype::F8E4M3 => {
            ensure!(v.shape == [rows, cols], "{wname}: expected [{rows}, {cols}], got {:?}", v.shape);
            ensure!(cols % 32 == 0, "{wname}: MXFP8 cols {cols} must be divisible by 32");
            let sinv_name = format!("{stem}.weight_scale_inv");
            let (sv, s_raw) = st.raw(&sinv_name)?;
            let n_groups = cols / 32;
            ensure!(
                matches!(sv.dtype, Dtype::U8 | Dtype::F8E8M0) && sv.shape == [rows, n_groups],
                "{sinv_name}: expected U8/F8_E8M0 [{rows}, {n_groups}], got {:?} {:?}",
                sv.dtype,
                sv.shape
            );
            parallel_row_chunks(dst, rows, k_pad, |start, sl| {
                let n = sl.len() / k_pad;
                for r in 0..n {
                    let rr = start + r;
                    let out_r = &mut sl[r * k_pad..r * k_pad + cols];
                    let wr = &w_raw[rr * cols..(rr + 1) * cols];
                    let sr = &s_raw[rr * n_groups..(rr + 1) * n_groups];
                    for g in 0..n_groups {
                        let scale = ue8m0_to_f32(sr[g]).with_context(|| sinv_name.clone())?;
                        for j in 0..32 {
                            let code = wr[g * 32 + j];
                            ensure!((code & 0x7F) != 0x7F, "{wname}: FP8 E4M3 NaN byte 0x{code:02X}");
                            out_r[g * 32 + j] = f16::from_f32(lut[code as usize] * scale).to_bits();
                        }
                    }
                }
                Ok(())
            })?;
        }
        Dtype::U8 => {
            ensure!(cols % 16 == 0, "{wname}: NVFP4 cols {cols} must be divisible by 16");
            ensure!(
                v.shape == [rows, cols / 2],
                "{wname}: expected U8 [{rows}, {}], got {:?}",
                cols / 2,
                v.shape
            );
            let ws_name = format!("{stem}.weight_scale");
            let (wsv, ws_raw) = st.raw(&ws_name)?;
            let n_groups = cols / 16;
            ensure!(
                wsv.dtype == Dtype::F8E4M3 && wsv.shape == [rows, n_groups],
                "{ws_name}: expected F8_E4M3 [{rows}, {n_groups}], got {:?} {:?}",
                wsv.dtype,
                wsv.shape
            );
            let ws2_name = format!("{stem}.weight_scale_2");
            let ws2_vals = st.read_f32(&ws2_name)?;
            ensure!(ws2_vals.len() == 1, "{ws2_name}: expected scalar, got {} elems", ws2_vals.len());
            let ws2 = ws2_vals[0];
            ensure!(ws2.is_finite() && ws2 > 0.0, "{ws2_name}: invalid global scale {ws2}");
            let half_cols = cols / 2;
            parallel_row_chunks(dst, rows, k_pad, |start, sl| {
                let n = sl.len() / k_pad;
                for r in 0..n {
                    let rr = start + r;
                    let out_r = &mut sl[r * k_pad..r * k_pad + cols];
                    let wr = &w_raw[rr * half_cols..(rr + 1) * half_cols];
                    let sr = &ws_raw[rr * n_groups..(rr + 1) * n_groups];
                    for g in 0..n_groups {
                        let sc_code = sr[g];
                        ensure!((sc_code & 0x7F) != 0x7F, "{ws_name}: FP8 E4M3 NaN scale 0x{sc_code:02X}");
                        let sc = lut[sc_code as usize] * ws2;
                        for b in 0..8 {
                            let packed = wr[g * 8 + b];
                            let nib0 = (packed & 0xF) as usize;
                            let nib1 = (packed >> 4) as usize;
                            let c0 = g * 16 + 2 * b;
                            out_r[c0] = f16::from_f32(E2M1_VALS[nib0] * sc).to_bits();
                            out_r[c0 + 1] = f16::from_f32(E2M1_VALS[nib1] * sc).to_bits();
                        }
                    }
                }
                Ok(())
            })?;
        }
        other => bail!("{wname}: unsupported vision linear dtype {other:?}"),
    }
    Ok(())
}

/// Reusable page-locked staging for vision weight uploads (one `cuMemHostAlloc` per load).
///
/// `DeviceBuffer::write` is a synchronous pageable `cuMemcpyHtoD_v2` (~0.9 GB/s: 4.2 s for the
/// 3.74 GiB Glimmer ViT on an RTX 3090); an async copy from cached pinned memory reaches PCIe
/// speed (~0.4 s). The staging buffer is allocated once and reused for every matrix.
struct VitUploader {
    stage: Option<crate::runtime::PinnedStaging>,
}

impl VitUploader {
    fn new() -> Self {
        Self { stage: None }
    }

    fn upload(
        &mut self,
        keep: &mut Vec<DeviceBuffer>,
        ctx: &Context,
        stream: &Stream,
        data: &[u8],
    ) -> Result<usize> {
        let i = alloc_buf(keep, ctx, data.len())?;
        if data.is_empty() {
            return Ok(i);
        }
        const CHUNK: usize = 32 << 20;
        let need = data.len().min(CHUNK);
        if self.stage.as_ref().is_none_or(|s| s.len() < need) {
            self.stage = Some(crate::runtime::PinnedStaging::alloc(ctx, need)?);
        }
        let stage = self.stage.as_mut().unwrap();
        let mut off = 0usize;
        for chunk in data.chunks(CHUNK) {
            stage.as_mut_slice()[..chunk.len()].copy_from_slice(chunk);
            // SAFETY: synchronized before `stage` is rewritten for the next chunk or dropped.
            unsafe { keep[i].write_from_ptr_async(off, stage.as_ptr(), chunk.len(), stream)? };
            stream.synchronize()?;
            off += chunk.len();
        }
        Ok(i)
    }
}

/// W8A8 `IMMA.16832` ViT GEMMs (per-channel int8 weights, per-token int8 activations) are **on by
/// default** on every CUDA target with int8 tensor cores (`sm.has_imma_s8()`): 1.3-1.5x faster
/// encode and ~1.8 GiB less ViT VRAM for a slightly lossy activation quantization (`~0.9998` cosine
/// on the toy checkpoint; identical or re-worded same-fact answers on the real model). Set
/// `LUNATIC_VISION_Q8=0` for the exact FP16 path.
fn vision_q8_enabled(sm: crate::runtime::Sm) -> bool {
    let off = matches!(
        std::env::var("LUNATIC_VISION_Q8").ok().as_deref().map(str::trim),
        Some("0" | "false" | "no" | "off")
    );
    !off && sm.has_imma_s8()
}

/// Host F16 matrix `[rows, cols]` -> per-row int8 codes + f32 scale (`d = amax / 127`,
/// `q = rn(v / d)` clamped to +-127), the weight layout of the `vit_gemm_imma32_q8_*` kernels.
fn f16_mat_to_q8row(bits: &[u16], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    // f16 -> f32 lookup table (256 KiB) + bitwise |amax| (f16 magnitudes order as `bits & 0x7FFF`), so
    // each element is converted once: ~1.85B elements on a Q8_0 `mmproj` load stay sub-second.
    let mut lut = vec![0f32; 65536];
    for (i, v) in lut.iter_mut().enumerate() {
        *v = f16::from_bits(i as u16).to_f32();
    }
    let mut codes = vec![0i8; rows * cols];
    let mut scales = vec![0f32; rows];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 16);
    let chunk = rows.div_ceil(threads).max(1);
    let lut = &lut;
    std::thread::scope(|s| {
        for (ri, (cchunk, schunk)) in
            codes.chunks_mut(chunk * cols).zip(scales.chunks_mut(chunk)).enumerate()
        {
            let r0 = ri * chunk;
            let nrows = cchunk.len() / cols;
            let src = &bits[r0 * cols..(r0 + nrows) * cols];
            s.spawn(move || {
                for r in 0..nrows {
                    let row = &src[r * cols..(r + 1) * cols];
                    let mut bits_max = 0u16;
                    for &b in row {
                        bits_max = bits_max.max(b & 0x7FFF);
                    }
                    let amax = if bits_max < 0x7C00 { lut[bits_max as usize] } else { 0.0 };
                    let d = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let out = &mut cchunk[r * cols..(r + 1) * cols];
                    for (o, &b) in out.iter_mut().zip(row.iter()) {
                        *o = (lut[b as usize] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                    schunk[r] = d;
                }
            });
        }
    });
    (codes, scales)
}

/// Upload one vision weight matrix: F16 padded (`q8 = false`), or per-row Q8 codes + f32 scales
/// (`q8 = true`, recording the codes -> scales buffer pair for `launch_gemm`).
#[allow(clippy::too_many_arguments)]
fn emit_weight(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    up: &mut VitUploader,
    stream: &Stream,
    f16_host: &[u16],
    rows_pad: usize,
    k_pad: usize,
    q8: bool,
    pairs: &mut Vec<(usize, usize)>,
) -> Result<usize> {
    if q8 {
        let (codes, scales) = f16_mat_to_q8row(f16_host, rows_pad, k_pad);
        let ci = up.upload(keep, ctx, stream, bytemuck::cast_slice(&codes))?;
        let si = up.upload(keep, ctx, stream, bytemuck::cast_slice(&scales))?;
        pairs.push((ci, si));
        Ok(ci)
    } else {
        up.upload(keep, ctx, stream, bytemuck::cast_slice(f16_host))
    }
}

fn upload_hf_mat_f16(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    up: &mut VitUploader,
    stream: &Stream,
    st: &Safetensors,
    lut: &[f32; 256],
    stem: &str,
    rows: usize,
    cols: usize,
    k_pad: usize,
    rows_pad: usize,
    q8: bool,
    pairs: &mut Vec<(usize, usize)>,
) -> Result<usize> {
    let rows_pad = rows_pad.max(rows);
    let mut f16_dst = vec![0u16; rows_pad * k_pad];
    dequant_hf_rows_f16(st, lut, stem, rows, cols, &mut f16_dst, k_pad)?;
    emit_weight(keep, ctx, up, stream, &f16_dst, rows_pad, k_pad, q8, pairs)
}


/// Run `f(row_start, dst_rows)` over row chunks of `dst` (stride `k_pad`) on scoped worker threads.
/// The vision tower uploads ~1.9B F16 elements on load; per-row dequant/copy is the load bottleneck
/// (a 3090 host spent 10.4 s on a Q8_0 `mmproj` vs 0.3 s of PCIe upload).
fn parallel_row_chunks(
    dst: &mut [u16],
    rows: usize,
    k_pad: usize,
    f: impl Fn(usize, &mut [u16]) -> Result<()> + Sync,
) -> Result<()> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 16);
    if threads <= 1 || rows < 64 {
        return f(0, &mut dst[..rows * k_pad]);
    }
    let chunk = rows.div_ceil(threads).max(1);
    let f = &f;
    let mut err: Option<anyhow::Error> = None;
    std::thread::scope(|s| {
        let handles: Vec<_> = dst[..rows * k_pad]
            .chunks_mut(chunk * k_pad)
            .enumerate()
            .map(|(i, sl)| {
                let start = i * chunk;
                s.spawn(move || f(start, sl))
            })
            .collect();
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if err.is_none() {
                        err = Some(e);
                    }
                }
                Err(_) => {
                    if err.is_none() {
                        err = Some(anyhow::anyhow!("vision weight dequant worker panicked"));
                    }
                }
            }
        }
    });
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Decode a GGUF 2D matrix `[cols, rows]` into F16 bits `[rows, k_pad]`, preserving exact F16 bits when native F16.
fn read_gguf_rows_f16(
    g: &Gguf,
    name: &str,
    rows: usize,
    cols: usize,
    dst: &mut [u16],
    k_pad: usize,
) -> Result<()> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("mmproj missing {name}"))?;
    let tk = t.dims[0] as usize;
    let tr = t.dims.get(1).copied().unwrap_or(1) as usize;
    ensure!(tk == cols && tr == rows, "{name}: expected dims [{cols}, {rows}], got [{tk}, {tr}]");
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let raw = g.tensor_bytes(name)?;
    if canon == Canonical::F16 {
        return parallel_row_chunks(dst, rows, k_pad, |start, sl| {
            let n = sl.len() / k_pad;
            if k_pad == cols {
                let r0 = start * cols * 2;
                for (o, ch) in sl.iter_mut().zip(raw[r0..r0 + n * cols * 2].chunks_exact(2)) {
                    *o = u16::from_le_bytes([ch[0], ch[1]]);
                }
            } else {
                for r in 0..n {
                    let src_r = &raw[(start + r) * cols * 2..(start + r + 1) * cols * 2];
                    let out_r = &mut sl[r * k_pad..r * k_pad + cols];
                    for (o, ch) in out_r.iter_mut().zip(src_r.chunks_exact(2)) {
                        *o = u16::from_le_bytes([ch[0], ch[1]]);
                    }
                }
            }
            Ok(())
        });
    }
    // Per-row parallel dequant when rows are whole quantization blocks (all vision matrices' cols are).
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    if be > 0 && bb > 0 && cols % be == 0 && raw.len() == rows * (cols / be) * bb {
        let row_bytes = (cols / be) * bb;
        return parallel_row_chunks(dst, rows, k_pad, |start, sl| {
            let n = sl.len() / k_pad;
            let mut f32_buf = vec![0.0f32; cols * n];
            dequant_row(canon, &raw[start * row_bytes..(start + n) * row_bytes], &mut f32_buf);
            for r in 0..n {
                let out_r = &mut sl[r * k_pad..r * k_pad + cols];
                for (o, &v) in out_r.iter_mut().zip(&f32_buf[r * cols..(r + 1) * cols]) {
                    *o = f16::from_f32(v).to_bits();
                }
            }
            Ok(())
        });
    }
    let mut f32_src = vec![0.0f32; cols * rows];
    dequant_row(canon, raw, &mut f32_src);
    for r in 0..rows {
        for j in 0..cols {
            dst[r * k_pad + j] = f16::from_f32(f32_src[r * cols + j]).to_bits();
        }
    }
    Ok(())
}

/// Unpermute GGUF's interleaved RoPE rows `(2*k, 2*k+1)` back to NeoX half-split `(k, k + d_head/2)`.
fn unpermute_interleaved_to_neox<T: Copy>(
    src: &[T],
    dst: &mut [T],
    n_head: usize,
    d_head: usize,
    row_stride: usize,
) {
    let half = d_head / 2;
    for h in 0..n_head {
        for k in 0..half {
            let gguf_r0 = (h * d_head + 2 * k) * row_stride;
            let gguf_r1 = (h * d_head + 2 * k + 1) * row_stride;
            let neox_r0 = (h * d_head + k) * row_stride;
            let neox_r1 = (h * d_head + k + half) * row_stride;
            dst[neox_r0..neox_r0 + row_stride].copy_from_slice(&src[gguf_r0..gguf_r0 + row_stride]);
            dst[neox_r1..neox_r1 + row_stride].copy_from_slice(&src[gguf_r1..gguf_r1 + row_stride]);
        }
    }
}

/// Upload a 2D weight matrix `[K, M]` (GGUF dims `[k, rows]`) as packed F16, zero-padding to `(k_pad, rows_pad)`.
/// Uses raw byte row-copy when the source tensor is already F16 (avoiding F16->F32->F16 roundtrip).
fn upload_vit_mat_f16(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    up: &mut VitUploader,
    stream: &Stream,
    g: &Gguf,
    name: &str,
    k_pad: usize,
    rows_pad: usize,
    q8: bool,
    pairs: &mut Vec<(usize, usize)>,
) -> Result<usize> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("mmproj missing {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let raw = g.tensor_bytes(name)?;
    if canon == Canonical::F16 && !q8 {
        if k == k_pad && rows == rows_pad {
            return up.upload(keep, ctx, stream, raw);
        }
        let mut dst = vec![0u8; rows_pad * k_pad * 2];
        if k == k_pad {
            dst[..rows * k * 2].copy_from_slice(&raw[..rows * k * 2]);
        } else {
            let src_stride = k * 2;
            let dst_stride = k_pad * 2;
            for r in 0..rows {
                dst[r * dst_stride..r * dst_stride + src_stride]
                    .copy_from_slice(&raw[r * src_stride..(r + 1) * src_stride]);
            }
        }
        return up.upload(keep, ctx, stream, &dst);
    }
    let rows_pad = rows_pad.max(rows);
    let mut f16_dst = vec![0u16; rows_pad * k_pad];
    read_gguf_rows_f16(g, name, rows, k, &mut f16_dst, k_pad)?;
    emit_weight(keep, ctx, up, stream, &f16_dst, rows_pad, k_pad, q8, pairs)
}

fn upload_f32_pad_buf(
    keep: &mut Vec<DeviceBuffer>,
    ctx: &Context,
    data: &[f32],
    pad_len: usize,
) -> Result<usize> {
    let mut v = vec![0.0f32; pad_len.max(data.len()).max(1)];
    v[..data.len()].copy_from_slice(data);
    upload_f32_buf(keep, ctx, &v)
}

enum VitQkvCuda {
    Fused { w: usize, b: usize },
    Split { wq: usize, bq: usize, wk: usize, bk: usize, wv: usize, bv: usize },
}

struct VitLayerCuda {
    ln1_w: usize,
    ln1_b: usize,
    qkv: VitQkvCuda,
    wo: usize,
    wo_b: usize,
    ls1: Option<usize>,
    ln2_w: usize,
    ln2_b: usize,
    up_w: usize,
    up_b: usize,
    dn_w: usize,
    dn_b: usize,
    ls2: Option<usize>,
}

pub struct VisionEncoderCuda {
    pub cfg: VisionConfig,
    pub gpu_mem_bytes: u64,
    pub device_name: String,

    max_pos: usize,
    max_rgb_bytes: usize,
    alloc_pos: usize,
    alloc_merged: usize,
    alloc_rgb_bytes: usize,
    k_patch_pad: usize,
    d_pad: usize,
    adapter_dim_pad: usize,
    pos_side: usize,
    has_cls: bool,

    _ctx: Context,
    stream: Stream,
    kernels: Kernels,
    keep: Vec<DeviceBuffer>,
    h_rgb: PinnedStage,
    h_mm_out: PinnedStage,

    // Static weights & GPU preprocessing tables
    i_pos_embd: usize,
    i_cls_embd: Option<usize>,
    i_norm_params: usize,
    i_patch_w: usize,
    i_patch_b: Option<usize>,
    pre_ln: Option<(usize, usize)>,
    layers: Vec<VitLayerCuda>,
    post_ln: Option<(usize, usize)>,
    i_mm0_w: usize,
    i_mm0_b: Option<usize>,
    i_mm1_w: usize,
    i_mm1_b: Option<usize>,
    i_mm2_w: Option<usize>,
    i_mm2_b: Option<usize>,

    // Scratch buffers (may grow dynamically on demand for `MuseGlimmer` up to `max_pos = 16,384`)
    i_rgb_u8: usize,
    i_h: usize,             // [alloc_pos, E] F32
    i_xn_f16: usize,        // F16 activation buffer A
    i_big_f16: usize,       // F16 activation buffer B (3*E / 4*E / ff_pad)
    i_q: usize,             // [H, alloc_pos, d_pad] F16
    i_k: usize,             // [H, alloc_pos, d_pad] F16
    i_v: usize,             // [H, alloc_pos, d_pad] F16
    i_mid_f16: usize,       // F16 activation buffer C
    i_sub_f32: usize,       // [alloc_pos, E] F32
    i_k_f16: Option<usize>, // Inkling2v split K [alloc_pos, E] F16
    i_v_f16: Option<usize>, // Inkling2v split V [alloc_pos, E] F16
    i_pos_2d: usize,        // [alloc_pos * 2] u32 (or `perm [alloc_pos]` for MuseGlimmer)
    i_inv_perm: Option<usize>,
    i_seg_bounds: Option<usize>,
    i_mm_out: usize,        // [alloc_merged, proj_dim] F32
    i_partial_f32: usize,   // [VIT_SPLITK_BUDGET / 4] F32 Split-K partial planes
    i_x_q8: Option<usize>,  // [alloc_pos, q8_k_max] int8 activation codes (W8A8 mode)
    i_x_s: Option<usize>,   // [alloc_pos] f32 activation scales (one per token row)
    q8_k_max: usize,        // widest GEMM K (activation scratch stride)
    q8_w_scales: HashMap<usize, usize>, // weight codes buffer -> scales buffer (W8A8 mode)

    // Per-(rw, rh, nx_p, ny_p) CUDA Graph cache
    graphs: HashMap<(usize, usize, usize, usize), GraphExec>,
    /// Bounded LRU cache of encoded image embeddings keyed by `(len, fnv1a_64, salted_fnv1a_64)`.
    /// Eliminates redundant PNG/JPEG decode + 50L ViT encode on multi-turn chats and `/v1/decisions`.
    img_cache: Vec<((usize, u64, u64), EncodedImage)>,
}

struct ScratchSizes {
    xn_bytes: usize,
    big_bytes: usize,
    mid_bytes: usize,
    qkv_head_bytes: usize,
    h_bytes: usize,
    mm_out_bytes: usize,
}

fn compute_scratch_sizes(
    cfg: &VisionConfig,
    cap_pos: usize,
    cap_merged: usize,
    k_patch_pad: usize,
    d_pad: usize,
    adapter_dim_pad: usize,
) -> ScratchSizes {
    let e = cfg.n_embd;
    let nh = cfg.n_head;
    let ff_pad = cfg.n_ff_pad;
    let m_dim = e * cfg.n_merge * cfg.n_merge;
    let xn_elems = (cap_pos * e.max(k_patch_pad)).max(cap_merged * m_dim.max(adapter_dim_pad));
    let big_elems = (cap_pos * (3 * e).max(ff_pad)).max(cap_merged * m_dim.max(adapter_dim_pad));
    let mid_elems =
        (cap_pos * e.max(ff_pad)).max(cap_merged * m_dim.max(adapter_dim_pad).max(cfg.proj_dim));
    ScratchSizes {
        xn_bytes: xn_elems * 2,
        big_bytes: big_elems * 2,
        mid_bytes: mid_elems * 2,
        qkv_head_bytes: nh * cap_pos * d_pad * 2,
        h_bytes: cap_pos * e * 4,
        mm_out_bytes: cap_merged * cfg.proj_dim * 4,
    }
}

impl VisionEncoderCuda {
    /// Open either a Muse Glimmer HF checkpoint directory or a `.gguf` `mmproj` file.
    pub fn open(mmproj_path: &Path, device_ordinal: Option<usize>) -> Result<Self> {
        if mmproj_path.is_dir() {
            return Self::open_glimmer_hf(mmproj_path, device_ordinal);
        }
        let t0 = Instant::now();
        let dev = resolve_asr_device(device_ordinal)?;
        let device_name = dev.name()?;
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let mut up = VitUploader::new();
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let q8 = vision_q8_enabled(sm);
        let mut q8_pairs: Vec<(usize, usize)> = Vec::new();

        let g = Gguf::open(mmproj_path)
            .with_context(|| format!("open mmproj {}", mmproj_path.display()))?;
        let cfg = VisionConfig::from_gguf(&g)?;
        cfg.validate_contract(&g)?;
        ensure!(
            matches!(cfg.d_head, 64 | 72 | 96),
            "VisionEncoderCuda expects d_head in {{64, 72, 96}}, got {}",
            cfg.d_head
        );
        ensure!(cfg.n_embd % 32 == 0, "n_embd {} must be divisible by 32", cfg.n_embd);

        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let d_pad = match cfg.d_head {
            64 => 64usize,
            72 => 80usize,
            96 => 96usize,
            _ => unreachable!(),
        };
        let ff_pad = cfg.n_ff_pad;
        let m_dim = e * cfg.n_merge * cfg.n_merge;
        let adapter_dim_pad = cfg.adapter_dim.max(1).next_multiple_of(32);

        let (max_pos, max_rgb_bytes, alloc_pos) = match cfg.arch {
            VisionArch::Qwen3Vl => {
                // Grow on demand up to the projector's `image_max_pixels` (pplx-decider-v4 allows
                // 1.6 MP = 6,400 patches); existing 768x768 projectors keep their footprint.
                let base = (768 / cfg.patch_size) * (768 / cfg.patch_size);
                let mp = (cfg.max_pixels / (cfg.patch_size * cfg.patch_size)).max(base);
                (mp, cfg.max_pixels * 3 + 4096, base)
            }
            VisionArch::Inkling2v => {
                let mp = (920 / cfg.patch_size) * (920 / cfg.patch_size) + 1;
                (mp, (920 * 920) * 3 + 4096, mp)
            }
            VisionArch::MuseGlimmer => {
                let mp = cfg.max_image_tokens.max(1) * cfg.n_merge * cfg.n_merge;
                let init_p = mp.min(1024);
                (mp, cfg.max_pixels * 3 + 4096, init_p)
            }
        };
        let alloc_merged = alloc_pos / (cfg.n_merge * cfg.n_merge) + 1;
        let alloc_rgb_bytes = if cfg.arch == VisionArch::MuseGlimmer {
            (alloc_pos * cfg.patch_size * cfg.patch_size * 3 + 4096).min(max_rgb_bytes)
        } else {
            max_rgb_bytes
        };

        // Patch conv weights (sum w0 + w1 for temporal patch conv on still images)
        let mut patch_w = read_f32_tensor(&g, "v.patch_embd.weight")?;
        if has_tensor(&g, "v.patch_embd.weight.1") {
            let w1 = read_f32_tensor(&g, "v.patch_embd.weight.1")?;
            for (a, b) in patch_w.iter_mut().zip(w1.iter()) {
                *a += *b;
            }
        }
        let patch_b = if has_tensor(&g, "v.patch_embd.bias") {
            Some(read_f32_tensor(&g, "v.patch_embd.bias")?)
        } else {
            None
        };
        let pos_embd = read_f32_tensor(&g, "v.position_embd.weight")?;
        let pos_tokens = pos_embd.len() / e;
        let pos_side = if cfg.arch == VisionArch::MuseGlimmer {
            ensure!(
                cfg.pos_emb_h * cfg.pos_emb_w == pos_tokens,
                "MuseGlimmer v.position_embd.weight tokens {pos_tokens} != {}x{}",
                cfg.pos_emb_h,
                cfg.pos_emb_w
            );
            cfg.pos_emb_w
        } else {
            let s = (pos_tokens as f64).sqrt().round() as usize;
            ensure!(s * s == pos_tokens, "non-square v.position_embd.weight: {pos_tokens}");
            s
        };
        let cls_embd = if has_tensor(&g, "v.class_embd") {
            let mut c = read_f32_tensor(&g, "v.class_embd")?;
            if has_tensor(&g, "v.class_position_embd.weight") {
                let cp = read_f32_tensor(&g, "v.class_position_embd.weight")?;
                for (a, b) in c.iter_mut().zip(cp.iter()) {
                    *a += *b;
                }
            }
            if let Some(ref pb) = patch_b {
                for (a, b) in c.iter_mut().zip(pb.iter()) {
                    *a -= *b;
                }
            }
            Some(c)
        } else {
            None
        };
        let has_cls = cls_embd.is_some();

        let k_patch = 3 * cfg.patch_size * cfg.patch_size;
        let k_patch_pad = k_patch.next_multiple_of(32);
        let mut pw_f16 = vec![0u16; e * k_patch_pad];
        for o in 0..e {
            for j in 0..k_patch {
                pw_f16[o * k_patch_pad + j] = f16::from_f32(patch_w[o * k_patch + j]).to_bits();
            }
        }

        let norm_params: [f32; 6] = [
            1.0 / (255.0 * cfg.image_std[0]),
            1.0 / (255.0 * cfg.image_std[1]),
            1.0 / (255.0 * cfg.image_std[2]),
            -cfg.image_mean[0] / cfg.image_std[0],
            -cfg.image_mean[1] / cfg.image_std[1],
            -cfg.image_mean[2] / cfg.image_std[2],
        ];

        let mut keep = Vec::new();
        let i_pos_embd = upload_f32_buf(&mut keep, &ctx, &pos_embd)?;
        let i_cls_embd = cls_embd
            .as_ref()
            .map(|c| upload_f32_buf(&mut keep, &ctx, c))
            .transpose()?;
        let i_norm_params = upload_f32_buf(&mut keep, &ctx, &norm_params)?;
        let i_patch_w = emit_weight(&mut keep, &ctx, &mut up, &stream, &pw_f16, e, k_patch_pad, q8, &mut q8_pairs)?;
        let i_patch_b = patch_b
            .as_ref()
            .map(|pb| upload_f32_pad_buf(&mut keep, &ctx, pb, e))
            .transpose()?;
        let pre_ln = if has_tensor(&g, "v.pre_ln.weight") {
            Some((
                upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, "v.pre_ln.weight")?, e)?,
                upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, "v.pre_ln.bias")?, e)?,
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut tmp_qkv_src = if cfg.arch == VisionArch::MuseGlimmer {
            vec![0u16; e * e]
        } else {
            Vec::new()
        };
        for il in 0..cfg.n_layer {
            if std::env::var_os("LUNATIC_PROFILE_VISION").is_some() && il % 10 == 0 {
                eprintln!("  [vision load] layer {il} at {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            let pfx = |s: &str| format!("v.blk.{il}.{s}");
            let ln1_w = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ln1.weight"))?, e)?;
            let ln1_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ln1.bias"))?, e)?;
            let qkv = if cfg.arch == VisionArch::MuseGlimmer {
                let mut qkv_w = vec![0u16; 3 * e * e];
                let mut qkv_b = vec![0.0f32; 3 * e];
                if has_tensor(&g, &pfx("attn_qkv.weight")) {
                    let mut raw_all = vec![0u16; 3 * e * e];
                    read_gguf_rows_f16(&g, &pfx("attn_qkv.weight"), 3 * e, e, &mut raw_all, e)?;
                    unpermute_interleaved_to_neox(&raw_all[0..e * e], &mut qkv_w[0..e * e], nh, cfg.d_head, e);
                    unpermute_interleaved_to_neox(
                        &raw_all[e * e..2 * e * e],
                        &mut qkv_w[e * e..2 * e * e],
                        nh,
                        cfg.d_head,
                        e,
                    );
                    qkv_w[2 * e * e..3 * e * e].copy_from_slice(&raw_all[2 * e * e..3 * e * e]);
                    let b_all = read_f32_tensor(&g, &pfx("attn_qkv.bias"))?;
                    unpermute_interleaved_to_neox(&b_all[0..e], &mut qkv_b[0..e], nh, cfg.d_head, 1);
                    unpermute_interleaved_to_neox(&b_all[e..2 * e], &mut qkv_b[e..2 * e], nh, cfg.d_head, 1);
                    qkv_b[2 * e..3 * e].copy_from_slice(&b_all[2 * e..3 * e]);
                } else {
                    read_gguf_rows_f16(&g, &pfx("attn_q.weight"), e, e, &mut tmp_qkv_src, e)?;
                    unpermute_interleaved_to_neox(&tmp_qkv_src, &mut qkv_w[0..e * e], nh, cfg.d_head, e);
                    read_gguf_rows_f16(&g, &pfx("attn_k.weight"), e, e, &mut tmp_qkv_src, e)?;
                    unpermute_interleaved_to_neox(&tmp_qkv_src, &mut qkv_w[e * e..2 * e * e], nh, cfg.d_head, e);
                    read_gguf_rows_f16(&g, &pfx("attn_v.weight"), e, e, &mut qkv_w[2 * e * e..3 * e * e], e)?;

                    let bq = read_f32_tensor(&g, &pfx("attn_q.bias"))?;
                    let bk = read_f32_tensor(&g, &pfx("attn_k.bias"))?;
                    let bv = read_f32_tensor(&g, &pfx("attn_v.bias"))?;
                    unpermute_interleaved_to_neox(&bq, &mut qkv_b[0..e], nh, cfg.d_head, 1);
                    unpermute_interleaved_to_neox(&bk, &mut qkv_b[e..2 * e], nh, cfg.d_head, 1);
                    qkv_b[2 * e..3 * e].copy_from_slice(&bv);
                }
                VitQkvCuda::Fused {
                    w: emit_weight(&mut keep, &ctx, &mut up, &stream, &qkv_w, 3 * e, e, q8, &mut q8_pairs)?,
                    b: upload_f32_pad_buf(&mut keep, &ctx, &qkv_b, 3 * e)?,
                }
            } else if has_tensor(&g, &pfx("attn_qkv.weight")) {
                VitQkvCuda::Fused {
                    w: upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, &pfx("attn_qkv.weight"), e, 3 * e, q8, &mut q8_pairs)?,
                    b: upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_qkv.bias"))?, 3 * e)?,
                }
            } else {
                VitQkvCuda::Split {
                    wq: upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, &pfx("attn_q.weight"), e, e, q8, &mut q8_pairs)?,
                    bq: upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_q.bias"))?, e)?,
                    wk: upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, &pfx("attn_k.weight"), e, e, q8, &mut q8_pairs)?,
                    bk: upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_k.bias"))?, e)?,
                    wv: upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, &pfx("attn_v.weight"), e, e, q8, &mut q8_pairs)?,
                    bv: upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_v.bias"))?, e)?,
                }
            };
            let wo = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, &pfx("attn_out.weight"), e, e, q8, &mut q8_pairs)?;
            let wo_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("attn_out.bias"))?, e)?;
            let ls1 = if has_tensor(&g, &pfx("ls1.weight")) {
                Some(upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ls1.weight"))?, e)?)
            } else {
                None
            };
            let ln2_w = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ln2.weight"))?, e)?;
            let ln2_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ln2.bias"))?, e)?;
            let up_w = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, &pfx("ffn_up.weight"), e, ff_pad, q8, &mut q8_pairs)?;
            let up_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ffn_up.bias"))?, ff_pad)?;
            let dn_w = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, &pfx("ffn_down.weight"), ff_pad, e, q8, &mut q8_pairs)?;
            let dn_b = upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ffn_down.bias"))?, e)?;
            let ls2 = if has_tensor(&g, &pfx("ls2.weight")) {
                Some(upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, &pfx("ls2.weight"))?, e)?)
            } else {
                None
            };
            layers.push(VitLayerCuda {
                ln1_w, ln1_b, qkv, wo, wo_b, ls1, ln2_w, ln2_b, up_w, up_b, dn_w, dn_b, ls2,
            });
        }

        let post_ln = if has_tensor(&g, "v.post_ln.weight") {
            Some((
                upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, "v.post_ln.weight")?, e)?,
                upload_f32_pad_buf(&mut keep, &ctx, &read_f32_tensor(&g, "v.post_ln.bias")?, e)?,
            ))
        } else {
            None
        };

        let (i_mm0_w, i_mm0_b, i_mm1_w, i_mm1_b, i_mm2_w, i_mm2_b) = match cfg.arch {
            VisionArch::Qwen3Vl => {
                let w0 = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, "mm.0.weight", m_dim, m_dim, q8, &mut q8_pairs)?;
                let b0 = has_tensor(&g, "mm.0.bias")
                    .then(|| read_f32_tensor(&g, "mm.0.bias"))
                    .transpose()?
                    .map(|v| upload_f32_pad_buf(&mut keep, &ctx, &v, m_dim))
                    .transpose()?;
                let w1 = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, "mm.2.weight", m_dim, cfg.proj_dim, q8, &mut q8_pairs)?;
                let b1 = has_tensor(&g, "mm.2.bias")
                    .then(|| read_f32_tensor(&g, "mm.2.bias"))
                    .transpose()?
                    .map(|v| upload_f32_pad_buf(&mut keep, &ctx, &v, cfg.proj_dim))
                    .transpose()?;
                (w0, b0, w1, b1, None, None)
            }
            VisionArch::Inkling2v => {
                let w0 = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, "mm.1.weight", m_dim, m_dim, q8, &mut q8_pairs)?;
                let w1 = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, "mm.2.weight", m_dim, cfg.proj_dim, q8, &mut q8_pairs)?;
                (w0, None, w1, None, None, None)
            }
            VisionArch::MuseGlimmer => {
                let (fc2_w_name, fc2_b_name, proj_w_name, proj_b_name) = if has_tensor(&g, "mm.1.weight") {
                    ("mm.1.weight", "mm.1.bias", "mm.2.weight", "mm.2.bias")
                } else if has_tensor(&g, "mm.model.projection.weight") {
                    ("mm.2.weight", "mm.2.bias", "mm.model.projection.weight", "mm.model.projection.bias")
                } else {
                    ("mm.2.weight", "mm.2.bias", "mm.4.weight", "mm.4.bias")
                };
                let w0 = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, "mm.0.weight", m_dim, adapter_dim_pad, q8, &mut q8_pairs)?;
                let b0 = has_tensor(&g, "mm.0.bias")
                    .then(|| read_f32_tensor(&g, "mm.0.bias"))
                    .transpose()?
                    .map(|v| upload_f32_pad_buf(&mut keep, &ctx, &v, adapter_dim_pad))
                    .transpose()?;
                let w1 = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, fc2_w_name, adapter_dim_pad, adapter_dim_pad, q8, &mut q8_pairs)?;
                let b1 = has_tensor(&g, fc2_b_name)
                    .then(|| read_f32_tensor(&g, fc2_b_name))
                    .transpose()?
                    .map(|v| upload_f32_pad_buf(&mut keep, &ctx, &v, adapter_dim_pad))
                    .transpose()?;
                let w2 = upload_vit_mat_f16(&mut keep, &ctx, &mut up, &stream, &g, proj_w_name, adapter_dim_pad, cfg.proj_dim, q8, &mut q8_pairs)?;
                let b2 = has_tensor(&g, proj_b_name)
                    .then(|| read_f32_tensor(&g, proj_b_name))
                    .transpose()?
                    .map(|v| upload_f32_pad_buf(&mut keep, &ctx, &v, cfg.proj_dim))
                    .transpose()?;
                (w0, b0, w1, b1, Some(w2), b2)
            }
        };
        g.advise_dontneed();

        Self::finish_init(
            t0,
            cfg,
            device_name,
            sm.arch_name(),
            ctx,
            stream,
            kernels,
            keep,
            max_pos,
            max_rgb_bytes,
            alloc_pos,
            alloc_merged,
            alloc_rgb_bytes,
            k_patch_pad,
            d_pad,
            adapter_dim_pad,
            pos_side,
            has_cls,
            i_pos_embd,
            i_cls_embd,
            i_norm_params,
            i_patch_w,
            i_patch_b,
            pre_ln,
            layers,
            post_ln,
            i_mm0_w,
            i_mm0_b,
            i_mm1_w,
            i_mm1_b,
            i_mm2_w,
            i_mm2_b,
            q8_pairs,
        )
    }

    /// Load a Muse Glimmer 1.5 vision tower directly from an HF checkpoint directory
    /// (`BF16`/`F16`/`F32`, ModelOpt `MXFP8`, and ModelOpt `W4A16_NVFP4`).
    pub fn open_glimmer_hf(dir: &Path, device_ordinal: Option<usize>) -> Result<Self> {
        let t0 = Instant::now();
        let cfg_path = dir.join("config.json");
        let txt = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("read {}", cfg_path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&txt).with_context(|| format!("parse {}", cfg_path.display()))?;
        let vcfg = root
            .get("vision_config")
            .context("MuseGlimmer HF config.json missing vision_config")?;
        ensure!(
            vcfg.get("model_type").and_then(|v| v.as_str()) == Some("muse_glimmer_vision"),
            "expected vision_config.model_type == \"muse_glimmer_vision\""
        );

        let n_layer = vcfg
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .context("missing vision_config.num_hidden_layers")? as usize;
        let e = vcfg
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .context("missing vision_config.hidden_size")? as usize;
        let nh = vcfg
            .get("num_attention_heads")
            .and_then(|v| v.as_u64())
            .context("missing vision_config.num_attention_heads")? as usize;
        ensure!(n_layer > 0 && nh > 0 && e % nh == 0, "invalid MuseGlimmer vision head geometry");
        let d_head = e / nh;
        ensure!(d_head == 96, "MuseGlimmer vision requires head_dim == 96, got {d_head}");
        ensure!(e % 32 == 0, "MuseGlimmer vision hidden_size {e} must be divisible by 32");

        let n_ff = vcfg
            .get("intermediate_size")
            .and_then(|v| v.as_u64())
            .context("missing vision_config.intermediate_size")? as usize;
        let ff_pad = n_ff.next_multiple_of(32);
        let patch_size = vcfg
            .get("patch_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(14) as usize;
        let patch_temporal = vcfg
            .get("patch_temporal")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as usize;
        let n_merge = vcfg
            .get("merge_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as usize;
        ensure!(patch_size > 0 && patch_temporal > 0 && n_merge == 2, "invalid MuseGlimmer patch/merge config");
        let pos_emb_h = vcfg.get("pos_emb_height").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        let pos_emb_w = vcfg.get("pos_emb_width").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        let use_ij_pos_encoding = vcfg
            .get("use_ij_pos_encoding")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let eps = vcfg
            .get("layer_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32;
        let rope_base = vcfg
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| vcfg.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0) as f32;
        let is_full_layer: Vec<bool> = vcfg
            .get("layer_types")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == n_layer)
            .map(|a| a.iter().map(|s| s.as_str() == Some("full_attention")).collect())
            .unwrap_or_else(|| (0..n_layer).map(|l| (l + 1) % 4 == 0 || l + 1 == n_layer).collect());

        let m_dim = e * n_merge * n_merge;
        if let Some(out_hs) = root.get("out_hidden_size").and_then(|v| v.as_u64()) {
            ensure!(out_hs as usize == m_dim, "out_hidden_size {out_hs} != {m_dim}");
        }
        let adapter_dim = root
            .get("projector_hidden_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(4096) as usize;
        ensure!(adapter_dim > 0, "projector_hidden_size is 0");
        let adapter_dim_pad = adapter_dim.next_multiple_of(32);

        let tcfg = root.get("text_config").unwrap_or(&root);
        let proj_dim = tcfg
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .context("missing text_config.hidden_size")? as usize;
        let text_rms_eps = tcfg
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32;

        let mut image_mean = [0.5f32, 0.5, 0.5];
        let mut image_std = [0.5f32, 0.5, 0.5];
        let mut proc_max_tokens = 4096usize;
        let proc_path = dir.join("processor_config.json");
        if proc_path.is_file() {
            let ptxt = std::fs::read_to_string(&proc_path)
                .with_context(|| format!("read {}", proc_path.display()))?;
            let proot: serde_json::Value =
                serde_json::from_str(&ptxt).context("parse processor_config.json")?;
            let ip = proot.get("image_processor").unwrap_or(&proot);
            if let Some(arr) = ip.get("image_mean").and_then(|v| v.as_array()).filter(|a| a.len() >= 3) {
                for i in 0..3 {
                    if let Some(x) = arr[i].as_f64() {
                        image_mean[i] = x as f32;
                    }
                }
            }
            if let Some(arr) = ip.get("image_std").and_then(|v| v.as_array()).filter(|a| a.len() >= 3) {
                for i in 0..3 {
                    if let Some(x) = arr[i].as_f64() {
                        image_std[i] = x as f32;
                    }
                }
            }
            if let Some(mt) = ip.get("max_image_tokens").and_then(|v| v.as_u64()).filter(|&n| n >= 1) {
                proc_max_tokens = mt as usize;
            }
        }
        ensure!(
            image_std.iter().all(|&s| s.is_finite() && s > 0.0),
            "invalid processor_config image_std: {image_std:?}"
        );
        let max_image_tokens = std::env::var("LUNATIC_GLIMMER_MAX_IMAGE_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(proc_max_tokens);
        let factor = patch_size * n_merge;
        let max_pixels = max_image_tokens.saturating_mul(factor * factor);
        let min_pixels = factor * factor;

        let cfg = VisionConfig {
            arch: VisionArch::MuseGlimmer,
            n_layer,
            n_embd: e,
            n_head: nh,
            d_head,
            n_ff,
            n_ff_pad: ff_pad,
            proj_dim,
            patch_size,
            image_size: pos_emb_h.max(pos_emb_w) * patch_size,
            n_merge,
            eps,
            rope_base,
            use_erf: true,
            image_mean,
            image_std,
            max_pixels,
            min_pixels,
            pos_emb_h,
            pos_emb_w,
            use_ij_pos_encoding,
            adapter_dim,
            text_rms_eps,
            max_image_tokens,
            is_full_layer,
        };

        let dev = resolve_asr_device(device_ordinal)?;
        let device_name = dev.name()?;
        let sm = dev.sm()?;
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let mut up = VitUploader::new();
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let q8 = vision_q8_enabled(sm);
        let mut q8_pairs: Vec<(usize, usize)> = Vec::new();

        let st = open_glimmer_vision_safetensors(dir)?;
        let lut = fp8_lut();

        let k_patch = 3 * patch_size * patch_size;
        let k_patch_pad = k_patch.next_multiple_of(32);
        let patch_name = "model.vision_tower.patch_embedder.patch_embedding.weight";
        let pv = st.view(patch_name)?;
        let patch_cols: usize = pv.shape.get(1..).map(|s| s.iter().product()).unwrap_or(0);
        ensure!(
            pv.shape.first().copied() == Some(e) && patch_cols == patch_temporal * k_patch,
            "{patch_name}: expected [{e}, {}], got {:?}",
            patch_temporal * k_patch,
            pv.shape
        );
        let patch_f32 = st.read_f32(patch_name)?;
        let mut pw_f16 = vec![0u16; e * k_patch_pad];
        for r in 0..e {
            let row = &patch_f32[r * patch_cols..(r + 1) * patch_cols];
            for j in 0..k_patch {
                let mut sum = 0.0f32;
                for t in 0..patch_temporal {
                    sum += row[t * k_patch + j];
                }
                pw_f16[r * k_patch_pad + j] = f16::from_f32(sum).to_bits();
            }
        }
        let patch_b_name = "model.vision_tower.patch_embedder.patch_embedding.bias";
        let patch_b = st.has(patch_b_name).then(|| st.read_f32(patch_b_name)).transpose()?;

        let pos_name = "model.vision_tower.patch_embedder.position_embedding_table.weight";
        let pos_v = st.view(pos_name)?;
        ensure!(
            pos_v.shape == [pos_emb_h * pos_emb_w, e],
            "{pos_name}: expected [{}, {e}], got {:?}",
            pos_emb_h * pos_emb_w,
            pos_v.shape
        );
        let pos_embd = st.read_f32(pos_name)?;

        let norm_params: [f32; 6] = [
            1.0 / (255.0 * cfg.image_std[0]),
            1.0 / (255.0 * cfg.image_std[1]),
            1.0 / (255.0 * cfg.image_std[2]),
            -cfg.image_mean[0] / cfg.image_std[0],
            -cfg.image_mean[1] / cfg.image_std[1],
            -cfg.image_mean[2] / cfg.image_std[2],
        ];

        let mut keep = Vec::new();
        let i_pos_embd = upload_f32_buf(&mut keep, &ctx, &pos_embd)?;
        let i_norm_params = upload_f32_buf(&mut keep, &ctx, &norm_params)?;
        let i_patch_w = emit_weight(&mut keep, &ctx, &mut up, &stream, &pw_f16, e, k_patch_pad, q8, &mut q8_pairs)?;
        let i_patch_b = patch_b
            .as_ref()
            .map(|pb| upload_f32_pad_buf(&mut keep, &ctx, pb, e))
            .transpose()?;

        let pre_ln = Some((
            upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32("model.vision_tower.ln_pre.weight")?, e)?,
            upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32("model.vision_tower.ln_pre.bias")?, e)?,
        ));
        let post_ln = Some((
            upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32("model.vision_tower.ln_post.weight")?, e)?,
            upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32("model.vision_tower.ln_post.bias")?, e)?,
        ));

        let mut layers = Vec::with_capacity(n_layer);
        let mut qkv_w = vec![0u16; 3 * e * e];
        let mut qkv_b = Vec::with_capacity(3 * e);
        for il in 0..n_layer {
            let p = |s: &str| format!("model.vision_tower.layers.{il}.{s}");
            let ln1_w = upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32(&p("norm1.weight"))?, e)?;
            let ln1_b = upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32(&p("norm1.bias"))?, e)?;

            qkv_w.fill(0);
            dequant_hf_rows_f16(&st, &lut, &p("attn.q_proj"), e, e, &mut qkv_w[0..e * e], e)?;
            dequant_hf_rows_f16(&st, &lut, &p("attn.k_proj"), e, e, &mut qkv_w[e * e..2 * e * e], e)?;
            dequant_hf_rows_f16(&st, &lut, &p("attn.v_proj"), e, e, &mut qkv_w[2 * e * e..3 * e * e], e)?;
            qkv_b.clear();
            qkv_b.extend_from_slice(&st.read_f32(&p("attn.q_proj.bias"))?);
            qkv_b.extend_from_slice(&st.read_f32(&p("attn.k_proj.bias"))?);
            qkv_b.extend_from_slice(&st.read_f32(&p("attn.v_proj.bias"))?);
            ensure!(qkv_b.len() == 3 * e, "layer {il}: unexpected qkv bias len {}", qkv_b.len());
            let qkv = VitQkvCuda::Fused {
                w: emit_weight(&mut keep, &ctx, &mut up, &stream, &qkv_w, 3 * e, e, q8, &mut q8_pairs)?,
                b: upload_f32_pad_buf(&mut keep, &ctx, &qkv_b, 3 * e)?,
            };

            let wo = upload_hf_mat_f16(&mut keep, &ctx, &mut up, &stream, &st, &lut, &p("attn.proj"), e, e, e, e, q8, &mut q8_pairs)?;
            let wo_b = upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32(&p("attn.proj.bias"))?, e)?;
            let ln2_w = upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32(&p("norm2.weight"))?, e)?;
            let ln2_b = upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32(&p("norm2.bias"))?, e)?;
            let up_w = upload_hf_mat_f16(&mut keep, &ctx, &mut up, &stream, &st, &lut, &p("mlp.fc1"), n_ff, e, e, ff_pad, q8, &mut q8_pairs)?;
            let up_b = upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32(&p("mlp.fc1.bias"))?, ff_pad)?;
            let dn_w = upload_hf_mat_f16(&mut keep, &ctx, &mut up, &stream, &st, &lut, &p("mlp.fc2"), e, n_ff, ff_pad, e, q8, &mut q8_pairs)?;
            let dn_b = upload_f32_pad_buf(&mut keep, &ctx, &st.read_f32(&p("mlp.fc2.bias"))?, e)?;

            layers.push(VitLayerCuda {
                ln1_w,
                ln1_b,
                qkv,
                wo,
                wo_b,
                ls1: None,
                ln2_w,
                ln2_b,
                up_w,
                up_b,
                dn_w,
                dn_b,
                ls2: None,
            });
        }

        let i_mm0_w = upload_hf_mat_f16(
            &mut keep,
            &ctx,
            &mut up,
            &stream,
            &st,
            &lut,
            "model.vision_adapter.fc1",
            adapter_dim,
            m_dim,
            m_dim,
            adapter_dim_pad,
            q8,
            &mut q8_pairs,
        )?;
        let i_mm0_b = st
            .has("model.vision_adapter.fc1.bias")
            .then(|| st.read_f32("model.vision_adapter.fc1.bias"))
            .transpose()?
            .map(|b| upload_f32_pad_buf(&mut keep, &ctx, &b, adapter_dim_pad))
            .transpose()?;
        let i_mm1_w = upload_hf_mat_f16(
            &mut keep,
            &ctx,
            &mut up,
            &stream,
            &st,
            &lut,
            "model.vision_adapter.fc2",
            adapter_dim,
            adapter_dim,
            adapter_dim_pad,
            adapter_dim_pad,
            q8,
            &mut q8_pairs,
        )?;
        let i_mm1_b = st
            .has("model.vision_adapter.fc2.bias")
            .then(|| st.read_f32("model.vision_adapter.fc2.bias"))
            .transpose()?
            .map(|b| upload_f32_pad_buf(&mut keep, &ctx, &b, adapter_dim_pad))
            .transpose()?;
        let i_mm2_w = Some(upload_hf_mat_f16(
            &mut keep,
            &ctx,
            &mut up,
            &stream,
            &st,
            &lut,
            "model.vision_projection",
            proj_dim,
            adapter_dim,
            adapter_dim_pad,
            proj_dim,
            q8,
            &mut q8_pairs,
        )?);
        let i_mm2_b = st
            .has("model.vision_projection.bias")
            .then(|| st.read_f32("model.vision_projection.bias"))
            .transpose()?
            .map(|b| upload_f32_pad_buf(&mut keep, &ctx, &b, proj_dim))
            .transpose()?;
        st.advise_dontneed_except(&[]);

        let max_pos = max_image_tokens.max(1) * n_merge * n_merge;
        let max_rgb_bytes = max_pixels * 3 + 4096;
        let alloc_pos = max_pos.min(1024);
        let alloc_merged = alloc_pos / (n_merge * n_merge) + 1;
        let alloc_rgb_bytes = (alloc_pos * patch_size * patch_size * 3 + 4096).min(max_rgb_bytes);

        Self::finish_init(
            t0,
            cfg,
            device_name,
            sm.arch_name(),
            ctx,
            stream,
            kernels,
            keep,
            max_pos,
            max_rgb_bytes,
            alloc_pos,
            alloc_merged,
            alloc_rgb_bytes,
            k_patch_pad,
            96,
            adapter_dim_pad,
            pos_emb_w,
            false,
            i_pos_embd,
            None,
            i_norm_params,
            i_patch_w,
            i_patch_b,
            pre_ln,
            layers,
            post_ln,
            i_mm0_w,
            i_mm0_b,
            i_mm1_w,
            i_mm1_b,
            i_mm2_w,
            i_mm2_b,
            q8_pairs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        t0: Instant,
        cfg: VisionConfig,
        device_name: String,
        arch_name: impl AsRef<str>,
        ctx: Context,
        stream: Stream,
        kernels: Kernels,
        mut keep: Vec<DeviceBuffer>,
        max_pos: usize,
        max_rgb_bytes: usize,
        alloc_pos: usize,
        alloc_merged: usize,
        alloc_rgb_bytes: usize,
        k_patch_pad: usize,
        d_pad: usize,
        adapter_dim_pad: usize,
        pos_side: usize,
        has_cls: bool,
        i_pos_embd: usize,
        i_cls_embd: Option<usize>,
        i_norm_params: usize,
        i_patch_w: usize,
        i_patch_b: Option<usize>,
        pre_ln: Option<(usize, usize)>,
        layers: Vec<VitLayerCuda>,
        post_ln: Option<(usize, usize)>,
        i_mm0_w: usize,
        i_mm0_b: Option<usize>,
        i_mm1_w: usize,
        i_mm1_b: Option<usize>,
        i_mm2_w: Option<usize>,
        i_mm2_b: Option<usize>,
        q8_pairs: Vec<(usize, usize)>,
    ) -> Result<Self> {
        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let sc = compute_scratch_sizes(&cfg, alloc_pos, alloc_merged, k_patch_pad, d_pad, adapter_dim_pad);

        let i_rgb_u8 = alloc_buf(&mut keep, &ctx, alloc_rgb_bytes)?;
        let i_h = alloc_buf(&mut keep, &ctx, sc.h_bytes)?;
        let i_xn_f16 = alloc_buf(&mut keep, &ctx, sc.xn_bytes)?;
        let i_big_f16 = alloc_buf(&mut keep, &ctx, sc.big_bytes)?;
        let i_q = alloc_buf(&mut keep, &ctx, sc.qkv_head_bytes)?;
        let i_k = alloc_buf(&mut keep, &ctx, sc.qkv_head_bytes)?;
        let i_v = alloc_buf(&mut keep, &ctx, sc.qkv_head_bytes)?;
        let i_mid_f16 = alloc_buf(&mut keep, &ctx, sc.mid_bytes)?;
        let i_sub_f32 = alloc_buf(&mut keep, &ctx, sc.h_bytes)?;
        let (i_k_f16, i_v_f16) = if cfg.arch == VisionArch::Inkling2v {
            (
                Some(alloc_buf(&mut keep, &ctx, alloc_pos * e * 2)?),
                Some(alloc_buf(&mut keep, &ctx, alloc_pos * e * 2)?),
            )
        } else {
            (None, None)
        };
        let i_pos_2d = alloc_buf(&mut keep, &ctx, alloc_pos * 2 * 4)?;
        let (i_inv_perm, i_seg_bounds) = if cfg.arch == VisionArch::MuseGlimmer {
            (
                Some(alloc_buf(&mut keep, &ctx, alloc_pos * 4)?),
                Some(alloc_buf(&mut keep, &ctx, alloc_pos * 8)?),
            )
        } else {
            (None, None)
        };
        let i_mm_out = alloc_buf(&mut keep, &ctx, sc.mm_out_bytes)?;
        let i_partial_f32 = alloc_buf(&mut keep, &ctx, VIT_SPLITK_BUDGET)?;
        // W8A8 (`LUNATIC_VISION_Q8=1`) activation scratch: [alloc_pos, widest GEMM K] int8 codes +
        // f32 scales per 32 values.
        let q8_k_max = [e, cfg.n_ff_pad, e * cfg.n_merge * cfg.n_merge, adapter_dim_pad, k_patch_pad]
            .into_iter()
            .max()
            .unwrap_or(e)
            .max(32)
            .next_multiple_of(32);
        let (i_x_q8, i_x_s) = if q8_pairs.is_empty() {
            (None, None)
        } else {
            (
                Some(alloc_buf(&mut keep, &ctx, alloc_pos * q8_k_max)?),
                Some(alloc_buf(&mut keep, &ctx, alloc_pos * 4)?),
            )
        };
        let h_rgb = PinnedStage::alloc(&ctx, alloc_rgb_bytes);
        let h_mm_out = PinnedStage::alloc(&ctx, sc.mm_out_bytes);

        let gpu_mem_bytes: u64 = keep.iter().map(|b| b.len() as u64).sum();
        eprintln!(
            "VisionEncoderCuda loaded ({device_name} {}, {:?}): {}L ViT (E={}, {}H×{}D, proj={}) {:.1} MiB VRAM in {:.0} ms",
            arch_name.as_ref(),
            cfg.arch,
            cfg.n_layer,
            e,
            nh,
            cfg.d_head,
            cfg.proj_dim,
            gpu_mem_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1e3
        );

        Ok(Self {
            cfg,
            gpu_mem_bytes,
            device_name,
            max_pos,
            max_rgb_bytes,
            alloc_pos,
            alloc_merged,
            alloc_rgb_bytes,
            k_patch_pad,
            d_pad,
            adapter_dim_pad,
            pos_side,
            has_cls,
            _ctx: ctx,
            stream,
            kernels,
            keep,
            h_rgb,
            h_mm_out,
            i_pos_embd,
            i_cls_embd,
            i_norm_params,
            i_patch_w,
            i_patch_b,
            pre_ln,
            layers,
            post_ln,
            i_mm0_w,
            i_mm0_b,
            i_mm1_w,
            i_mm1_b,
            i_mm2_w,
            i_mm2_b,
            i_rgb_u8,
            i_h,
            i_xn_f16,
            i_big_f16,
            i_q,
            i_k,
            i_v,
            i_mid_f16,
            i_sub_f32,
            i_k_f16,
            i_v_f16,
            i_pos_2d,
            i_inv_perm,
            i_seg_bounds,
            i_mm_out,
            i_partial_f32,
            i_x_q8,
            i_x_s,
            q8_k_max,
            q8_w_scales: q8_pairs.into_iter().collect(),
            graphs: HashMap::new(),
            img_cache: Vec::new(),
        })
    }

    fn ensure_scratch_capacity(&mut self, n_pos: usize, n_merged: usize, rgb_len: usize) -> Result<()> {
        if n_pos <= self.alloc_pos && n_merged <= self.alloc_merged && rgb_len <= self.alloc_rgb_bytes {
            return Ok(());
        }
        let new_pos = n_pos.next_power_of_two().min(self.max_pos).max(self.alloc_pos).max(n_pos);
        let new_merged = (new_pos / (self.cfg.n_merge * self.cfg.n_merge) + 1)
            .max(n_merged)
            .max(self.alloc_merged);
        let new_rgb = rgb_len
            .next_power_of_two()
            .min(self.max_rgb_bytes)
            .max(self.alloc_rgb_bytes)
            .max(rgb_len);
        let sc = compute_scratch_sizes(
            &self.cfg,
            new_pos,
            new_merged,
            self.k_patch_pad,
            self.d_pad,
            self.adapter_dim_pad,
        );

        self.stream.synchronize()?;
        self.graphs.clear();

        self.keep[self.i_rgb_u8] = DeviceBuffer::alloc(&self._ctx, new_rgb.max(16))?;
        self.keep[self.i_h] = DeviceBuffer::alloc(&self._ctx, sc.h_bytes.max(16))?;
        self.keep[self.i_xn_f16] = DeviceBuffer::alloc(&self._ctx, sc.xn_bytes.max(16))?;
        self.keep[self.i_big_f16] = DeviceBuffer::alloc(&self._ctx, sc.big_bytes.max(16))?;
        self.keep[self.i_q] = DeviceBuffer::alloc(&self._ctx, sc.qkv_head_bytes.max(16))?;
        self.keep[self.i_k] = DeviceBuffer::alloc(&self._ctx, sc.qkv_head_bytes.max(16))?;
        self.keep[self.i_v] = DeviceBuffer::alloc(&self._ctx, sc.qkv_head_bytes.max(16))?;
        self.keep[self.i_mid_f16] = DeviceBuffer::alloc(&self._ctx, sc.mid_bytes.max(16))?;
        self.keep[self.i_sub_f32] = DeviceBuffer::alloc(&self._ctx, sc.h_bytes.max(16))?;
        self.keep[self.i_pos_2d] = DeviceBuffer::alloc(&self._ctx, (new_pos * 2 * 4).max(16))?;
        if let Some(idx) = self.i_inv_perm {
            self.keep[idx] = DeviceBuffer::alloc(&self._ctx, (new_pos * 4).max(16))?;
        }
        if let Some(idx) = self.i_seg_bounds {
            self.keep[idx] = DeviceBuffer::alloc(&self._ctx, (new_pos * 8).max(16))?;
        }
        self.keep[self.i_mm_out] = DeviceBuffer::alloc(&self._ctx, sc.mm_out_bytes.max(16))?;
        self.h_rgb = PinnedStage::alloc(&self._ctx, new_rgb.max(16));
        self.h_mm_out = PinnedStage::alloc(&self._ctx, sc.mm_out_bytes.max(16));

        if let Some(idx) = self.i_x_q8 {
            self.keep[idx] = DeviceBuffer::alloc(&self._ctx, (new_pos * self.q8_k_max).max(16))?;
        }
        if let Some(idx) = self.i_x_s {
            self.keep[idx] = DeviceBuffer::alloc(&self._ctx, (new_pos * 4).max(16))?;
        }
        self.alloc_pos = new_pos;
        self.alloc_merged = new_merged;
        self.alloc_rgb_bytes = new_rgb;
        self.gpu_mem_bytes = self.keep.iter().map(|b| b.len() as u64).sum();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemm(
        &self,
        out_f16: bool,
        w_idx: usize,
        x_idx: usize,
        out_idx: usize,
        bias_idx: Option<usize>,
        m_rows: usize,
        n_tok: usize,
        k: usize,
        act: u32,
    ) -> Result<()> {
        if let Some(&w_scales_idx) = self.q8_w_scales.get(&w_idx) {
            return self.launch_gemm_q8(
                out_f16,
                w_idx,
                w_scales_idx,
                x_idx,
                out_idx,
                bias_idx,
                m_rows,
                n_tok,
                k,
                act,
                false,
            );
        }
        let mut args = AsrOpArgs {
            b0: self.keep[w_idx].ptr(),
            b1: self.keep[x_idx].ptr(),
            b2: self.keep[out_idx].ptr(),
            b3: bias_idx.map_or(0, |i| self.keep[i].ptr()),
            a0: m_rows as u32,
            a1: n_tok as u32,
            a2: k as u32,
            a3: act,
            ..Default::default()
        };
        let ctas_128 = m_rows.div_ceil(128) * n_tok.div_ceil(128);
        // Split-K: `wo`/`down` have `M = E = 1536` -> only 12 M-tiles, so a small image leaves the
        // card mostly idle (`24` CTAs at `N = 256`, `96` at `N = 1024`, on `2 CTAs/SM` slots).
        // Splitting K over `grid.z` planes with a fixed-order reducer restores occupancy without
        // extra weight traffic (N-tiles stay 128 wide).
        //
        // Rule, tuned on `1x RTX 3090` (`LUNATIC_VIT_SPLITK=0` disables):
        //  - only the `f32`-output GEMMs (`wo`/`down`): `qkv`/`up`/adapter GEMMs are at peak, and
        //    splitting them added partial traffic for no gain;
        //  - only when the `128x128` grid has `16..=160` CTAs: above that (`784x560`: 216,
        //    `1120x840`: 456) the dynamic block scheduler already hides the tail and the
        //    `split * N * M * 4` partial planes cost ~2.8 ms; below 16 the output is too small to split;
        //  - `split = clamp(ceil(4 * sm_count / ctas), 2, 4)`, capped by `K / 64` (>= 2 `BK` tiles per
        //    plane) and by the 48 MiB partial budget;
        //  - `sm_86` / `sm_89`: the band and split ceiling above come from Ampere/Ada measurements, and the
        //    Blackwell / GB10 targets keep their previous schedule untouched until measured there.
        let splitk_on = std::env::var("LUNATIC_VIT_SPLITK").ok().as_deref() != Some("0");
        let slots = 4 * self.kernels.sm_count as usize;
        let mut split = 1usize;
        if splitk_on
            && matches!(self.kernels.sm.cc_num(), 86 | 89)
            && !out_f16
            && (16..=160).contains(&ctas_128)
            && m_rows % 4 == 0
            && (m_rows * n_tok) % 4 == 0
        {
            let max_k = (k / 64).max(1); // >= 2 `BK = 32` tiles per plane
            let max_mem = (VIT_SPLITK_BUDGET / (n_tok * m_rows * 4).max(1)).max(1);
            let want = slots.div_ceil(ctas_128).clamp(2, 4);
            let s = want.min(max_k).min(max_mem);
            if s >= 2 {
                split = s;
            }
        }
        // The 64x64 tile is the no-split fallback for tiny token counts (same `BK = 32` order, so
        // bit-identical to 128x128); with Split-K available the 128x128 tile is always better
        // (less weight traffic for the same CTA count).
        let small_tile = split == 1 && (if out_f16 { ctas_128 < 48 } else { ctas_128 < 64 });
        let (tile, threads) = if small_tile { (64usize, 128u32) } else { (128usize, 256u32) };
        let kname = if small_tile {
            if out_f16 {
                "vit_gemm_hmma_64x64_f16"
            } else if k >= 4096 {
                // `down` (K = 8960): keep the 8-tile M group inside the 6 MiB L2 between N-tiles.
                "vit_gemm_hmma_64x64_f32_gm2"
            } else {
                "vit_gemm_hmma_64x64_f32"
            }
        } else if out_f16 {
            "vit_gemm_hmma_128x128_f16"
        } else {
            "vit_gemm_hmma_128x128_f32"
        };
        args.a4 = split as u32;
        if split > 1 {
            args.b2 = self.keep[self.i_partial_f32].ptr();
        }
        let grid = [
            (m_rows as u32).div_ceil(tile as u32),
            (n_tok as u32).div_ceil(tile as u32),
            split as u32,
        ];
        unsafe { self.kernels.launch(kname, &LaunchConfig::new(grid, [threads, 1, 1], &self.stream), &mut args)? };
        if split > 1 {
            let nm = m_rows * n_tok;
            let mut rargs = AsrOpArgs {
                b0: self.keep[self.i_partial_f32].ptr(),
                b1: args.b3,
                b2: self.keep[out_idx].ptr(),
                a0: split as u32,
                a1: nm as u32,
                a2: u32::from(out_f16),
                a3: act,
                a4: m_rows as u32,
                ..Default::default()
            };
            let rgrid = [(nm.div_ceil(4) as u32).div_ceil(256), 1, 1];
            unsafe {
                self.kernels.launch(
                    "vit_splitk_reduce",
                    &LaunchConfig::new(rgrid, [256, 1, 1], &self.stream),
                    &mut rargs,
                )?;
            }
        }
        Ok(())
    }

    /// W8A8 `IMMA.16832` path (`LUNATIC_VISION_Q8=1`): quantize the F16 activation rows to
    /// per-32-block int8 codes + f32 scales, run the 128x64 feature x token tile, and (on `sm_86`,
    /// for under-filled `f32`-output `wo`/`down` grids) a deterministic Split-K pass.
    #[allow(clippy::too_many_arguments)]
    fn launch_gemm_q8(
        &self,
        out_f16: bool,
        w_idx: usize,
        w_scales_idx: usize,
        x_idx: usize,
        out_idx: usize,
        bias_idx: Option<usize>,
        m_rows: usize,
        n_tok: usize,
        k: usize,
        act: u32,
        prequant: bool,
    ) -> Result<()> {
        let (Some(xq), Some(xs)) = (self.i_x_q8, self.i_x_s) else {
            bail!("vision Q8 activation scratch not allocated");
        };
        ensure!(k % 32 == 0, "vision Q8 GEMM K={k} must be a multiple of 32");
        ensure!(
            n_tok * k <= self.keep[xq].len() && n_tok * 4 <= self.keep[xs].len(),
            "vision Q8 activation scratch too small for {n_tok}x{k} (alloc_pos {} x {})",
            self.alloc_pos,
            self.q8_k_max
        );
        if !prequant {
            let mut qargs = AsrOpArgs {
                b0: self.keep[x_idx].ptr(),
                b1: self.keep[xq].ptr(),
                b2: self.keep[xs].ptr(),
                a0: k as u32,
                a1: n_tok as u32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "vit_quant_rows_q8",
                    &LaunchConfig::new([n_tok as u32, 1, 1], [256, 1, 1], &self.stream),
                    &mut qargs,
                )?;
            }
        }

        // Split-K: same rule as the F16 path (`sm_86` / `sm_89`, `!out_f16` only).
        let ctas = m_rows.div_ceil(128) * n_tok.div_ceil(128);
        let splitk_on = std::env::var("LUNATIC_VIT_SPLITK").ok().as_deref() != Some("0");
        let slots = 4 * self.kernels.sm_count as usize;
        let mut split = 1usize;
        if splitk_on
            && matches!(self.kernels.sm.cc_num(), 86 | 89)
            && !out_f16
            && (16..=160).contains(&ctas)
            && m_rows % 4 == 0
            && (m_rows * n_tok) % 4 == 0
        {
            let max_k = (k / 64).max(1);
            let max_mem = (VIT_SPLITK_BUDGET / (n_tok * m_rows * 4).max(1)).max(1);
            let want = slots.div_ceil(ctas).clamp(2, 4);
            let s = want.min(max_k).min(max_mem);
            if s >= 2 {
                split = s;
            }
        }
        // `down` (and the 6144/4096-wide adapters) have K >= 4096: a 2-tile M group keeps the
        // weight slice inside the 6 MiB L2 between N-tiles.
        let kname = if out_f16 {
            if k >= 4096 {
                "vit_gemm_imma32_q8_128x128_f16_gm2"
            } else {
                "vit_gemm_imma32_q8_128x128_f16"
            }
        } else if k >= 4096 {
            "vit_gemm_imma32_q8_128x128_f32_gm2"
        } else {
            "vit_gemm_imma32_q8_128x128_f32"
        };
        let mut args = AsrOpArgs {
            b0: self.keep[w_idx].ptr(),
            b1: self.keep[w_scales_idx].ptr(),
            b2: self.keep[xq].ptr(),
            b3: self.keep[xs].ptr(),
            b4: self.keep[out_idx].ptr(),
            b5: bias_idx.map_or(0, |i| self.keep[i].ptr()),
            b6: if split > 1 { self.keep[self.i_partial_f32].ptr() } else { 0 },
            a0: m_rows as u32,
            a1: n_tok as u32,
            a2: k as u32,
            a3: act,
            a4: split as u32,
            ..Default::default()
        };
        let grid = [
            (m_rows as u32).div_ceil(128),
            (n_tok as u32).div_ceil(128),
            split as u32,
        ];
        unsafe { self.kernels.launch(kname, &LaunchConfig::new(grid, [256, 1, 1], &self.stream), &mut args)? };
        if split > 1 {
            let nm = m_rows * n_tok;
            let mut rargs = AsrOpArgs {
                b0: self.keep[self.i_partial_f32].ptr(),
                b1: args.b5,
                b2: self.keep[out_idx].ptr(),
                a0: split as u32,
                a1: nm as u32,
                a2: u32::from(out_f16),
                a3: act,
                a4: m_rows as u32,
                ..Default::default()
            };
            let rgrid = [(nm.div_ceil(4) as u32).div_ceil(256), 1, 1];
            unsafe {
                self.kernels.launch(
                    "vit_splitk_reduce",
                    &LaunchConfig::new(rgrid, [256, 1, 1], &self.stream),
                    &mut rargs,
                )?;
            }
        }
        Ok(())
    }

    fn launch_glimmer_vit(&self, gh: usize, gw: usize) -> Result<()> {
        let e = self.cfg.n_embd;
        let e32 = e as u32;
        let n_pos = gh * gw;
        let n32 = n_pos as u32;
        let nh = self.cfg.n_head as u32;
        let ff_pad = self.cfg.n_ff_pad;
        let m_dim = e * self.cfg.n_merge * self.cfg.n_merge;
        let ad_pad = self.adapter_dim_pad;
        let out_h = gh / self.cfg.n_merge;
        let out_w = gw / self.cfg.n_merge;
        let n_out = out_h * out_w;
        let eps = self.cfg.eps;
        let attn_scale = 1.0f32 / (self.cfg.d_head as f32).sqrt();
        let i_perm = self.i_pos_2d;
        let i_inv_perm = self.i_inv_perm.context("missing i_inv_perm")?;
        let i_seg_bounds = self.i_seg_bounds.context("missing i_seg_bounds")?;
        let (pre_w, pre_b) = self.pre_ln.context("MuseGlimmer missing pre_ln")?;
        let (post_w, post_b) = self.post_ln.context("MuseGlimmer missing post_ln")?;
        let i_mm2_w = self.i_mm2_w.context("MuseGlimmer missing vision_projection")?;

        // 1. Build closed-form 32x32 window permutation + `[seg_start, seg_end)` bounds on GPU.
        let mut win_args = AsrOpArgs {
            b0: self.keep[i_perm].ptr(),
            b1: self.keep[i_inv_perm].ptr(),
            b2: self.keep[i_seg_bounds].ptr(),
            a0: gh as u32,
            a1: gw as u32,
            a2: self.cfg.pos_emb_h as u32,
            a3: self.cfg.pos_emb_w as u32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_glimmer_build_win_tables",
                &LaunchConfig::new([n32.div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                &mut win_args,
            )?;
        }

        // 2. Pack RGB8 `[gh * ps, gw * ps, 3]` -> `[n_pos, k_patch_pad]` FP16.
        let mut pack_args = AsrOpArgs {
            b0: self.keep[self.i_rgb_u8].ptr(),
            b1: self.keep[self.i_norm_params].ptr(),
            b2: self.keep[self.i_xn_f16].ptr(),
            a0: gw as u32,
            a1: self.cfg.patch_size as u32,
            a2: self.k_patch_pad as u32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_glimmer_rgb8_to_patches_f16",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut pack_args,
            )?;
        }

        // 3. Patch GEMM -> zero-masked border bilinear `pos_emb` -> `ln_pre` -> window-tile permute.
        self.launch_gemm(
            true,
            self.i_patch_w,
            self.i_xn_f16,
            self.i_mid_f16,
            self.i_patch_b,
            e,
            n_pos,
            self.k_patch_pad,
            0,
        )?;
        let mut pos_args = AsrOpArgs {
            b0: self.keep[self.i_mid_f16].ptr(),
            b1: self.keep[self.i_pos_embd].ptr(),
            b3: self.keep[self.i_sub_f32].ptr(),
            a0: e32,
            a1: (gh as u32) | ((gw as u32) << 16),
            a2: (self.cfg.pos_emb_h as u32) | ((self.cfg.pos_emb_w as u32) << 16),
            a3: u32::from(self.cfg.use_ij_pos_encoding),
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_glimmer_add_pos_f16",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut pos_args,
            )?;
        }
        let mut pln = AsrOpArgs {
            b0: self.keep[self.i_sub_f32].ptr(),
            b1: self.keep[pre_w].ptr(),
            b2: self.keep[pre_b].ptr(),
            b3: self.keep[self.i_mid_f16].ptr(),
            a0: e32,
            a1: 1,
            f0: eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_layernorm_f16",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut pln,
            )?;
        }
        let mut perm_in = AsrOpArgs {
            b0: self.keep[self.i_mid_f16].ptr(),
            b1: self.keep[i_perm].ptr(),
            b2: self.keep[self.i_xn_f16].ptr(),
            b3: self.keep[self.i_h].ptr(),
            b4: self.keep[self.i_sub_f32].ptr(),
            a0: e32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_permute_rows_f16",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut perm_in,
            )?;
        }

        // 4. 50-layer ViT (`Dh = 96` sparse window + full Tensor-Core FlashAttention-2 & exact-erf GELU MLP).
        for (il, lyr) in self.layers.iter().enumerate() {
            if il == 0 {
                let mut ln1 = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[lyr.ln1_w].ptr(),
                    b2: self.keep[lyr.ln1_b].ptr(),
                    b3: self.keep[self.i_xn_f16].ptr(),
                    a0: e32,
                    a1: 0,
                    f0: eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "vit_layernorm_f16",
                        &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                        &mut ln1,
                    )?;
                }
            }
            let VitQkvCuda::Fused { w, b } = lyr.qkv else {
                bail!("MuseGlimmer expects fused QKV");
            };
            let qkv_prequant = il > 0
                && e <= 4096
                && e % 4 == 0
                && self.i_x_q8.is_some()
                && self.i_x_s.is_some()
                && self.q8_w_scales.contains_key(&w);
            if qkv_prequant {
                let ws = self.q8_w_scales[&w];
                self.launch_gemm_q8(true, w, ws, self.i_xn_f16, self.i_big_f16, Some(b), 3 * e, n_pos, e, 0, true)?;
            } else {
                self.launch_gemm(true, w, self.i_xn_f16, self.i_big_f16, Some(b), 3 * e, n_pos, e, 0)?;
            }

            let mut rp = AsrOpArgs {
                b0: self.keep[self.i_big_f16].ptr(),
                b1: self.keep[i_perm].ptr(),
                b3: self.keep[self.i_q].ptr(),
                b4: self.keep[self.i_k].ptr(),
                b5: self.keep[self.i_v].ptr(),
                a0: n32,
                a1: nh,
                a2: gw as u32,
                f0: self.cfg.rope_base,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "vit_glimmer_rope_qkv_f16",
                    &LaunchConfig::new([n32, nh, 1], [128, 1, 1], &self.stream),
                    &mut rp,
                )?;
            }

            let is_full = self
                .cfg
                .is_full_layer
                .get(il)
                .copied()
                .unwrap_or((il + 1) % 4 == 0 || il + 1 == self.layers.len());
            let mut fa = AsrOpArgs {
                b0: self.keep[self.i_q].ptr(),
                b1: self.keep[self.i_k].ptr(),
                b2: self.keep[self.i_v].ptr(),
                b3: self.keep[self.i_mid_f16].ptr(),
                b4: if is_full { 0 } else { self.keep[i_seg_bounds].ptr() },
                a0: n32,
                a1: nh,
                f0: attn_scale,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "vit_fa2_dh96",
                    &LaunchConfig::new([n32.div_ceil(64), nh, 1], [128, 1, 1], &self.stream),
                    &mut fa,
                )?;
            }

            self.launch_gemm(false, lyr.wo, self.i_mid_f16, self.i_sub_f32, Some(lyr.wo_b), e, n_pos, e, 0)?;
            let fuse_up_q8 = e <= 4096
                && e % 4 == 0
                && self.i_x_q8.is_some()
                && self.i_x_s.is_some()
                && self.q8_w_scales.contains_key(&lyr.up_w);
            if fuse_up_q8 {
                let mut pa = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[self.i_sub_f32].ptr(),
                    b2: self.keep[self.i_x_s.unwrap()].ptr(),
                    b3: lyr.ls1.map_or(0, |i| self.keep[i].ptr()),
                    b4: self.keep[lyr.ln2_w].ptr(),
                    b5: self.keep[lyr.ln2_b].ptr(),
                    b6: self.keep[self.i_x_q8.unwrap()].ptr(),
                    a0: e32,
                    a1: 1,
                    f0: eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "vit_bias_ls_res_ln_q8",
                        &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                        &mut pa,
                    )?;
                }
                let ws = self.q8_w_scales[&lyr.up_w];
                self.launch_gemm_q8(
                    true,
                    lyr.up_w,
                    ws,
                    self.i_xn_f16,
                    self.i_mid_f16,
                    Some(lyr.up_b),
                    ff_pad,
                    n_pos,
                    e,
                    2,
                    true,
                )?;
            } else {
                let mut pa = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[self.i_sub_f32].ptr(),
                    b3: lyr.ls1.map_or(0, |i| self.keep[i].ptr()),
                    b4: self.keep[lyr.ln2_w].ptr(),
                    b5: self.keep[lyr.ln2_b].ptr(),
                    b6: self.keep[self.i_xn_f16].ptr(),
                    a0: e32,
                    a1: 1,
                    f0: eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "vit_bias_ls_res_ln_f16",
                        &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                        &mut pa,
                    )?;
                }
                self.launch_gemm(true, lyr.up_w, self.i_xn_f16, self.i_mid_f16, Some(lyr.up_b), ff_pad, n_pos, e, 2)?;
            }
            self.launch_gemm(false, lyr.dn_w, self.i_mid_f16, self.i_sub_f32, Some(lyr.dn_b), e, n_pos, ff_pad, 0)?;

            let fuse_next_qkv_q8 = il + 1 < self.layers.len()
                && e <= 4096
                && e % 4 == 0
                && self.i_x_q8.is_some()
                && self.i_x_s.is_some()
                && matches!(
                    self.layers[il + 1].qkv,
                    VitQkvCuda::Fused { w, .. } if self.q8_w_scales.contains_key(&w)
                );
            if fuse_next_qkv_q8 {
                let mut pf = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[self.i_sub_f32].ptr(),
                    b2: self.keep[self.i_x_s.unwrap()].ptr(),
                    b3: lyr.ls2.map_or(0, |i| self.keep[i].ptr()),
                    b4: self.keep[self.layers[il + 1].ln1_w].ptr(),
                    b5: self.keep[self.layers[il + 1].ln1_b].ptr(),
                    b6: self.keep[self.i_x_q8.unwrap()].ptr(),
                    a0: e32,
                    a1: 1,
                    f0: eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "vit_bias_ls_res_ln_q8",
                        &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                        &mut pf,
                    )?;
                }
            } else {
                let (next_w, next_b, dst_buf) = if il + 1 < self.layers.len() {
                    (self.layers[il + 1].ln1_w, self.layers[il + 1].ln1_b, self.i_xn_f16)
                } else {
                    (post_w, post_b, self.i_mid_f16)
                };
                let mut pf = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[self.i_sub_f32].ptr(),
                    b3: lyr.ls2.map_or(0, |i| self.keep[i].ptr()),
                    b4: self.keep[next_w].ptr(),
                    b5: self.keep[next_b].ptr(),
                    b6: self.keep[dst_buf].ptr(),
                    a0: e32,
                    a1: 1,
                    f0: eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "vit_bias_ls_res_ln_f16",
                        &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                        &mut pf,
                    )?;
                }
            }
        }

        // 5. Unpermute `ln_post` output back to raster `(gh, gw)` + channel-major `2x2` pixel shuffle.
        let mut perm_out = AsrOpArgs {
            b0: self.keep[self.i_mid_f16].ptr(),
            b1: self.keep[i_inv_perm].ptr(),
            b2: self.keep[self.i_xn_f16].ptr(),
            a0: e32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_permute_rows_f16",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut perm_out,
            )?;
        }
        let mut shuf = AsrOpArgs {
            b0: self.keep[self.i_xn_f16].ptr(),
            b1: self.keep[self.i_big_f16].ptr(),
            a0: e32,
            a1: gw as u32,
            a2: out_w as u32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_glimmer_pixel_shuffle_f16",
                &LaunchConfig::new([e32.div_ceil(256), n_out as u32, 1], [256, 1, 1], &self.stream),
                &mut shuf,
            )?;
        }

        // 6. 2-layer `gelu_erf` `vision_adapter` + `vision_projection` + weightless `perception_emb_norm`.
        self.launch_gemm(true, self.i_mm0_w, self.i_big_f16, self.i_mid_f16, self.i_mm0_b, ad_pad, n_out, m_dim, 2)?;
        self.launch_gemm(true, self.i_mm1_w, self.i_mid_f16, self.i_xn_f16, self.i_mm1_b, ad_pad, n_out, ad_pad, 2)?;
        self.launch_gemm(
            true,
            i_mm2_w,
            self.i_xn_f16,
            self.i_mid_f16,
            self.i_mm2_b,
            self.cfg.proj_dim,
            n_out,
            ad_pad,
            0,
        )?;
        let mut rms = AsrOpArgs {
            b0: self.keep[self.i_mid_f16].ptr(),
            b1: self.keep[self.i_mm_out].ptr(),
            a0: self.cfg.proj_dim as u32,
            f0: self.cfg.text_rms_eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_rmsnorm_weightless_f16_to_f32",
                &LaunchConfig::new([n_out as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut rms,
            )
        }
    }

    fn launch_vit(&self, rw: usize, rh: usize, n_pos: usize, nx_p: usize, ny_p: usize) -> Result<()> {
        if self.cfg.arch == VisionArch::MuseGlimmer {
            return self.launch_glimmer_vit(ny_p, nx_p);
        }
        let e = self.cfg.n_embd;
        let e32 = e as u32;
        let n32 = n_pos as u32;
        let nh = self.cfg.n_head as u32;
        let dh = self.cfg.d_head as u32;
        let ff_pad = self.cfg.n_ff_pad;
        let m_dim = e * self.cfg.n_merge * self.cfg.n_merge;
        let nx = nx_p / self.cfg.n_merge;
        let ny = ny_p / self.cfg.n_merge;
        let n_merged = nx * ny;
        let eps = self.cfg.eps;
        let gelu_act = if self.cfg.use_erf { 2u32 } else { 1u32 };
        let is_inkling = self.cfg.arch == VisionArch::Inkling2v;
        let fa_kernel = if self.cfg.d_head == 64 { "vit_fa_hmma_d64" } else { "vit_fa_hmma_d72" };
        let attn_scale = 1.0f32 / (self.cfg.d_head as f32).sqrt();

        // 0a. GPU RGB8 normalize + patch pack + 2D RoPE coords + bilinear pos_embd interpolation!
        let mut pack_args = AsrOpArgs {
            b0: self.keep[self.i_rgb_u8].ptr(),
            b1: self.keep[self.i_norm_params].ptr(),
            b2: self.keep[self.i_xn_f16].ptr(),
            b3: self.keep[self.i_pos_2d].ptr(),
            a0: rw as u32,
            a1: rh as u32,
            a2: (nx_p as u32) | ((ny_p as u32) << 16),
            a3: (self.cfg.patch_size as u32) | ((self.cfg.n_merge as u32) << 16),
            a4: (self.k_patch_pad as u32) | ((u32::from(is_inkling)) << 16),
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_rgb8_pack_patches",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut pack_args,
            )?;
        }
        let mut pos_args = AsrOpArgs {
            b0: self.keep[self.i_pos_embd].ptr(),
            b1: self.i_cls_embd.map_or(0, |i| self.keep[i].ptr()),
            b2: self.keep[self.i_h].ptr(),
            a0: e32,
            a1: self.pos_side as u32,
            a2: (nx_p as u32) | ((ny_p as u32) << 16),
            a3: (self.cfg.n_merge as u32) | ((u32::from(is_inkling)) << 16),
            ..Default::default()
        };
        unsafe {
            self.kernels.launch(
                "vit_interp_pos_embd",
                &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream),
                &mut pos_args,
            )?;
        }

        // 0b. GPU Tensor-Core patch conv + fuse (patch_conv + patch_bias + pos_embd)
        self.launch_gemm(false, self.i_patch_w, self.i_xn_f16, self.i_sub_f32, self.i_patch_b, e, n_pos, self.k_patch_pad, 0)?;
        let mut padd = AsrOpArgs {
            b0: self.keep[self.i_h].ptr(),
            b1: self.keep[self.i_sub_f32].ptr(),
            a0: e32, a1: 0, f0: eps,
            ..Default::default()
        };
        unsafe { self.kernels.launch("vit_bias_ls_res_ln_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut padd)?; }

        if let Some((pw, pb)) = self.pre_ln {
            let mut pln = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[pw].ptr(),
                b2: self.keep[pb].ptr(),
                b3: self.keep[self.i_xn_f16].ptr(),
                a0: e32, a1: 1, f0: eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("vit_layernorm_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut pln)?; }
        }

        // 1. All ViT Transformer blocks (27L Qwen3VL / 23L Inkling2v)
        for (il, lyr) in self.layers.iter().enumerate() {
            if il == 0 {
                let mut ln1 = AsrOpArgs {
                    b0: self.keep[self.i_h].ptr(),
                    b1: self.keep[lyr.ln1_w].ptr(),
                    b2: self.keep[lyr.ln1_b].ptr(),
                    b3: self.keep[self.i_xn_f16].ptr(),
                    a0: e32, a1: 0, f0: eps,
                    ..Default::default()
                };
                unsafe { self.kernels.launch("vit_layernorm_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut ln1)?; }
            }
            match &lyr.qkv {
                VitQkvCuda::Fused { w, b } => {
                    self.launch_gemm(true, *w, self.i_xn_f16, self.i_big_f16, Some(*b), 3 * e, n_pos, e, 0)?;
                    let mut rp = AsrOpArgs {
                        b0: self.keep[self.i_big_f16].ptr(),
                        b1: self.keep[self.i_pos_2d].ptr(),
                        b3: self.keep[self.i_q].ptr(),
                        b4: self.keep[self.i_k].ptr(),
                        b5: self.keep[self.i_v].ptr(),
                        a0: n32, a1: nh, a2: dh, a3: self.d_pad as u32, a4: 0,
                        f0: self.cfg.rope_base,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("vit_rope_qkv_f16", &LaunchConfig::new([n32, nh, 1], [128, 1, 1], &self.stream), &mut rp)?; }
                }
                VitQkvCuda::Split { wq, bq, wk, bk, wv, bv } => {
                    let kf = self.i_k_f16.unwrap();
                    let vf = self.i_v_f16.unwrap();
                    self.launch_gemm(true, *wq, self.i_xn_f16, self.i_big_f16, Some(*bq), e, n_pos, e, 0)?;
                    self.launch_gemm(true, *wk, self.i_xn_f16, kf, Some(*bk), e, n_pos, e, 0)?;
                    self.launch_gemm(true, *wv, self.i_xn_f16, vf, Some(*bv), e, n_pos, e, 0)?;
                    let mut rp = AsrOpArgs {
                        b0: self.keep[self.i_big_f16].ptr(),
                        b1: self.keep[kf].ptr(),
                        b2: self.keep[vf].ptr(),
                        b3: self.keep[self.i_q].ptr(),
                        b4: self.keep[self.i_k].ptr(),
                        b5: self.keep[self.i_v].ptr(),
                        b6: self.keep[self.i_pos_2d].ptr(),
                        a0: n32, a1: nh, a2: dh, a3: self.d_pad as u32, a4: 1,
                        f0: self.cfg.rope_base,
                        ..Default::default()
                    };
                    unsafe { self.kernels.launch("vit_rope_qkv_f16", &LaunchConfig::new([n32, nh, 1], [128, 1, 1], &self.stream), &mut rp)?; }
                }
            }

            // Bidirectional Tensor-Core FlashAttention-2 -> i_mid_f16 [N, E] F16
            let mut fa = AsrOpArgs {
                b0: self.keep[self.i_q].ptr(),
                b1: self.keep[self.i_k].ptr(),
                b2: self.keep[self.i_v].ptr(),
                b3: self.keep[self.i_mid_f16].ptr(),
                a0: n32, a1: nh, f0: attn_scale,
                ..Default::default()
            };
            unsafe { self.kernels.launch(fa_kernel, &LaunchConfig::new([n32.div_ceil(64), nh, 1], [128, 1, 1], &self.stream), &mut fa)?; }

            // attn_out GEMM (fused bias!) -> F32 i_sub_f32 -> fused LS + residual + ln2 -> i_xn_f16!
            self.launch_gemm(false, lyr.wo, self.i_mid_f16, self.i_sub_f32, Some(lyr.wo_b), e, n_pos, e, 0)?;
            let mut pa = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[self.i_sub_f32].ptr(),
                b3: lyr.ls1.map_or(0, |i| self.keep[i].ptr()),
                b4: self.keep[lyr.ln2_w].ptr(),
                b5: self.keep[lyr.ln2_b].ptr(),
                b6: self.keep[self.i_xn_f16].ptr(),
                a0: e32, a1: 1, f0: eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("vit_bias_ls_res_ln_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut pa)?; }

            // ffn_up GEMM with FUSED bias + GELU -> F16 i_mid_f16
            self.launch_gemm(true, lyr.up_w, self.i_xn_f16, self.i_mid_f16, Some(lyr.up_b), ff_pad, n_pos, e, gelu_act)?;

            // ffn_down GEMM (fused bias!) -> F32 i_sub_f32 -> fused LS + residual + NEXT layer's ln1 (or post_ln)!
            self.launch_gemm(false, lyr.dn_w, self.i_mid_f16, self.i_sub_f32, Some(lyr.dn_b), e, n_pos, ff_pad, 0)?;
            let next_ln = if il + 1 < self.layers.len() {
                Some((self.layers[il + 1].ln1_w, self.layers[il + 1].ln1_b))
            } else {
                self.post_ln
            };
            let mut pf = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[self.i_sub_f32].ptr(),
                b3: lyr.ls2.map_or(0, |i| self.keep[i].ptr()),
                b4: next_ln.map_or(0, |(w, _)| self.keep[w].ptr()),
                b5: next_ln.map_or(0, |(_, b)| self.keep[b].ptr()),
                b6: next_ln.map_or(0, |_| self.keep[self.i_xn_f16].ptr()),
                a0: e32, a1: u32::from(next_ln.is_some()), f0: eps,
                ..Default::default()
            };
            unsafe { self.kernels.launch("vit_bias_ls_res_ln_f16", &LaunchConfig::new([n32, 1, 1], [256, 1, 1], &self.stream), &mut pf)?; }
        }

        // 2. Spatial merge (Inkling2v only; Qwen3VL is already in (ty, tx, dy, dx) order in i_xn_f16!)
        if is_inkling {
            let mut mg = AsrOpArgs {
                b0: self.keep[self.i_h].ptr(),
                b1: self.keep[self.i_xn_f16].ptr(),
                a0: e32, a1: nx_p as u32, a2: nx as u32, a3: 1,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "vit_merge_f16",
                    &LaunchConfig::new([((4 * e) / 2).div_ceil(256) as u32, n_merged as u32, 1], [256, 1, 1], &self.stream),
                    &mut mg,
                )?;
            }
        }

        // 3. 2-layer Multimodal Projector MLP: `mm0` (fused bias + GELU -> F16) -> `mm1` (fused bias -> F32)!
        self.launch_gemm(true, self.i_mm0_w, self.i_xn_f16, self.i_mid_f16, self.i_mm0_b, m_dim, n_merged, m_dim, gelu_act)?;
        self.launch_gemm(false, self.i_mm1_w, self.i_mid_f16, self.i_mm_out, self.i_mm1_b, self.cfg.proj_dim, n_merged, m_dim, 0)
    }

    pub fn encode_image_bytes(&mut self, bytes: &[u8]) -> Result<EncodedImage> {
        let t0 = Instant::now();
        let use_cache = std::env::var("LUNATIC_NO_VISION_CACHE").ok().as_deref() != Some("1");
        let cache_key = if use_cache {
            let mut h1: u64 = 0xcbf29ce484222325;
            let mut h2: u64 = 0x84222325cbf29ce4;
            for &b in bytes {
                h1 ^= b as u64;
                h1 = h1.wrapping_mul(0x100000001b3);
                h2 = h2.wrapping_mul(0x9e3779b97f4a7c15) ^ (b as u64).wrapping_add(0x517cc1b727220a95);
            }
            Some((bytes.len(), h1, h2))
        } else {
            None
        };
        if let Some(ck) = cache_key {
            if let Some(pos) = self.img_cache.iter().position(|(k, _)| *k == ck) {
                let entry = self.img_cache.remove(pos);
                let mut hit = entry.1.clone();
                hit.encode_ms = t0.elapsed().as_secs_f64() * 1e3;
                self.img_cache.push(entry);
                if std::env::var_os("LUNATIC_PROFILE_VISION").is_some() {
                    eprintln!(
                        "  [vision cuda prof] cache hit ({}t) total={:.2}ms",
                        hit.n_tokens, hit.encode_ms
                    );
                }
                return Ok(hit);
            }
        }
        let t_pre = Instant::now();
        let (rw, rh, pw, ph, rgb_u8) = preprocess_image_rgb8(&self.cfg, bytes)?;
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;

        let nx_p = pw / self.cfg.patch_size;
        let ny_p = ph / self.cfg.patch_size;
        ensure!(
            nx_p > 0 && ny_p > 0 && nx_p % self.cfg.n_merge == 0 && ny_p % self.cfg.n_merge == 0,
            "invalid patch grid ({ny_p}x{nx_p}) for merge_size {}",
            self.cfg.n_merge
        );
        let nx = nx_p / self.cfg.n_merge;
        let ny = ny_p / self.cfg.n_merge;
        let n_merged = nx * ny;
        let n_patches = nx_p * ny_p;
        let n_pos = n_patches + usize::from(self.has_cls);
        ensure!(n_pos <= self.max_pos, "encoded image patches {n_pos} exceeds max_pos {}", self.max_pos);
        ensure!(rgb_u8.len() <= self.max_rgb_bytes, "rgb8 len {} exceeds cap {}", rgb_u8.len(), self.max_rgb_bytes);
        self.ensure_scratch_capacity(n_pos, n_merged, rgb_u8.len())?;

        let t_h2d = Instant::now();
        self.h_rgb.as_mut_slice()[..rgb_u8.len()].copy_from_slice(&rgb_u8);
        unsafe {
            self.keep[self.i_rgb_u8].write_from_ptr_async(0, self.h_rgb.as_ptr(), rgb_u8.len(), &self.stream)?;
        }
        let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;

        let t_gpu = Instant::now();
        let key = (rw, rh, nx_p, ny_p);
        let use_graph = std::env::var("VIT_NO_GRAPH").ok().as_deref() != Some("1");
        if use_graph {
            if !self.graphs.contains_key(&key) {
                if self.graphs.len() >= 16 {
                    if let Some(old_k) = self.graphs.keys().next().copied() {
                        self.graphs.remove(&old_k);
                    }
                }
                let cap = Graph::begin_capture_relaxed(&self.stream)?;
                self.launch_vit(rw, rh, n_pos, nx_p, ny_p)?;
                let ge = cap.end()?.instantiate(0)?;
                ge.upload(&self.stream)?;
                self.graphs.insert(key, ge);
            }
            self.graphs[&key].launch(&self.stream)?;
        } else {
            self.launch_vit(rw, rh, n_pos, nx_p, ny_p)?;
        }
        self.stream.synchronize()?;
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

        let out_bytes = n_merged * self.cfg.proj_dim * 4;
        let dst = &mut self.h_mm_out.as_mut_slice()[..out_bytes];
        self.keep[self.i_mm_out].read(0, dst)?;
        let embds: Vec<f32> = bytemuck::cast_slice(dst).to_vec();

        if std::env::var_os("LUNATIC_PROFILE_VISION").is_some() {
            eprintln!(
                "  [vision cuda prof] {}x{} ({n_pos}p -> {n_merged}t) dec+resize={pre_ms:.1}ms h2d={h2d_ms:.2}ms gpu={gpu_ms:.2}ms total={:.2}ms",
                pw, ph, t0.elapsed().as_secs_f64() * 1e3
            );
        }

        let out = EncodedImage {
            embds,
            nx,
            ny,
            n_tokens: n_merged,
            is_mrope: self.cfg.arch == VisionArch::Qwen3Vl,
            encode_ms: t0.elapsed().as_secs_f64() * 1e3,
        };
        if let Some(ck) = cache_key {
            const MAX_IMG_CACHE_ENTRIES: usize = 8;
            const MAX_IMG_CACHE_BYTES: usize = 128 << 20;
            let entry_bytes = out.embds.len() * 4;
            if entry_bytes <= MAX_IMG_CACHE_BYTES {
                self.img_cache.push((ck, out.clone()));
                while self.img_cache.len() > MAX_IMG_CACHE_ENTRIES
                    || self.img_cache.iter().map(|(_, e)| e.embds.len() * 4).sum::<usize>() > MAX_IMG_CACHE_BYTES
                {
                    self.img_cache.remove(0);
                }
            }
        }
        Ok(out)
    }
}
