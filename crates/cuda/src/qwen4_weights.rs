//! Native `sm_120a` Blackwell CUDA weight loader for Qwen4 (`RadixArk/Qwen4-35B-A3B-NVFP4`,
//! `Qwen/Qwen4-35B-A3B-FP8`, and BF16 `Qwen/Qwen4-35B-A3B`) plus zero-copy mmap PLE Engram table.

use crate::params::{Ink2MoeRepackArgs, Q4QuantNvfp4Args};
use crate::qwen4_config::Qwen4HfConfig;
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, MemBuffer, Stream};
use crate::safetensors::{Dtype, Safetensors};
use crate::weights::{upload_bytes, upload_f32s, DevExperts, LinearWeight};
use anyhow::{bail, ensure, Context as _, Result};
use half::bf16;

mod mxfp8;

fn bf16_bytes_to_f32_vec(raw: &[u8], add_one: bool) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        let v = bf16::from_le_bytes([c[0], c[1]]).to_f32();
        out.push(if add_one { v + 1.0 } else { v });
    }
    out
}

fn read_norm_f32(st: &Safetensors, name: &str, shape: &[usize], add_one: bool) -> Result<Vec<f32>> {
    let info = st.info(name).with_context(|| format!("missing norm tensor {name}"))?;
    ensure!(info.shape == shape, "{name}: shape {:?} != expected {:?}", info.shape, shape);
    match info.dtype {
        Dtype::Bf16 => Ok(bf16_bytes_to_f32_vec(st.get(name, Dtype::Bf16, shape)?, add_one)),
        Dtype::F32 => {
            let raw = st.get(name, Dtype::F32, shape)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if add_one { v + 1.0 } else { v }
                })
                .collect())
        }
        other => bail!("{name}: unsupported norm dtype {other:?}"),
    }
}

fn read_scalar_f32(st: &Safetensors, name: &str) -> Result<f32> {
    let info = st.info(name).with_context(|| format!("missing scalar tensor {name}"))?;
    let raw = st.get(name, info.dtype, &info.shape)?;
    match info.dtype {
        Dtype::F32 => Ok(f32::from_le_bytes(raw[0..4].try_into().unwrap())),
        Dtype::Bf16 => Ok(bf16::from_le_bytes([raw[0], raw[1]]).to_f32()),
        other => bail!("{name}: unsupported scalar dtype {other:?}"),
    }
}

fn read_i64_vec(st: &Safetensors, name: &str) -> Result<Vec<i64>> {
    let info = st.info(name).with_context(|| format!("missing i64 tensor {name}"))?;
    let raw = st.get(name, Dtype::I64, &info.shape)?;
    Ok(raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn read_bf16_tensor_bytes(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
    let info = st.info(name).with_context(|| format!("missing tensor {name}"))?;
    ensure!(info.shape == shape, "{name}: shape {:?} != expected {:?}", info.shape, shape);
    match info.dtype {
        Dtype::Bf16 => Ok(st.get(name, Dtype::Bf16, shape)?.to_vec()),
        Dtype::F32 => {
            let raw = st.get(name, Dtype::F32, shape)?;
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("{name}: expected BF16/F32, got {other:?}"),
    }
}

#[inline]
fn e4m3_to_f32_host(c: u8) -> f32 {
    let s = ((c & 0x80) as u32) << 24;
    let e = ((c >> 3) & 0x0F) as u32;
    let m = (c & 0x07) as u32;
    if e == 15 && m == 7 {
        return 0.0;
    }
    if e == 0 {
        let v = (m as f32) * (1.0 / 512.0);
        return if s != 0 { -v } else { v };
    }
    f32::from_bits(s | ((e + 120) << 23) | (m << 20))
}

fn build_e4m3_lut(scale: f32) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for c in 0..256usize {
        lut[c] = bf16::from_f32(e4m3_to_f32_host(c as u8) * scale).to_bits();
    }
    lut
}

/// Zero-copy `mmap`-backed PLE Engram n-gram table (supports both sharded FP8 E4M3 and BF16 HF checkpoints).
/// Keeps 0 bytes in GPU VRAM; gathers 16 rows (`2 KB`) per token directly from OS page cache / RAM!
pub struct Qwen4PleTable {
    _st: Safetensors,
    shards: Vec<(*const u8, usize)>, // (ptr, n_rows) per shard
    prefix_rows: Vec<usize>,         // cumulative starting row of each shard
    warm_ranges: Vec<(std::path::PathBuf, u64, u64)>,
    total_bytes: usize,
    head_dim: usize,
    is_fp8: bool,
    fp8_lut: [u16; 256],
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub eos_token_id: u32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_vocab_sizes: Vec<u32>,
}

pub struct Qwen4DevicePle {
    pub shards: Vec<DeviceBuffer>,
    pub d_shard_ptrs: DeviceBuffer,
    pub d_prefix_rows: DeviceBuffer,
    pub fp8_lut: Option<DeviceBuffer>,
    pub multipliers: [u64; 8],
    pub head_offsets: [u32; 32],
    pub head_vocab_sizes: [u32; 32],
    pub n_shards: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub eos_token_id: u32,
    pub is_fp8: bool,
}

unsafe impl Send for Qwen4PleTable {}
unsafe impl Sync for Qwen4PleTable {}

impl Qwen4PleTable {
    pub fn open(dir: &std::path::Path, cfg: &Qwen4HfConfig, prefix: &str) -> Result<Option<Self>> {
        let Some(pl) = cfg.ple_layer else {
            return Ok(None);
        };
        let st = Safetensors::open_dir(dir)?;
        let base = format!("{prefix}layers.{pl}.ple.ple_embedding");
        let mults: Vec<u64> = read_i64_vec(&st, &format!("{base}.layer_multipliers"))?
            .into_iter()
            .map(|v| v as u64)
            .collect();
        let offs: Vec<u32> = read_i64_vec(&st, &format!("{base}.ngram_heads_offsets"))?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let vsz: Vec<u32> = read_i64_vec(&st, &format!("{base}.ngram_heads_vocab_sizes"))?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let nh = cfg.ple_n_heads();
        let hdim = cfg.ple_head_dim();
        ensure!(
            mults.len() >= cfg.ngram_size && offs.len() >= nh && vsz.len() >= nh,
            "short PLE hash constant tensors"
        );

        let scale_name = format!("{base}.ngram_embedding.weight_scale");
        let scale = if st.has(&scale_name) {
            read_scalar_f32(&st, &scale_name)?
        } else {
            1.0
        };

        let mut shards = Vec::new();
        let mut prefix_rows = Vec::new();
        let mut total_rows = 0usize;
        let mut is_fp8 = false;

        let single_name = format!("{base}.ngram_embedding.weight");
        let mut warm_ranges: Vec<(std::path::PathBuf, u64, u64)> = Vec::new();
        if let Some(info) = st.info(&single_name) {
            is_fp8 = info.dtype == Dtype::F8E4M3;
            let raw = st.get(&single_name, info.dtype, &info.shape)?;
            unsafe {
                libc::madvise(raw.as_ptr() as *mut libc::c_void, raw.len(), libc::MADV_RANDOM);
            }
            if let Some(r) = st.tensor_file_range(&single_name) {
                warm_ranges.push(r);
            }
            prefix_rows.push(0);
            shards.push((raw.as_ptr(), info.shape[0]));
            total_rows += info.shape[0];
        } else {
            for s in 0..cfg.split_ngram_parts {
                let sname = format!("{base}.ngram_embedding.shard_{s}.weight");
                let info = st
                    .info(&sname)
                    .with_context(|| format!("missing PLE shard {sname}"))?;
                ensure!(info.shape.len() == 2 && info.shape[1] == hdim, "{sname}: bad shape {:?}", info.shape);
                if s == 0 {
                    is_fp8 = info.dtype == Dtype::F8E4M3;
                }
                let raw = st.get(&sname, info.dtype, &info.shape)?;
                unsafe {
                    libc::madvise(raw.as_ptr() as *mut libc::c_void, raw.len(), libc::MADV_RANDOM);
                }
                if let Some(r) = st.tensor_file_range(&sname) {
                    warm_ranges.push(r);
                }
                prefix_rows.push(total_rows);
                shards.push((raw.as_ptr(), info.shape[0]));
                total_rows += info.shape[0];
            }
        }
        ensure!(total_rows > 0, "empty PLE table");

        let elem_b = if is_fp8 { 1usize } else { 2usize };
        let total_ple_bytes = total_rows.saturating_mul(hdim).saturating_mul(elem_b);

        Ok(Some(Self {
            _st: st,
            shards,
            prefix_rows,
            warm_ranges,
            total_bytes: total_ple_bytes,
            head_dim: hdim,
            is_fp8,
            fp8_lut: build_e4m3_lut(scale),
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            n_heads: nh,
            eos_token_id: cfg.eos_token_id,
            multipliers: mults,
            head_offsets: offs,
            head_vocab_sizes: vsz,
        }))
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Warm strictly the PLE tensor byte ranges into OS page cache in the background when host
    /// RAM has >= 2x headroom (skipped when PLE is uploaded directly to device memory).
    pub fn spawn_background_warm(&mut self) {
        let warm_ranges = std::mem::take(&mut self.warm_ranges);
        if self.total_bytes < (64 << 20)
            || warm_ranges.is_empty()
            || std::env::var("LUNATIC_NO_PLE_WARM").ok().as_deref() == Some("1")
        {
            return;
        }
        let mem_avail = crate::host::integrated_host_memory()
            .or_else(crate::runtime::available_host_memory)
            .unwrap_or(0);
        if mem_avail < self.total_bytes.saturating_mul(2) {
            return;
        }
        std::thread::spawn(move || {
            for (p, off, len) in warm_ranges {
                if let Ok(f) = std::fs::File::open(&p) {
                    use std::os::unix::io::AsRawFd;
                    let fd = f.as_raw_fd();
                    let step: u64 = 64 << 20;
                    let mut done = 0u64;
                    while done < len {
                        let take = (len - done).min(step);
                        crate::host::fadvise::will_need(fd, off + done, take);
                        done += take;
                    }
                }
            }
        });
    }

    pub fn try_upload_device(&self, ctx: &Context) -> Result<Option<Qwen4DevicePle>> {
        if self.shards.is_empty() || self.shards.len() > 256 || self.n_heads > 32 || self.ngram_size > 8 {
            return Ok(None);
        }
        let elem_b = if self.is_fp8 { 1usize } else { 2usize };
        let mut dev_shards = Vec::with_capacity(self.shards.len());
        let mut shard_ptrs = Vec::with_capacity(self.shards.len());
        let mut prefix_rows = Vec::with_capacity(self.shards.len());
        for (si, &(ptr, nrows)) in self.shards.iter().enumerate() {
            let bytes_len = nrows.saturating_mul(self.head_dim).saturating_mul(elem_b);
            let buf = DeviceBuffer::alloc(ctx, bytes_len)?;
            let chunk_b = 64usize << 20;
            let mut off = 0usize;
            while off < bytes_len {
                let take = (bytes_len - off).min(chunk_b);
                let src_ptr = unsafe { ptr.add(off) };
                let src = unsafe { std::slice::from_raw_parts(src_ptr, take) };
                buf.write(off, src)?;
                let page = 4096usize;
                let p_beg = (src_ptr as usize).next_multiple_of(page);
                let p_end = (src_ptr as usize + take) & !(page - 1);
                if p_end > p_beg {
                    unsafe {
                        libc::madvise(p_beg as *mut libc::c_void, p_end - p_beg, libc::MADV_DONTNEED);
                    }
                }
                off += take;
            }
            shard_ptrs.push(buf.ptr());
            prefix_rows.push(self.prefix_rows[si] as u32);
            dev_shards.push(buf);
        }
        let d_shard_ptrs = DeviceBuffer::alloc(ctx, shard_ptrs.len() * 8)?;
        d_shard_ptrs.write(0, bytemuck::cast_slice(&shard_ptrs))?;
        let d_prefix_rows = DeviceBuffer::alloc(ctx, prefix_rows.len() * 4)?;
        d_prefix_rows.write(0, bytemuck::cast_slice(&prefix_rows))?;
        let fp8_lut = if self.is_fp8 {
            let lut_buf = DeviceBuffer::alloc(ctx, 512)?;
            lut_buf.write(0, bytemuck::cast_slice(&self.fp8_lut))?;
            Some(lut_buf)
        } else {
            None
        };
        let mut multipliers = [0u64; 8];
        let m_take = self.multipliers.len().min(8);
        multipliers[..m_take].copy_from_slice(&self.multipliers[..m_take]);
        let mut head_offsets = [0u32; 32];
        let mut head_vocab_sizes = [0u32; 32];
        head_offsets[..self.n_heads].copy_from_slice(&self.head_offsets[..self.n_heads]);
        head_vocab_sizes[..self.n_heads].copy_from_slice(&self.head_vocab_sizes[..self.n_heads]);
        Ok(Some(Qwen4DevicePle {
            shards: dev_shards,
            d_shard_ptrs,
            d_prefix_rows,
            fp8_lut,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            n_shards: self.shards.len(),
            ngram_size: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            eos_token_id: self.eos_token_id,
            is_fp8: self.is_fp8,
        }))
    }

    /// Exact port of `Qwen4ExpTextNGramEmbedding` hash for one token.
    #[inline]
    pub fn compute_rows(&self, tok: u32, prev_newest_first: &[Option<u32>], out_rows: &mut [u32]) {
        let ng = self.ngram_size;
        let eos = self.eos_token_id;
        let mut ctx = [0u64; 8];
        ctx[0] = tok as u64;
        let mut cut = false;
        for s in 1..ng {
            let prev_t = if cut {
                None
            } else {
                prev_newest_first.get(s - 1).copied().flatten()
            };
            match prev_t {
                Some(t) if t != eos => ctx[s] = t as u64,
                _ => {
                    cut = true;
                    ctx[s] = eos as u64;
                }
            }
        }
        for n in 2..=ng {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.multipliers[j]);
            }
            let base = (n - 2) * self.heads_per_ngram;
            for g in 0..self.heads_per_ngram {
                let hi = base + g;
                let vsz = self.head_vocab_sizes[hi] as u64;
                let off = self.head_offsets[hi];
                out_rows[hi] = ((mixed % vsz) as u32) + off;
            }
        }
    }

    /// Gather `n_heads` (`16`) rows for one token into `dst_bf16_u16` (`[2048]` BF16 raw u16s).
    #[inline]
    pub fn gather_token_bf16(&self, tok: u32, prev_newest_first: &[Option<u32>], dst_bf16_u16: &mut [u16]) {
        let mut rows = [0u32; 32];
        self.compute_rows(tok, prev_newest_first, &mut rows[..self.n_heads]);
        let hd = self.head_dim;
        for h in 0..self.n_heads {
            let r = rows[h] as usize;
            // Binary search shard containing global row `r`
            let si = match self.prefix_rows.binary_search(&r) {
                Ok(i) => i,
                Err(i) => i - 1,
            };
            let local_r = r - self.prefix_rows[si];
            let (ptr, _nrows) = self.shards[si];
            let dst = &mut dst_bf16_u16[h * hd..(h + 1) * hd];
            if self.is_fp8 {
                let src = unsafe { std::slice::from_raw_parts(ptr.add(local_r * hd), hd) };
                for d in 0..hd {
                    dst[d] = self.fp8_lut[src[d] as usize];
                }
            } else {
                let src = unsafe { std::slice::from_raw_parts(ptr.add(local_r * hd * 2) as *const u16, hd) };
                dst.copy_from_slice(src);
            }
        }
    }
}

pub struct Qwen4HcWeights {
    pub norm: DeviceBuffer,        // f32 [hc * H] (pre-folded 1 + w)
    pub down_inject: LinearWeight, // [lr + (hc if has_inject else 0), hc * H]
    pub up: LinearWeight,          // [hc * H, lr]
    pub has_inject: bool,
}

pub struct Qwen4PleWeights {
    pub kv_proj: LinearWeight,     // [(hc + 1) * H, ple_embed_dim] ([key_proj; value_proj])
    pub norm_key: DeviceBuffer,    // f32 [hc * H] (pre-folded 1 + w)
    pub norm_query: DeviceBuffer,  // f32 [hc * H] (pre-folded 1 + w)
    pub norm_conv: DeviceBuffer,   // f32 [hc * H] (pre-folded 1 + w)
    pub conv1d: DeviceBuffer,      // f32 [hc * H, kern]
}

pub struct Qwen4GdnWeights {
    pub qkvz_ba: LinearWeight,     // [conv_dim + val_dim + 2 * n_v_heads, H] ([in_proj_qkv; in_proj_z; in_proj_b; in_proj_a])
    pub conv1d: DeviceBuffer,      // f32 [conv_dim, kern]
    pub dt_bias: DeviceBuffer,     // f32 [n_v_heads]
    pub ssm_a: DeviceBuffer,       // f32 [n_v_heads] (-exp(A_log))
    pub ssm_norm: DeviceBuffer,    // f32 [d_state] (standard, NOT +1!)
    pub out_proj: LinearWeight,    // [H, val_dim]
}

pub struct Qwen4QsaWeights {
    pub qkv_idx: LinearWeight,     // [nh*2*hd + 2*nkv*hd + (idx_nh+1)*idx_hd, H]
    pub q_norm: DeviceBuffer,      // f32 [hd] (pre-folded 1 + w)
    pub k_norm: DeviceBuffer,      // f32 [hd] (pre-folded 1 + w)
    pub idx_q_norm: DeviceBuffer,  // f32 [idx_hd] (pre-folded 1 + w)
    pub idx_k_norm: DeviceBuffer,  // f32 [idx_hd] (pre-folded 1 + w)
    pub o_proj: LinearWeight,      // [H, nh * hd]
}

pub enum Qwen4MixerWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

pub struct Qwen4LayerWeights {
    pub ple: Option<Qwen4PleWeights>,
    pub attn_hc: Qwen4HcWeights,
    pub mixer: Qwen4MixerWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub gate_w: DeviceBuffer,       // bf16 [n_experts, H]
    pub experts: DevExperts,        // NVFP4 or MXFP8
    pub shexp_gate_inp: DeviceBuffer, // bf16 [H]
    pub shexp_w13: LinearWeight,    // [2 * inter_sh, H] ([gate_proj; up_proj])
    pub shexp_down: LinearWeight,   // [H, inter_sh]
}

pub struct Qwen4Weights {
    pub embed_w: MemBuffer,         // bf16 [vocab, H] (pinned host-mapped -> 0 VRAM!)
    pub head_hc: Qwen4HcWeights,    // final hyper_connection_mixer (has_inject = false)
    pub lm_head: LinearWeight,      // [local_vocab, H] (FP8 row-wise by default, vocab-sharded at TP=2)
    pub local_vocab: usize,
    pub vocab_off: usize,
    pub layers: Vec<Qwen4LayerWeights>,
    pub ple_table: Option<Qwen4PleTable>,
    pub device_ple: Option<Qwen4DevicePle>,
    /// How the routed MoE experts are stored (native NVFP4 vs. re-quantized on load).
    pub experts_precision: Qwen4ExpertsPrecision,
}

/// Actual GPU storage for the routed experts. MXFP8 keeps 8-bit values but
/// changes the scale grid; it is not bit-exact HF block FP8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4ExpertsPrecision {
    /// Checkpoint stores NVFP4 experts natively; no re-quantization.
    NativeNvfp4,
    /// HF E4M3 weights rescaled to E4M3 + one UE8M0 scale per 32 values.
    Mxfp8,
    /// FP8 (E4M3, 128x128 block-wise) experts re-quantized to NVFP4 on load.
    RequantizedFromFp8,
    /// BF16 experts re-quantized to NVFP4 on load.
    RequantizedFromBf16,
    /// F32 experts re-quantized to NVFP4 on load.
    RequantizedFromF32,
}

impl Qwen4ExpertsPrecision {
    fn from_src_dtype(dtype: Dtype, nvfp4_moe: bool) -> Result<Self> {
        Ok(match dtype {
            Dtype::U8 => Self::NativeNvfp4,
            Dtype::F8E4M3 if !nvfp4_moe => Self::Mxfp8,
            Dtype::F8E4M3 => Self::RequantizedFromFp8,
            Dtype::Bf16 => Self::RequantizedFromBf16,
            Dtype::F32 => Self::RequantizedFromF32,
            other => bail!("unsupported MoE expert source dtype {other:?}"),
        })
    }

    /// True when the checkpoint's experts were converted to 4-bit NVFP4 at load time.
    pub fn is_requantized(self) -> bool {
        !matches!(self, Self::NativeNvfp4 | Self::Mxfp8)
    }

    /// Compact label for `backend_summary()` / perf banners:
    /// `mxfp8`, `nvfp4(native)` or `nvfp4(requantized:SOURCE)`.
    pub fn label(self) -> &'static str {
        match self {
            Self::NativeNvfp4 => "nvfp4(native)",
            Self::Mxfp8 => "mxfp8",
            Self::RequantizedFromFp8 => "nvfp4(requantized:fp8)",
            Self::RequantizedFromBf16 => "nvfp4(requantized:bf16)",
            Self::RequantizedFromF32 => "nvfp4(requantized:f32)",
        }
    }

    /// Human-readable name of the checkpoint precision the experts came from.
    pub fn source_label(self) -> &'static str {
        match self {
            Self::NativeNvfp4 => "native NVFP4",
            Self::Mxfp8 | Self::RequantizedFromFp8 => "FP8 (E4M3, 128x128 blocked)",
            Self::RequantizedFromBf16 => "BF16",
            Self::RequantizedFromF32 => "F32",
        }
    }
}

fn slice_2d_cols(raw: &[u8], rows: usize, full_row_bytes: usize, col_byte0: usize, local_row_bytes: usize) -> Vec<u8> {
    if col_byte0 == 0 && local_row_bytes == full_row_bytes {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(rows * local_row_bytes);
    for r in 0..rows {
        let base = r * full_row_bytes + col_byte0;
        out.extend_from_slice(&raw[base..base + local_row_bytes]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn repack_moe_buf(
    ctx: &Context,
    stream: &Stream,
    kernels: &Kernels,
    staging: &DeviceBuffer,
    kname: &str,
    src_bytes: &[u8],
    n_experts: usize,
    rows: usize,
    row_bytes: usize,
    col_div: usize,
) -> Result<DeviceBuffer> {
    ctx.bind()?;
    staging.write_async(0, src_bytes, stream)?;
    let dst = DeviceBuffer::alloc(ctx, src_bytes.len().max(16))?;
    let mut rp = Ink2MoeRepackArgs {
        src: staging.ptr(),
        dst: dst.ptr(),
        n_experts: n_experts as i32,
        rows: rows as i32,
        row_bytes: row_bytes as i32,
        _pad: 0,
    };
    let grid = [((rows / 16) * (row_bytes / col_div)) as u32, n_experts as u32, 1];
    unsafe { kernels.launch(kname, &LaunchConfig::new(grid, [32, 1, 1], stream), &mut rp)? };
    Ok(dst)
}

fn load_hc_weights(
    ctx: &Context,
    stream: &Stream,
    kernels: &Kernels,
    st: &Safetensors,
    base: &str,
    h: usize,
    hc: usize,
    lr: usize,
    has_inject: bool,
    use_fp8: bool,
) -> Result<Qwen4HcWeights> {
    let hc_dim = hc * h;
    let norm = upload_f32s(ctx, &read_norm_f32(st, &format!("{base}.hc_norm.weight"), &[hc_dim], true)?)?;
    let down_b = read_bf16_tensor_bytes(st, &format!("{base}.input_mix_weight_down.weight"), &[lr, hc_dim])?;
    let down_rows = if has_inject { lr + hc } else { lr };
    let down_buf = if has_inject {
        let inj_b = read_bf16_tensor_bytes(st, &format!("{base}.block_inject_weight.weight"), &[hc, hc_dim])?;
        let mut cat = Vec::with_capacity(down_b.len() + inj_b.len());
        cat.extend_from_slice(&down_b);
        cat.extend_from_slice(&inj_b);
        upload_bytes(ctx, &cat)?
    } else {
        upload_bytes(ctx, &down_b)?
    };
    let up_buf = upload_bytes(ctx, &read_bf16_tensor_bytes(st, &format!("{base}.input_mix_weight_up.weight"), &[hc_dim, lr])?)?;
    let down_inject = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, down_buf, down_rows, hc_dim, use_fp8)?;
    let up = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, up_buf, hc_dim, lr, use_fp8)?;
    Ok(Qwen4HcWeights {
        norm,
        down_inject,
        up,
        has_inject,
    })
}

/// Quantize a single FP8-128x128 or BF16 matrix into NVFP4 `(codes, scales, amax)` on GPU.
#[allow(clippy::too_many_arguments)]
fn quant_matrix_to_nvfp4_gpu(
    stream: &Stream,
    kernels: &Kernels,
    src_dev: &DeviceBuffer,
    scale_dev: Option<&DeviceBuffer>,
    dst_codes_ptr: u64,
    dst_scales_ptr: u64,
    dst_amax_ptr: u64,
    scratch_max: &DeviceBuffer,
    rows: usize,
    cols: usize,
    scale_cols: usize,
    blk_size: i32,
) -> Result<()> {
    scratch_max.zero_async(stream)?;
    let mut qa = Q4QuantNvfp4Args {
        src: src_dev.ptr(),
        src_scale: scale_dev.map_or(0, |b| b.ptr()),
        dst_codes: dst_codes_ptr,
        dst_scales: dst_scales_ptr,
        dst_amax: dst_amax_ptr,
        scratch_max: scratch_max.ptr(),
        rows: rows as i32,
        cols: cols as i32,
        scale_cols: scale_cols as i32,
        blk_size,
    };
    let lcfg = LaunchConfig::new([rows as u32, 1, 1], [128, 1, 1], stream);
    unsafe {
        kernels.launch("q4_quant_nvfp4_max", &lcfg, &mut qa)?;
        kernels.launch("q4_quant_nvfp4_pack", &lcfg, &mut qa)?;
    }
    Ok(())
}

impl Qwen4Weights {
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        dir: &std::path::Path,
        cfg: &Qwen4HfConfig,
        use_fp8_dense: bool,
        use_fp8_lm_head: bool,
    ) -> Result<Self> {
        Self::load_sharded(ctx, stream, kernels, dir, cfg, cfg, use_fp8_dense, use_fp8_lm_head, 0, 1, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_sharded(
        ctx: &Context,
        stream: &Stream,
        kernels: &Kernels,
        dir: &std::path::Path,
        full_cfg: &Qwen4HfConfig,
        local_cfg: &Qwen4HfConfig,
        use_fp8_dense: bool,
        use_fp8_lm_head: bool,
        rank: usize,
        tp_size: usize,
        shared_embed: Option<&MemBuffer>,
    ) -> Result<Self> {
        Self::load_sharded_with_mode(ctx, stream, kernels, dir, full_cfg, local_cfg, use_fp8_dense,
            use_fp8_lm_head, rank, tp_size, shared_embed, crate::runner::env_flag("LUNATIC_QWEN4_NVFP4_MOE"))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_sharded_with_mode(
        ctx: &Context, stream: &Stream, kernels: &Kernels, dir: &std::path::Path,
        full_cfg: &Qwen4HfConfig, local_cfg: &Qwen4HfConfig, use_fp8_dense: bool,
        use_fp8_lm_head: bool, rank: usize, tp_size: usize, shared_embed: Option<&MemBuffer>,
        nvfp4_moe: bool,
    ) -> Result<Self> {
        ensure!(tp_size == 1 || tp_size == 2, "unsupported tp_size={tp_size}");
        ensure!(rank < tp_size, "rank {rank} >= tp_size {tp_size}");
        let cfg = full_cfg;
        let st = Safetensors::open_dir(dir)?;
        let prefix = if st.has("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else {
            "model."
        };
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let lr = cfg.hc_lowrank;
        let e = cfg.num_experts;
        let inter_f = full_cfg.moe_intermediate_size;
        let inter = local_cfg.moe_intermediate_size;
        let inter_sh_f = full_cfg.shared_expert_intermediate_size;
        let inter_sh = local_cfg.shared_expert_intermediate_size;

        let embed_bytes = st.get(&format!("{prefix}embed_tokens.weight"), Dtype::Bf16, &[cfg.vocab_size, h])?;
        let embed_w = if let Some(sh) = shared_embed {
            sh.share_for_context(ctx, embed_bytes)?
        } else {
            MemBuffer::upload_host_mapped_or_device(ctx, embed_bytes)?
        };

        let head_hc = load_hc_weights(
            ctx,
            stream,
            kernels,
            &st,
            &format!("{prefix}hyper_connection_mixer"),
            h,
            hc,
            lr,
            false,
            use_fp8_dense,
        )?;

        let lm_name = if cfg.tie_word_embeddings || !st.has("lm_head.weight") {
            format!("{prefix}embed_tokens.weight")
        } else {
            "lm_head.weight".to_string()
        };
        let (vocab_off, local_vocab) = if tp_size == 1 {
            (0usize, cfg.vocab_size)
        } else {
            let v_half = (cfg.vocab_size / 2) & !15usize;
            if rank == 0 {
                (0, v_half)
            } else {
                (v_half, cfg.vocab_size - v_half)
            }
        };
        let lm_full_b = read_bf16_tensor_bytes(&st, &lm_name, &[cfg.vocab_size, h])?;
        let lm_slice_b = &lm_full_b[vocab_off * h * 2..(vocab_off + local_vocab) * h * 2];
        let lm_bf16 = upload_bytes(ctx, lm_slice_b)?;
        let lm_head = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, lm_bf16, local_vocab, h, use_fp8_lm_head)?;

        // Reject impossible FP8 loads before converting dozens of layers. Never
        // silently choose a different expert precision based on free memory.
        let mx_layers = (0..cfg.num_hidden_layers).filter(|l| {
            let base = format!("{prefix}layers.{l}.mlp.experts");
            !nvfp4_moe && st.info(&format!("{base}.0.gate_proj.weight"))
                .or_else(|| st.info(&format!("{base}.gate_up_proj")))
                .is_some_and(|info| info.dtype == Dtype::F8E4M3)
        }).count();
        if mx_layers > 0 {
            let bytes = mx_layers as u128 * e as u128 * 3 * inter as u128 * h as u128 * 33 / 32;
            let free = ctx.memory_for_slots()?;
            ensure!(bytes <= free as u128,
                "Qwen4 MXFP8 experts alone require {:.2} GiB on rank {rank}, only {:.2} GiB free; \
                 use a larger GPU, TP=2 or opt into lossy 4-bit RTN with --nvfp4-moe",
                bytes as f64 / 1073741824.0, free as f64 / 1073741824.0);
        }
        // Only the NVFP4 path requires full-layer host staging.
        let w13_bytes_total = e * 2 * inter * (h / 2);
        let s13_bytes_total = e * 2 * inter * (h / 16);
        let w2_bytes_total = e * h * (inter / 2);
        let s2_bytes_total = e * h * (inter / 16);
        let all_mx = mx_layers == cfg.num_hidden_layers;
        let staging_bytes = if all_mx { e.min(32) * inter * h } else { w13_bytes_total.max(w2_bytes_total) };
        let repack_staging = DeviceBuffer::alloc(ctx, staging_bytes.max(16))?;
        let nv_staging = |bytes| vec![0u8; if all_mx { 0 } else { bytes }];
        let mut host_w13 = nv_staging(w13_bytes_total);
        let mut host_s13 = nv_staging(s13_bytes_total);
        let mut host_w2 = nv_staging(w2_bytes_total);
        let mut host_s2 = nv_staging(s2_bytes_total);
        let mut host_a13 = vec![0.0f32; 2 * e];
        let mut host_a2 = vec![0.0f32; e];

        // Optional GPU staging for FP8-128x128 or BF16 checkpoints
        let mut q_src_staging: Option<DeviceBuffer> = None;
        let mut q_sc_staging: Option<DeviceBuffer> = None;
        let mut q_scratch_max: Option<DeviceBuffer> = None;
        let mut q_tmp_codes: Option<DeviceBuffer> = None;
        let mut q_tmp_scales: Option<DeviceBuffer> = None;
        let mut q_tmp_amax: Option<DeviceBuffer> = None;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut experts_precision: Option<Qwen4ExpertsPrecision> = None;
        let mut experts_mixed = false;
        let mut requantized = None;
        for l in 0..cfg.num_hidden_layers {
            let p = format!("{prefix}layers.{l}");

            // Optional PLE layer weights
            let ple = if cfg.ple_layer == Some(l) {
                let pb = format!("{p}.ple");
                let key_b = read_bf16_tensor_bytes(&st, &format!("{pb}.key_proj.weight"), &[hc * h, cfg.ple_embed_dim])?;
                let val_b = read_bf16_tensor_bytes(&st, &format!("{pb}.value_proj.weight"), &[h, cfg.ple_embed_dim])?;
                let mut kv_cat = Vec::with_capacity(key_b.len() + val_b.len());
                kv_cat.extend_from_slice(&key_b);
                kv_cat.extend_from_slice(&val_b);
                let kv_bf16 = upload_bytes(ctx, &kv_cat)?;
                let kv_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, kv_bf16, (hc + 1) * h, cfg.ple_embed_dim, use_fp8_dense)?;
                let norm_key = upload_f32s(ctx, &read_norm_f32(&st, &format!("{pb}.norm_key.weight"), &[hc * h], true)?)?;
                let norm_query = upload_f32s(ctx, &read_norm_f32(&st, &format!("{pb}.norm_query.weight"), &[hc * h], true)?)?;
                let norm_conv = upload_f32s(ctx, &read_norm_f32(&st, &format!("{pb}.norm_conv.weight"), &[hc * h], true)?)?;
                let cw_info = st.info(&format!("{pb}.conv1d.weight")).context("missing ple.conv1d.weight")?;
                let cw_f32 = read_norm_f32(&st, &format!("{pb}.conv1d.weight"), &cw_info.shape, false)?;
                let conv1d = upload_f32s(ctx, &cw_f32)?;
                Some(Qwen4PleWeights {
                    kv_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d,
                })
            } else {
                None
            };

            let attn_hc = load_hc_weights(ctx, stream, kernels, &st, &format!("{p}.attn_hyper_connection"), h, hc, lr, true, use_fp8_dense)?;

            let mixer = if cfg.is_linear_layer[l] {
                let lb = format!("{p}.linear_attn");
                let cd_f = full_cfg.gdn_conv_dim();
                let vd_f = full_cfg.gdn_val_dim();
                let kd_f = full_cfg.gdn_key_dim();
                let nv_f = full_cfg.linear_num_value_heads;
                let cd_l = local_cfg.gdn_conv_dim();
                let vd_l = local_cfg.gdn_val_dim();
                let kd_l = local_cfg.gdn_key_dim();
                let nv_l = local_cfg.linear_num_value_heads;
                let ds = full_cfg.linear_value_head_dim;
                let row_b = h * 2;

                // Contiguous grouped HF layout (`hk = hv / (nv / nk)`): slice Q, K, V, Z, B, A independently by rank!
                let qkv_f = read_bf16_tensor_bytes(&st, &format!("{lb}.in_proj_qkv.weight"), &[cd_f, h])?;
                let z_f = read_bf16_tensor_bytes(&st, &format!("{lb}.in_proj_z.weight"), &[vd_f, h])?;
                let b_f = read_bf16_tensor_bytes(&st, &format!("{lb}.in_proj_b.weight"), &[nv_f, h])?;
                let a_f = read_bf16_tensor_bytes(&st, &format!("{lb}.in_proj_a.weight"), &[nv_f, h])?;
                let mut qkvz_ba_cat = Vec::with_capacity((cd_l + vd_l + 2 * nv_l) * row_b);
                let q0 = rank * kd_l;
                let k0 = kd_f + rank * kd_l;
                let v0 = 2 * kd_f + rank * vd_l;
                qkvz_ba_cat.extend_from_slice(&qkv_f[q0 * row_b..(q0 + kd_l) * row_b]);
                qkvz_ba_cat.extend_from_slice(&qkv_f[k0 * row_b..(k0 + kd_l) * row_b]);
                qkvz_ba_cat.extend_from_slice(&qkv_f[v0 * row_b..(v0 + vd_l) * row_b]);
                qkvz_ba_cat.extend_from_slice(&z_f[(rank * vd_l) * row_b..((rank + 1) * vd_l) * row_b]);
                qkvz_ba_cat.extend_from_slice(&b_f[(rank * nv_l) * row_b..((rank + 1) * nv_l) * row_b]);
                qkvz_ba_cat.extend_from_slice(&a_f[(rank * nv_l) * row_b..((rank + 1) * nv_l) * row_b]);
                let qkvz_ba_bf16 = upload_bytes(ctx, &qkvz_ba_cat)?;
                let qkvz_ba = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, qkvz_ba_bf16, cd_l + vd_l + 2 * nv_l, h, use_fp8_dense)?;

                let cw_info = st.info(&format!("{lb}.conv1d.weight")).context("missing linear_attn.conv1d.weight")?;
                let conv_full = read_norm_f32(&st, &format!("{lb}.conv1d.weight"), &cw_info.shape, false)?;
                let kern = conv_full.len() / cd_f;
                let mut conv_loc = Vec::with_capacity(cd_l * kern);
                conv_loc.extend_from_slice(&conv_full[q0 * kern..(q0 + kd_l) * kern]);
                conv_loc.extend_from_slice(&conv_full[k0 * kern..(k0 + kd_l) * kern]);
                conv_loc.extend_from_slice(&conv_full[v0 * kern..(v0 + vd_l) * kern]);
                let conv1d = upload_f32s(ctx, &conv_loc)?;

                let dt_full = read_norm_f32(&st, &format!("{lb}.dt_bias"), &[nv_f], false)?;
                let dt_bias = upload_f32s(ctx, &dt_full[rank * nv_l..(rank + 1) * nv_l])?;
                let a_log = read_norm_f32(&st, &format!("{lb}.A_log"), &[nv_f], false)?;
                let ssm_a_vec: Vec<f32> = a_log[rank * nv_l..(rank + 1) * nv_l].iter().map(|&v| -v.exp()).collect();
                let ssm_a = upload_f32s(ctx, &ssm_a_vec)?;
                // IMPORTANT: `linear_attn.norm.weight` is standard RMSNorm (NOT 1 + w)!
                let ssm_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{lb}.norm.weight"), &[ds], false)?)?;
                let out_full = read_bf16_tensor_bytes(&st, &format!("{lb}.out_proj.weight"), &[h, vd_f])?;
                let out_loc = slice_2d_cols(&out_full, h, vd_f * 2, rank * vd_l * 2, vd_l * 2);
                let out_bf16 = upload_bytes(ctx, &out_loc)?;
                let out_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, out_bf16, h, vd_l, use_fp8_dense)?;

                Qwen4MixerWeights::Gdn(Qwen4GdnWeights {
                    qkvz_ba,
                    conv1d,
                    dt_bias,
                    ssm_a,
                    ssm_norm,
                    out_proj,
                })
            } else {
                let sb = format!("{p}.self_attn");
                let q_rows_f = full_cfg.qsa_q_dim() * 2;
                let kv_rows_f = full_cfg.qsa_kv_dim();
                let q_rows_l = local_cfg.qsa_q_dim() * 2;
                let kv_rows_l = local_cfg.qsa_kv_dim();
                let idx_rows = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
                let total_rows_l = q_rows_l + 2 * kv_rows_l + idx_rows;
                let row_b = h * 2;

                let wq = read_bf16_tensor_bytes(&st, &format!("{sb}.q_proj.weight"), &[q_rows_f, h])?;
                let wk = read_bf16_tensor_bytes(&st, &format!("{sb}.k_proj.weight"), &[kv_rows_f, h])?;
                let wv = read_bf16_tensor_bytes(&st, &format!("{sb}.v_proj.weight"), &[kv_rows_f, h])?;
                let widx = read_bf16_tensor_bytes(&st, &format!("{sb}.indexer.index_qk_proj.weight"), &[idx_rows, h])?;
                let mut pack = Vec::with_capacity(total_rows_l * row_b);
                pack.extend_from_slice(&wq[(rank * q_rows_l) * row_b..((rank + 1) * q_rows_l) * row_b]);
                pack.extend_from_slice(&wk[(rank * kv_rows_l) * row_b..((rank + 1) * kv_rows_l) * row_b]);
                pack.extend_from_slice(&wv[(rank * kv_rows_l) * row_b..((rank + 1) * kv_rows_l) * row_b]);
                pack.extend_from_slice(&widx);
                let pack_bf16 = upload_bytes(ctx, &pack)?;
                let qkv_idx = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, pack_bf16, total_rows_l, h, use_fp8_dense)?;

                let q_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{sb}.q_norm.weight"), &[cfg.head_dim], true)?)?;
                let k_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{sb}.k_norm.weight"), &[cfg.head_dim], true)?)?;
                let idx_q_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{sb}.indexer.q_layernorm.weight"), &[cfg.indexer_head_dim], true)?)?;
                let idx_k_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{sb}.indexer.k_layernorm.weight"), &[cfg.indexer_head_dim], true)?)?;
                let o_full = read_bf16_tensor_bytes(&st, &format!("{sb}.o_proj.weight"), &[h, full_cfg.qsa_q_dim()])?;
                let o_loc = slice_2d_cols(&o_full, h, full_cfg.qsa_q_dim() * 2, rank * local_cfg.qsa_q_dim() * 2, local_cfg.qsa_q_dim() * 2);
                let o_bf16 = upload_bytes(ctx, &o_loc)?;
                let o_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, o_bf16, h, local_cfg.qsa_q_dim(), use_fp8_dense)?;

                Qwen4MixerWeights::Qsa(Qwen4QsaWeights {
                    qkv_idx,
                    q_norm,
                    k_norm,
                    idx_q_norm,
                    idx_k_norm,
                    o_proj,
                })
            };

            let mlp_hc = load_hc_weights(ctx, stream, kernels, &st, &format!("{p}.mlp_hyper_connection"), h, hc, lr, true, use_fp8_dense)?;
            let gate_w = upload_bytes(ctx, &read_bf16_tensor_bytes(&st, &format!("{p}.mlp.gate.weight"), &[e, h])?)?;

            let g0_name = format!("{p}.mlp.experts.0.gate_proj.weight");
            let fused_gu_name = format!("{p}.mlp.experts.gate_up_proj");
            let fused_dn_name = format!("{p}.mlp.experts.down_proj");
            let is_fused_3d = st.info(&g0_name).is_none() && st.info(&fused_gu_name).is_some();

            let (is_native_nvfp4, src_dtype) = if is_fused_3d {
                let info = st.info(&fused_gu_name).unwrap();
                ensure!(
                    info.shape == [e, 2 * inter_f, h],
                    "{fused_gu_name}: shape {:?} != expected [{e}, {}, {h}]",
                    info.shape,
                    2 * inter_f
                );
                let dinfo = st.info(&fused_dn_name).with_context(|| format!("missing {fused_dn_name}"))?;
                ensure!(
                    dinfo.shape == [e, h, inter_f],
                    "{fused_dn_name}: shape {:?} != expected [{e}, {h}, {inter_f}]",
                    dinfo.shape
                );
                ensure!(
                    dinfo.dtype == info.dtype,
                    "{fused_dn_name}: dtype {:?} != {fused_gu_name} dtype {:?}",
                    dinfo.dtype,
                    info.dtype
                );
                ensure!(
                    matches!(info.dtype, Dtype::Bf16 | Dtype::F8E4M3 | Dtype::F32),
                    "{fused_gu_name}: unsupported fused 3D expert dtype {:?}",
                    info.dtype
                );
                (false, info.dtype)
            } else {
                let g0_info = st
                    .info(&g0_name)
                    .with_context(|| format!("missing {g0_name} (and no fused {fused_gu_name})"))?;
                (g0_info.dtype == Dtype::U8, g0_info.dtype)
            };

            let r0_exp = rank * inter;
            let layer_precision = Qwen4ExpertsPrecision::from_src_dtype(src_dtype, nvfp4_moe)?;
            let use_mx = layer_precision == Qwen4ExpertsPrecision::Mxfp8;
            if layer_precision.is_requantized() {
                requantized.get_or_insert(layer_precision);
            }
            match experts_precision {
                None => experts_precision = Some(layer_precision),
                Some(prev) if prev != layer_precision => experts_mixed = true,
                _ => {}
            }
            if is_native_nvfp4 {
                let row_w13_b = h / 2;
                let row_s13_b = h / 16;
                let exp_w13_b = 2 * inter * row_w13_b;
                let exp_s13_b = 2 * inter * row_s13_b;
                let row_w2_f = inter_f / 2;
                let row_s2_f = inter_f / 16;
                let row_w2_l = inter / 2;
                let row_s2_l = inter / 16;
                let exp_w2_b = h * row_w2_l;
                let exp_s2_b = h * row_s2_l;

                for ei in 0..e {
                    let ep = format!("{p}.mlp.experts.{ei}");
                    let gw = st.get(&format!("{ep}.gate_proj.weight"), Dtype::U8, &[inter_f, row_w13_b])?;
                    let gs = st.get(&format!("{ep}.gate_proj.weight_scale"), Dtype::F8E4M3, &[inter_f, row_s13_b])?;
                    let uw = st.get(&format!("{ep}.up_proj.weight"), Dtype::U8, &[inter_f, row_w13_b])?;
                    let us = st.get(&format!("{ep}.up_proj.weight_scale"), Dtype::F8E4M3, &[inter_f, row_s13_b])?;
                    let dw = st.get(&format!("{ep}.down_proj.weight"), Dtype::U8, &[h, row_w2_f])?;
                    let ds_w = st.get(&format!("{ep}.down_proj.weight_scale"), Dtype::F8E4M3, &[h, row_s2_f])?;

                    host_a13[2 * ei] = read_scalar_f32(&st, &format!("{ep}.gate_proj.weight_scale_2"))?;
                    host_a13[2 * ei + 1] = read_scalar_f32(&st, &format!("{ep}.up_proj.weight_scale_2"))?;
                    host_a2[ei] = read_scalar_f32(&st, &format!("{ep}.down_proj.weight_scale_2"))?;

                    // Interleave even=gate, odd=up rows `[r0_exp..r0_exp+inter)` for `ink2_nvfp4_w13_*`!
                    let w13_dst = &mut host_w13[ei * exp_w13_b..(ei + 1) * exp_w13_b];
                    let s13_dst = &mut host_s13[ei * exp_s13_b..(ei + 1) * exp_s13_b];
                    for r in 0..inter {
                        let rg = r0_exp + r;
                        w13_dst[(2 * r) * row_w13_b..(2 * r + 1) * row_w13_b]
                            .copy_from_slice(&gw[rg * row_w13_b..(rg + 1) * row_w13_b]);
                        w13_dst[(2 * r + 1) * row_w13_b..(2 * r + 2) * row_w13_b]
                            .copy_from_slice(&uw[rg * row_w13_b..(rg + 1) * row_w13_b]);
                        s13_dst[(2 * r) * row_s13_b..(2 * r + 1) * row_s13_b]
                            .copy_from_slice(&gs[rg * row_s13_b..(rg + 1) * row_s13_b]);
                        s13_dst[(2 * r + 1) * row_s13_b..(2 * r + 2) * row_s13_b]
                            .copy_from_slice(&us[rg * row_s13_b..(rg + 1) * row_s13_b]);
                    }
                    let w2_dst = &mut host_w2[ei * exp_w2_b..(ei + 1) * exp_w2_b];
                    let s2_dst = &mut host_s2[ei * exp_s2_b..(ei + 1) * exp_s2_b];
                    let c_w0 = r0_exp / 2;
                    let c_s0 = r0_exp / 16;
                    for r in 0..h {
                        w2_dst[r * row_w2_l..(r + 1) * row_w2_l]
                            .copy_from_slice(&dw[r * row_w2_f + c_w0..r * row_w2_f + c_w0 + row_w2_l]);
                        s2_dst[r * row_s2_l..(r + 1) * row_s2_l]
                            .copy_from_slice(&ds_w[r * row_s2_f + c_s0..r * row_s2_f + c_s0 + row_s2_l]);
                    }
                }
            } else if !use_mx {
                // Legacy NVFP4 RTN: BF16/F32 and explicitly requested FP8 conversion.
                let is_fp8_w = src_dtype == Dtype::F8E4M3;
                let gpu_elem_bytes = if is_fp8_w { 1 } else { 2 };
                let max_elem_bytes = (inter * h * gpu_elem_bytes).max(h * inter * gpu_elem_bytes);
                if q_src_staging.as_ref().is_none_or(|buf| buf.len() < max_elem_bytes) {
                    q_src_staging = Some(DeviceBuffer::alloc(ctx, max_elem_bytes)?);
                    q_sc_staging = Some(DeviceBuffer::alloc(ctx, 4096)?);
                    q_scratch_max = Some(DeviceBuffer::alloc(ctx, 16)?);
                    q_tmp_codes = Some(DeviceBuffer::alloc(ctx, inter * (h / 2) + h * (inter / 2))?);
                    q_tmp_scales = Some(DeviceBuffer::alloc(ctx, inter * (h / 16) + h * (inter / 16))?);
                    q_tmp_amax = Some(DeviceBuffer::alloc(ctx, 16)?);
                }
                let src_d = q_src_staging.as_ref().unwrap();
                let sc_d = q_sc_staging.as_ref().unwrap();
                let smax_d = q_scratch_max.as_ref().unwrap();
                let tcode_d = q_tmp_codes.as_ref().unwrap();
                let tsc_d = q_tmp_scales.as_ref().unwrap();
                let tamax_d = q_tmp_amax.as_ref().unwrap();

                let row_w13_b = h / 2;
                let row_s13_b = h / 16;
                let exp_w13_b = 2 * inter * row_w13_b;
                let exp_s13_b = 2 * inter * row_s13_b;
                let exp_w2_b = h * (inter / 2);
                let exp_s2_b = h * (inter / 16);
                let mut tmp_gw = vec![0u8; inter * row_w13_b];
                let mut tmp_gs = vec![0u8; inter * row_s13_b];
                let mut tmp_uw = vec![0u8; inter * row_w13_b];
                let mut tmp_us = vec![0u8; inter * row_s13_b];
                let mut tmp_f32_bf16 = Vec::<u8>::new();
                let mut tmp_dn_slice = Vec::<u8>::new();
                let mut amax_f32_b = [0u8; 4];

                let fused_data = if is_fused_3d {
                    let gu_raw = st.get(&fused_gu_name, src_dtype, &[e, 2 * inter_f, h])?;
                    let dn_raw = st.get(&fused_dn_name, src_dtype, &[e, h, inter_f])?;
                    let gu_sc = if is_fp8_w {
                        let sname = format!("{p}.mlp.experts.gate_up_proj_scale_inv");
                        let sinfo = st.info(&sname).with_context(|| format!("missing {sname}"))?;
                        let sraw = st.get(&sname, Dtype::F32, &sinfo.shape)?;
                        Some((sraw, sinfo.shape.clone()))
                    } else {
                        None
                    };
                    let dn_sc = if is_fp8_w {
                        let sname = format!("{p}.mlp.experts.down_proj_scale_inv");
                        let sinfo = st.info(&sname).with_context(|| format!("missing {sname}"))?;
                        let sraw = st.get(&sname, Dtype::F32, &sinfo.shape)?;
                        Some((sraw, sinfo.shape.clone()))
                    } else {
                        None
                    };
                    Some((gu_raw, dn_raw, gu_sc, dn_sc))
                } else {
                    None
                };

                let elem_src_b = src_dtype.size_bytes();
                let gu_half_b = inter_f * h * elem_src_b;
                let dn_exp_b = h * inter_f * elem_src_b;

                for ei in 0..e {
                    let ep = format!("{p}.mlp.experts.{ei}");
                    for (proj, rows_p, cols_p, is_gate, is_down) in [
                        ("gate_proj", inter, h, true, false),
                        ("up_proj", inter, h, false, false),
                        ("down_proj", h, inter, false, true),
                    ] {
                        let (raw_w_full, sc_opt, sc_cols, blk_sz) = if let Some((gu_raw, dn_raw, ref gu_sc, ref dn_sc)) = fused_data {
                            let w_slice = if is_down {
                                &dn_raw[ei * dn_exp_b..(ei + 1) * dn_exp_b]
                            } else if is_gate {
                                let base = ei * 2 * gu_half_b;
                                &gu_raw[base..base + gu_half_b]
                            } else {
                                let base = ei * 2 * gu_half_b + gu_half_b;
                                &gu_raw[base..base + gu_half_b]
                            };
                            let (sc_opt, sc_cols, blk_sz) = if is_fp8_w {
                                let (sraw, sshape) = if is_down {
                                    dn_sc.as_ref().unwrap()
                                } else {
                                    gu_sc.as_ref().unwrap()
                                };
                                if sshape.len() == 3 && sshape[0] == e {
                                    let exp_sc_elems = sshape[1] * sshape[2];
                                    let exp_sc_b = exp_sc_elems * 4;
                                    let (slice_s, sc_c_out, blk) = if is_down {
                                        let blk = if sshape[1] == 1 && sshape[2] == 1 && rows_p > 128 { 0 } else { 128 };
                                        let s_e = &sraw[ei * exp_sc_b..(ei + 1) * exp_sc_b];
                                        if tp_size > 1 && blk == 128 && sshape[2] > 1 {
                                            let lc = sshape[2] / tp_size;
                                            let sl = slice_2d_cols(s_e, sshape[1], sshape[2] * 4, rank * lc * 4, lc * 4);
                                            sc_d.write_async(0, &sl, stream)?;
                                            (None, lc, blk)
                                        } else {
                                            (Some(s_e), sshape[2], blk)
                                        }
                                    } else if sshape[1] >= 2 && sshape[1] % 2 == 0 {
                                        let half_sc_b = exp_sc_b / 2;
                                        let base = ei * exp_sc_b + if is_gate { 0 } else { half_sc_b };
                                        let half_s = &sraw[base..base + half_sc_b];
                                        let part_b = half_sc_b / tp_size;
                                        (Some(&half_s[rank * part_b..(rank + 1) * part_b]), sshape[2], 128)
                                    } else {
                                        (Some(&sraw[ei * exp_sc_b..(ei + 1) * exp_sc_b]), sshape[2], 0)
                                    };
                                    if let Some(s) = slice_s {
                                        sc_d.write_async(0, s, stream)?;
                                    }
                                    (Some(sc_d), sc_c_out, blk)
                                } else if sshape[0] == e {
                                    let s_off = ei * 4;
                                    sc_d.write_async(0, &sraw[s_off..s_off + 4], stream)?;
                                    (Some(sc_d), 1, 0)
                                } else {
                                    sc_d.write_async(0, &sraw[..4], stream)?;
                                    (Some(sc_d), 1, 0)
                                }
                            } else {
                                (None, 1, 0)
                            };
                            (w_slice, sc_opt, sc_cols, blk_sz)
                        } else {
                            let wname = format!("{ep}.{proj}.weight");
                            let exp_shape = if is_down { [h, inter_f] } else { [inter_f, h] };
                            let raw_w = st.get(&wname, src_dtype, &exp_shape)?;
                            let (sc_opt, sc_cols, blk_sz) = if is_fp8_w {
                                let sname = format!("{ep}.{proj}.weight_scale_inv");
                                let sinfo = st.info(&sname).with_context(|| format!("missing {sname}"))?;
                                let raw_s = st.get(&sname, Dtype::F32, &sinfo.shape)?;
                                let blk = if sinfo.shape.len() == 2 { 128 } else { 0 };
                                let sc_c = *sinfo.shape.last().unwrap_or(&1);
                                if tp_size > 1 && blk == 128 {
                                    if is_down {
                                        let lc = sc_c / tp_size;
                                        let sl = slice_2d_cols(raw_s, sinfo.shape[0], sc_c * 4, rank * lc * 4, lc * 4);
                                        sc_d.write_async(0, &sl, stream)?;
                                        (Some(sc_d), lc, blk)
                                    } else {
                                        let part_b = raw_s.len() / tp_size;
                                        sc_d.write_async(0, &raw_s[rank * part_b..(rank + 1) * part_b], stream)?;
                                        (Some(sc_d), sc_c, blk)
                                    }
                                } else {
                                    sc_d.write_async(0, raw_s, stream)?;
                                    (Some(sc_d), sc_c, blk)
                                }
                            } else {
                                (None, 1, 0)
                            };
                            (raw_w, sc_opt, sc_cols, blk_sz)
                        };

                        let raw_w: &[u8] = if tp_size == 1 {
                            raw_w_full
                        } else if is_down {
                            tmp_dn_slice.clear();
                            let fr = inter_f * elem_src_b;
                            let lr_b = inter * elem_src_b;
                            let cb0 = r0_exp * elem_src_b;
                            tmp_dn_slice.reserve(h * lr_b);
                            for r in 0..h {
                                tmp_dn_slice.extend_from_slice(&raw_w_full[r * fr + cb0..r * fr + cb0 + lr_b]);
                            }
                            &tmp_dn_slice
                        } else {
                            let rb = h * elem_src_b;
                            &raw_w_full[r0_exp * rb..(r0_exp + inter) * rb]
                        };

                        if src_dtype == Dtype::F32 {
                            tmp_f32_bf16.clear();
                            tmp_f32_bf16.reserve(raw_w.len() / 2);
                            for c in raw_w.chunks_exact(4) {
                                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                                tmp_f32_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                            }
                            src_d.write_async(0, &tmp_f32_bf16, stream)?;
                        } else {
                            src_d.write_async(0, raw_w, stream)?;
                        }
                        quant_matrix_to_nvfp4_gpu(
                            stream,
                            kernels,
                            src_d,
                            sc_opt,
                            tcode_d.ptr(),
                            tsc_d.ptr(),
                            tamax_d.ptr(),
                            smax_d,
                            rows_p,
                            cols_p,
                            sc_cols,
                            blk_sz,
                        )?;
                        stream.synchronize()?;
                        tamax_d.read(0, &mut amax_f32_b)?;
                        let amax = f32::from_le_bytes(amax_f32_b);
                        let w_scale2 = amax / 1536.0;
                        if is_down {
                            host_a2[ei] = w_scale2;
                            tcode_d.read(0, &mut host_w2[ei * exp_w2_b..(ei + 1) * exp_w2_b])?;
                            tsc_d.read(0, &mut host_s2[ei * exp_s2_b..(ei + 1) * exp_s2_b])?;
                        } else if is_gate {
                            host_a13[2 * ei] = w_scale2;
                            tcode_d.read(0, &mut tmp_gw)?;
                            tsc_d.read(0, &mut tmp_gs)?;
                        } else {
                            host_a13[2 * ei + 1] = w_scale2;
                            tcode_d.read(0, &mut tmp_uw)?;
                            tsc_d.read(0, &mut tmp_us)?;
                        }
                    }
                    let w13_dst = &mut host_w13[ei * exp_w13_b..(ei + 1) * exp_w13_b];
                    let s13_dst = &mut host_s13[ei * exp_s13_b..(ei + 1) * exp_s13_b];
                    for r in 0..inter {
                        w13_dst[(2 * r) * row_w13_b..(2 * r + 1) * row_w13_b]
                            .copy_from_slice(&tmp_gw[r * row_w13_b..(r + 1) * row_w13_b]);
                        w13_dst[(2 * r + 1) * row_w13_b..(2 * r + 2) * row_w13_b]
                            .copy_from_slice(&tmp_uw[r * row_w13_b..(r + 1) * row_w13_b]);
                        s13_dst[(2 * r) * row_s13_b..(2 * r + 1) * row_s13_b]
                            .copy_from_slice(&tmp_gs[r * row_s13_b..(r + 1) * row_s13_b]);
                        s13_dst[(2 * r + 1) * row_s13_b..(2 * r + 2) * row_s13_b]
                            .copy_from_slice(&tmp_us[r * row_s13_b..(r + 1) * row_s13_b]);
                    }
                }
            }

            let experts = if use_mx {
                mxfp8::load(ctx, stream, kernels, &repack_staging, &st, &p, is_fused_3d, e, h, inter_f, inter, rank)
                    .with_context(|| format!("{p}: packing MXFP8 experts (use --nvfp4-moe to opt into lower-memory 4-bit RTN)"))?
            } else {
                let repacked = h.is_multiple_of(64) && inter.is_multiple_of(64);
                let pack = |name: &str, src: &[u8], rows, cols, div| {
                    if repacked {
                        repack_moe_buf(ctx, stream, kernels, &repack_staging, name, src, e, rows, cols, div)
                    } else {
                        upload_bytes(ctx, src)
                    }
                };
                let w13 = pack("ink2_repack_moe_codes_mma", &host_w13, 2 * inter, h / 2, 32)?;
                let w13_scale = pack("ink2_repack_nvfp4_scales_mma", &host_s13, 2 * inter, h / 16, 4)?;
                let w2 = pack("ink2_repack_moe_codes_mma", &host_w2, h, inter / 2, 32)?;
                let w2_scale = pack("ink2_repack_nvfp4_scales_mma", &host_s2, h, inter / 16, 4)?;
                stream.synchronize()?;
                DevExperts::Nvfp4 {
                    w13,
                    w13_scale,
                    w13_amax: upload_f32s(ctx, &host_a13)?,
                    w13_denom: upload_f32s(ctx, &[1.0f32])?,
                    w2,
                    w2_scale,
                    w2_amax: upload_f32s(ctx, &host_a2)?,
                    w2_denom: upload_f32s(ctx, &[1.0f32])?,
                    repacked,
                }
            };

            // Shared expert (sharded along `inter_sh` at TP=2; `shexp_gate_inp` replicated!)
            let shg_info = st.info(&format!("{p}.mlp.shared_expert_gate.weight")).context("missing shared_expert_gate")?;
            let shexp_gate_inp = upload_bytes(ctx, &read_bf16_tensor_bytes(&st, &format!("{p}.mlp.shared_expert_gate.weight"), &shg_info.shape)?)?;
            let sg_f = read_bf16_tensor_bytes(&st, &format!("{p}.mlp.shared_expert.gate_proj.weight"), &[inter_sh_f, h])?;
            let su_f = read_bf16_tensor_bytes(&st, &format!("{p}.mlp.shared_expert.up_proj.weight"), &[inter_sh_f, h])?;
            let sh_row_b = h * 2;
            let mut sh13_cat = Vec::with_capacity(2 * inter_sh * sh_row_b);
            sh13_cat.extend_from_slice(&sg_f[(rank * inter_sh) * sh_row_b..((rank + 1) * inter_sh) * sh_row_b]);
            sh13_cat.extend_from_slice(&su_f[(rank * inter_sh) * sh_row_b..((rank + 1) * inter_sh) * sh_row_b]);
            let sh13_bf16 = upload_bytes(ctx, &sh13_cat)?;
            let shexp_w13 = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, sh13_bf16, 2 * inter_sh, h, use_fp8_dense)?;
            let shd_f = read_bf16_tensor_bytes(&st, &format!("{p}.mlp.shared_expert.down_proj.weight"), &[h, inter_sh_f])?;
            let shd_l = slice_2d_cols(&shd_f, h, inter_sh_f * 2, rank * inter_sh * 2, inter_sh * 2);
            let shd_bf16 = upload_bytes(ctx, &shd_l)?;
            let shexp_down = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, shd_bf16, h, inter_sh, use_fp8_dense)?;

            layers.push(Qwen4LayerWeights {
                ple,
                attn_hc,
                mixer,
                mlp_hc,
                gate_w,
                experts,
                shexp_gate_inp,
                shexp_w13,
                shexp_down,
            });
        }

        stream.synchronize()?;
        drop(repack_staging);
        if rank + 1 == tp_size {
            st.advise_dontneed_except(&["ple_embedding", "embed_tokens", "lm_head"]);
        }
        let ple_table = Qwen4PleTable::open(dir, cfg, prefix)?;

        let experts_precision = experts_precision.unwrap_or(Qwen4ExpertsPrecision::NativeNvfp4);
        if rank == 0 && mx_layers > 0 {
            eprintln!("qwen4: FP8 experts rescaled to MXFP8 (E4M3 + UE8M0 per 32 values); not bit-exact HF block FP8");
            if !use_fp8_dense {
                eprintln!("qwen4: WARNING: --bf16 covers dense, lm_head and MTP only; FP8 experts run as MXFP8, not BF16");
            }
        }
        if let Some(experts_precision) = requantized.filter(|_| rank == 0) {
            eprintln!(
                "qwen4: WARNING: MoE experts are re-quantized to 4-bit NVFP4 on load by uncalibrated RTN, from {} \
                 (over 90% of the model's weights). Outputs and calibrated decision scores will differ from the \
                 checkpoint; load a native NVFP4 checkpoint to keep its stored precision. Reported as `experts={}`.",
                experts_precision.source_label(),
                experts_precision.label(),
            );
            if !use_fp8_dense {
                eprintln!(
                    "qwen4: WARNING: bf16 dense mode (--bf16) covers the dense, lm_head and MTP weights only \
                     — MoE experts remain 4-bit NVFP4 ({}); there is no bf16 expert path yet.",
                    experts_precision.label(),
                );
            }
        }
        if rank == 0 && experts_mixed {
            eprintln!(
                "qwen4: WARNING: layers load mixed expert source dtypes; reported precision {} is the first layer's",
                experts_precision.label()
            );
        }

        Ok(Self {
            embed_w,
            head_hc,
            lm_head,
            local_vocab,
            vocab_off,
            layers,
            ple_table,
            device_ple: None,
            experts_precision,
        })
    }
}
