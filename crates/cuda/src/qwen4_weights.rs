//! Native `sm_120a` Blackwell CUDA weight loader for Qwen4 (`RadixArk/Qwen4-35B-A3B-NVFP4`,
//! `Qwen/Qwen4-35B-A3B-FP8`, and BF16 `Qwen/Qwen4-35B-A3B`) plus zero-copy mmap PLE Engram table.

use crate::params::{Ink2MoeRepackArgs, Q4QuantNvfp4Args};
use crate::qwen4_config::Qwen4HfConfig;
use crate::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, MemBuffer, Stream};
use crate::safetensors::{Dtype, Safetensors};
use crate::weights::{upload_bytes, upload_f32s, DevExperts, LinearWeight};
use anyhow::{bail, ensure, Context as _, Result};
use half::bf16;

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
        if let Some(info) = st.info(&single_name) {
            is_fp8 = info.dtype == Dtype::F8E4M3;
            let raw = st.get(&single_name, info.dtype, &info.shape)?;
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
                prefix_rows.push(total_rows);
                shards.push((raw.as_ptr(), info.shape[0]));
                total_rows += info.shape[0];
            }
        }
        ensure!(total_rows > 0, "empty PLE table");

        Ok(Some(Self {
            _st: st,
            shards,
            prefix_rows,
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
    pub experts: DevExperts,        // Nvfp4 (repacked!)
    pub shexp_gate_inp: DeviceBuffer, // bf16 [H]
    pub shexp_w13: LinearWeight,    // [2 * inter_sh, H] ([gate_proj; up_proj])
    pub shexp_down: LinearWeight,   // [H, inter_sh]
}

pub struct Qwen4Weights {
    pub embed_w: MemBuffer,         // bf16 [vocab, H] (pinned host-mapped -> 0 VRAM!)
    pub head_hc: Qwen4HcWeights,    // final hyper_connection_mixer (has_inject = false)
    pub lm_head: LinearWeight,      // [vocab, H] (FP8 row-wise by default)
    pub layers: Vec<Qwen4LayerWeights>,
    pub ple_table: Option<Qwen4PleTable>,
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
        let inter = cfg.moe_intermediate_size;
        let inter_sh = cfg.shared_expert_intermediate_size;

        let embed_bytes = st.get(&format!("{prefix}embed_tokens.weight"), Dtype::Bf16, &[cfg.vocab_size, h])?;
        let embed_w = MemBuffer::upload_host_mapped_or_device(ctx, embed_bytes)?;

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
        let lm_bf16 = upload_bytes(ctx, st.get(&lm_name, Dtype::Bf16, &[cfg.vocab_size, h])?)?;
        let lm_head = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, lm_bf16, cfg.vocab_size, h, use_fp8_lm_head)?;

        // Staging buffers for MoE repacking (`e * 2 * inter * (h/2)` = `256 * 1024 * 1024` = 256 MiB!)
        let w13_bytes_total = e * 2 * inter * (h / 2);
        let s13_bytes_total = e * 2 * inter * (h / 16);
        let w2_bytes_total = e * h * (inter / 2);
        let s2_bytes_total = e * h * (inter / 16);
        let repack_staging = DeviceBuffer::alloc(ctx, w13_bytes_total.max(16))?;
        let mut host_w13 = vec![0u8; w13_bytes_total];
        let mut host_s13 = vec![0u8; s13_bytes_total];
        let mut host_w2 = vec![0u8; w2_bytes_total];
        let mut host_s2 = vec![0u8; s2_bytes_total];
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
                let cd = cfg.gdn_conv_dim();
                let vd = cfg.gdn_val_dim();
                let nv = cfg.linear_num_value_heads;
                let ds = cfg.linear_value_head_dim;

                let qkv_b = read_bf16_tensor_bytes(&st, &format!("{lb}.in_proj_qkv.weight"), &[cd, h])?;
                let z_b = read_bf16_tensor_bytes(&st, &format!("{lb}.in_proj_z.weight"), &[vd, h])?;
                let b_b = read_bf16_tensor_bytes(&st, &format!("{lb}.in_proj_b.weight"), &[nv, h])?;
                let a_b = read_bf16_tensor_bytes(&st, &format!("{lb}.in_proj_a.weight"), &[nv, h])?;
                let mut qkvz_ba_cat = Vec::with_capacity(qkv_b.len() + z_b.len() + b_b.len() + a_b.len());
                qkvz_ba_cat.extend_from_slice(&qkv_b);
                qkvz_ba_cat.extend_from_slice(&z_b);
                qkvz_ba_cat.extend_from_slice(&b_b);
                qkvz_ba_cat.extend_from_slice(&a_b);
                let qkvz_ba_bf16 = upload_bytes(ctx, &qkvz_ba_cat)?;
                let qkvz_ba = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, qkvz_ba_bf16, cd + vd + 2 * nv, h, use_fp8_dense)?;

                let cw_info = st.info(&format!("{lb}.conv1d.weight")).context("missing linear_attn.conv1d.weight")?;
                let conv1d = upload_f32s(ctx, &read_norm_f32(&st, &format!("{lb}.conv1d.weight"), &cw_info.shape, false)?)?;
                let dt_bias = upload_f32s(ctx, &read_norm_f32(&st, &format!("{lb}.dt_bias"), &[nv], false)?)?;
                let a_log = read_norm_f32(&st, &format!("{lb}.A_log"), &[nv], false)?;
                let ssm_a_vec: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
                let ssm_a = upload_f32s(ctx, &ssm_a_vec)?;
                // IMPORTANT: `linear_attn.norm.weight` is standard RMSNorm (NOT 1 + w)!
                let ssm_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{lb}.norm.weight"), &[ds], false)?)?;
                let out_bf16 = upload_bytes(ctx, &read_bf16_tensor_bytes(&st, &format!("{lb}.out_proj.weight"), &[h, vd])?)?;
                let out_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, out_bf16, h, vd, use_fp8_dense)?;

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
                let q_rows = cfg.qsa_q_dim() * 2;
                let kv_rows = cfg.qsa_kv_dim();
                let idx_rows = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
                let total_rows = q_rows + 2 * kv_rows + idx_rows;

                let wq = read_bf16_tensor_bytes(&st, &format!("{sb}.q_proj.weight"), &[q_rows, h])?;
                let wk = read_bf16_tensor_bytes(&st, &format!("{sb}.k_proj.weight"), &[kv_rows, h])?;
                let wv = read_bf16_tensor_bytes(&st, &format!("{sb}.v_proj.weight"), &[kv_rows, h])?;
                let widx = read_bf16_tensor_bytes(&st, &format!("{sb}.indexer.index_qk_proj.weight"), &[idx_rows, h])?;
                let mut pack = Vec::with_capacity(total_rows * h * 2);
                pack.extend_from_slice(&wq);
                pack.extend_from_slice(&wk);
                pack.extend_from_slice(&wv);
                pack.extend_from_slice(&widx);
                let pack_bf16 = upload_bytes(ctx, &pack)?;
                let qkv_idx = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, pack_bf16, total_rows, h, use_fp8_dense)?;

                let q_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{sb}.q_norm.weight"), &[cfg.head_dim], true)?)?;
                let k_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{sb}.k_norm.weight"), &[cfg.head_dim], true)?)?;
                let idx_q_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{sb}.indexer.q_layernorm.weight"), &[cfg.indexer_head_dim], true)?)?;
                let idx_k_norm = upload_f32s(ctx, &read_norm_f32(&st, &format!("{sb}.indexer.k_layernorm.weight"), &[cfg.indexer_head_dim], true)?)?;
                let o_bf16 = upload_bytes(ctx, &read_bf16_tensor_bytes(&st, &format!("{sb}.o_proj.weight"), &[h, cfg.qsa_q_dim()])?)?;
                let o_proj = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, o_bf16, h, cfg.qsa_q_dim(), use_fp8_dense)?;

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

            // Load routed experts (ModelOpt NVFP4 directly, or GPU-quantize FP8-128x128 / BF16 -> NVFP4!)
            let g0_name = format!("{p}.mlp.experts.0.gate_proj.weight");
            let g0_info = st.info(&g0_name).with_context(|| format!("missing {g0_name}"))?;
            let is_native_nvfp4 = g0_info.dtype == Dtype::U8;

            if is_native_nvfp4 {
                let row_w13_b = h / 2;
                let row_s13_b = h / 16;
                let exp_w13_b = 2 * inter * row_w13_b;
                let exp_s13_b = 2 * inter * row_s13_b;
                let exp_w2_b = h * (inter / 2);
                let exp_s2_b = h * (inter / 16);

                for ei in 0..e {
                    let ep = format!("{p}.mlp.experts.{ei}");
                    let gw = st.get(&format!("{ep}.gate_proj.weight"), Dtype::U8, &[inter, row_w13_b])?;
                    let gs = st.get(&format!("{ep}.gate_proj.weight_scale"), Dtype::F8E4M3, &[inter, row_s13_b])?;
                    let uw = st.get(&format!("{ep}.up_proj.weight"), Dtype::U8, &[inter, row_w13_b])?;
                    let us = st.get(&format!("{ep}.up_proj.weight_scale"), Dtype::F8E4M3, &[inter, row_s13_b])?;
                    let dw = st.get(&format!("{ep}.down_proj.weight"), Dtype::U8, &[h, inter / 2])?;
                    let ds = st.get(&format!("{ep}.down_proj.weight_scale"), Dtype::F8E4M3, &[h, inter / 16])?;

                    host_a13[2 * ei] = read_scalar_f32(&st, &format!("{ep}.gate_proj.weight_scale_2"))?;
                    host_a13[2 * ei + 1] = read_scalar_f32(&st, &format!("{ep}.up_proj.weight_scale_2"))?;
                    host_a2[ei] = read_scalar_f32(&st, &format!("{ep}.down_proj.weight_scale_2"))?;

                    // Interleave even=gate, odd=up rows for `ink2_nvfp4_w13_*`!
                    let w13_dst = &mut host_w13[ei * exp_w13_b..(ei + 1) * exp_w13_b];
                    let s13_dst = &mut host_s13[ei * exp_s13_b..(ei + 1) * exp_s13_b];
                    for r in 0..inter {
                        w13_dst[(2 * r) * row_w13_b..(2 * r + 1) * row_w13_b]
                            .copy_from_slice(&gw[r * row_w13_b..(r + 1) * row_w13_b]);
                        w13_dst[(2 * r + 1) * row_w13_b..(2 * r + 2) * row_w13_b]
                            .copy_from_slice(&uw[r * row_w13_b..(r + 1) * row_w13_b]);
                        s13_dst[(2 * r) * row_s13_b..(2 * r + 1) * row_s13_b]
                            .copy_from_slice(&gs[r * row_s13_b..(r + 1) * row_s13_b]);
                        s13_dst[(2 * r + 1) * row_s13_b..(2 * r + 2) * row_s13_b]
                            .copy_from_slice(&us[r * row_s13_b..(r + 1) * row_s13_b]);
                    }
                    host_w2[ei * exp_w2_b..(ei + 1) * exp_w2_b].copy_from_slice(dw);
                    host_s2[ei * exp_s2_b..(ei + 1) * exp_s2_b].copy_from_slice(ds);
                }
            } else {
                // FP8-128x128 (`Qwen/Qwen4-35B-A3B-FP8`) or BF16 checkpoint: quantize on GPU -> NVFP4!
                let is_fp8_w = g0_info.dtype == Dtype::F8E4M3;
                let max_elem_bytes = (inter * h * if is_fp8_w { 1 } else { 2 }).max(h * inter * if is_fp8_w { 1 } else { 2 });
                if q_src_staging.is_none() {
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
                let mut amax_f32_b = [0u8; 4];

                for ei in 0..e {
                    let ep = format!("{p}.mlp.experts.{ei}");
                    for (proj, rows_p, cols_p, is_gate, is_down) in [
                        ("gate_proj", inter, h, true, false),
                        ("up_proj", inter, h, false, false),
                        ("down_proj", h, inter, false, true),
                    ] {
                        let wname = format!("{ep}.{proj}.weight");
                        let raw_w = st.get(&wname, g0_info.dtype, &[rows_p, cols_p])?;
                        src_d.write_async(0, raw_w, stream)?;
                        let (sc_opt, sc_cols, blk_sz) = if is_fp8_w {
                            let sname = format!("{ep}.{proj}.weight_scale_inv");
                            let sinfo = st.info(&sname).with_context(|| format!("missing {sname}"))?;
                            let raw_s = st.get(&sname, Dtype::F32, &sinfo.shape)?;
                            sc_d.write_async(0, raw_s, stream)?;
                            let sc_c = *sinfo.shape.last().unwrap_or(&1);
                            (Some(sc_d), sc_c, if sinfo.shape.len() == 2 { 128 } else { 0 })
                        } else {
                            (None, 1, 0)
                        };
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

            let can_repack = (2 * inter).is_multiple_of(16) && h.is_multiple_of(64) && inter.is_multiple_of(64);
            let (w13, w13_scale, w2, w2_scale) = if can_repack {
                (
                    repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", &host_w13, e, 2 * inter, h / 2, 32)?,
                    repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_nvfp4_scales_mma", &host_s13, e, 2 * inter, h / 16, 4)?,
                    repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_moe_codes_mma", &host_w2, e, h, inter / 2, 32)?,
                    repack_moe_buf(ctx, stream, kernels, &repack_staging, "ink2_repack_nvfp4_scales_mma", &host_s2, e, h, inter / 16, 4)?,
                )
            } else {
                (
                    upload_bytes(ctx, &host_w13)?,
                    upload_bytes(ctx, &host_s13)?,
                    upload_bytes(ctx, &host_w2)?,
                    upload_bytes(ctx, &host_s2)?,
                )
            };
            stream.synchronize()?;

            let experts = DevExperts::Nvfp4 {
                w13,
                w13_scale,
                w13_amax: upload_f32s(ctx, &host_a13)?,
                w13_denom: upload_f32s(ctx, &[1.0f32])?,
                w2,
                w2_scale,
                w2_amax: upload_f32s(ctx, &host_a2)?,
                w2_denom: upload_f32s(ctx, &[1.0f32])?,
                repacked: can_repack,
            };

            // Shared expert
            let shg_info = st.info(&format!("{p}.mlp.shared_expert_gate.weight")).context("missing shared_expert_gate")?;
            let shexp_gate_inp = upload_bytes(ctx, &read_bf16_tensor_bytes(&st, &format!("{p}.mlp.shared_expert_gate.weight"), &shg_info.shape)?)?;
            let sg_b = read_bf16_tensor_bytes(&st, &format!("{p}.mlp.shared_expert.gate_proj.weight"), &[inter_sh, h])?;
            let su_b = read_bf16_tensor_bytes(&st, &format!("{p}.mlp.shared_expert.up_proj.weight"), &[inter_sh, h])?;
            let mut sh13_cat = Vec::with_capacity(sg_b.len() + su_b.len());
            sh13_cat.extend_from_slice(&sg_b);
            sh13_cat.extend_from_slice(&su_b);
            let sh13_bf16 = upload_bytes(ctx, &sh13_cat)?;
            let shexp_w13 = LinearWeight::from_bf16_maybe_fp8(ctx, stream, kernels, sh13_bf16, 2 * inter_sh, h, use_fp8_dense)?;
            let shd_bf16 = upload_bytes(ctx, &read_bf16_tensor_bytes(&st, &format!("{p}.mlp.shared_expert.down_proj.weight"), &[h, inter_sh])?)?;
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
        let ple_table = Qwen4PleTable::open(dir, cfg, prefix)?;

        Ok(Self {
            embed_w,
            head_hc,
            lm_head,
            layers,
            ple_table,
        })
    }
}
