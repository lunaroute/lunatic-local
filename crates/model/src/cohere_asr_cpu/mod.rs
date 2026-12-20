mod kernels;
mod pool;
#[cfg(test)]
mod test_support;
pub use kernels::{default_thread_count, SimdPath};
#[allow(unused_imports)]
pub(crate) use kernels::{
    dequant_block, dequant_block_scalar, gemm, gemm_scalar, gemv, gemv_scalar, packed_sizes,
    resolve_threads, PackedMat,
};

use anyhow::Context;
use half::{bf16, f16};
use std::path::Path;
use std::time::Instant;

use crate::asr_cache::Cache;
use crate::cohere_asr::{
    align_word_timestamps_dtw, quantize_q4_0_rows, quantize_q4_1_rows, quantize_q5_0_rows,
    quantize_q8_0_rows, CohereAsrConfig, CohereAsrTokenizer, CohereQuant, CohereTiming, WeightFmt,
};
use crate::cohere_audio::{split_audio_chunks, MelFrontend, SAMPLE_RATE};
use crate::safetensors::Safetensors;
use pool::Pool;

pub(crate) fn validate_config(cfg: &CohereAsrConfig) -> anyhow::Result<()> {
    anyhow::ensure!(cfg.enc_layers > 0, "encoder layers must be > 0");
    anyhow::ensure!(cfg.dec_layers > 0, "decoder layers must be > 0");
    anyhow::ensure!(cfg.enc_heads > 0, "encoder heads must be > 0");
    anyhow::ensure!(cfg.enc_dim > 0, "encoder dim must be > 0");
    anyhow::ensure!(
        cfg.enc_heads
            .checked_mul(cfg.enc_head_dim)
            .is_some_and(|n| n == cfg.enc_dim),
        "invalid encoder dims: enc_heads({}) * enc_head_dim({}) != enc_dim({})",
        cfg.enc_heads,
        cfg.enc_head_dim,
        cfg.enc_dim
    );
    anyhow::ensure!(cfg.enc_head_dim % 2 == 0, "enc_head_dim must be even for RoPE");
    anyhow::ensure!(cfg.dec_heads > 0, "decoder heads must be > 0");
    anyhow::ensure!(cfg.dec_kv_heads > 0, "decoder KV heads must be > 0");
    anyhow::ensure!(
        cfg.dec_heads % cfg.dec_kv_heads == 0,
        "dec_heads({}) must be divisible by dec_kv_heads({})",
        cfg.dec_heads,
        cfg.dec_kv_heads
    );
    anyhow::ensure!(cfg.dec_head_dim % 2 == 0, "dec_head_dim must be even for RoPE");
    anyhow::ensure!(cfg.enc_conv_kernel == 9, "unsupported conv_kernel_size {}", cfg.enc_conv_kernel);
    anyhow::ensure!(cfg.enc_sub_factor == 8, "unsupported subsampling_factor {}", cfg.enc_sub_factor);
    anyhow::ensure!(cfg.num_mel_bins == 128, "unsupported num_mel_bins {}", cfg.num_mel_bins);
    anyhow::ensure!(cfg.enc_sub_channels == 256, "unsupported subsampling_conv_channels {}", cfg.enc_sub_channels);
    anyhow::ensure!(cfg.dec_inter > 0, "decoder intermediate size must be > 0");
    anyhow::ensure!(cfg.vocab_size > 0, "vocab_size must be > 0");
    anyhow::ensure!(cfg.enc_dim % 32 == 0, "enc_dim must be a multiple of 32, got {}", cfg.enc_dim);
    anyhow::ensure!(cfg.enc_inter % 32 == 0, "enc_inter must be a multiple of 32, got {}", cfg.enc_inter);
    anyhow::ensure!(cfg.dec_dim % 32 == 0, "dec_dim must be a multiple of 32, got {}", cfg.dec_dim);
    anyhow::ensure!(cfg.dec_inter % 32 == 0, "dec_inter must be a multiple of 32, got {}", cfg.dec_inter);
    anyhow::ensure!(
        (cfg.dec_heads * cfg.dec_head_dim) % 32 == 0,
        "dec_heads * dec_head_dim must be a multiple of 32"
    );
    Ok(())
}

pub(crate) fn is_nano_config(cfg: &CohereAsrConfig) -> bool {
    cfg.enc_layers == 24
        && cfg.enc_dim == 768
        && cfg.enc_heads == 8
        && cfg.enc_head_dim == 96
        && cfg.enc_inter == 2304
        && cfg.enc_conv_kernel == 9
        && cfg.enc_sub_channels == 256
        && cfg.enc_sub_factor == 8
        && cfg.num_mel_bins == 128
        && cfg.dec_layers == 4
        && cfg.dec_dim == 1024
        && cfg.dec_heads == 8
        && cfg.dec_kv_heads == 4
        && cfg.dec_head_dim == 128
        && cfg.dec_inter == 3072
        && cfg.vocab_size == 16384
}

pub(crate) fn load_packed_mat(
    cache: &mut Cache,
    st: &Safetensors,
    names: &[String],
    rows: usize,
    k: usize,
    fmt: WeightFmt,
    scratch: &mut Vec<f32>,
) -> anyhow::Result<PackedMat> {
    anyhow::ensure!(!names.is_empty(), "empty tensor name list for packed matrix");
    let mut total_rows = 0usize;
    for name in names {
        let v = st.view(name)?;
        let mut dims: &[usize] = &v.shape;
        while dims.len() > 2 && dims.last() == Some(&1) {
            dims = &dims[..dims.len() - 1];
        }
        anyhow::ensure!(
            dims.len() == 2,
            "{name}: expected 2D matrix shape [rows, {k}], got {:?}",
            v.shape
        );
        anyhow::ensure!(
            dims[1] == k,
            "{name}: expected inner dimension {k}, got shape {:?}",
            v.shape
        );
        total_rows = total_rows
            .checked_add(dims[0])
            .context("matrix row count overflow")?;
    }
    anyhow::ensure!(
        total_rows == rows,
        "{}: expected {rows} total rows, got {total_rows}",
        names.join("+")
    );
    let (nc, np) = packed_sizes(fmt, rows, k);
    let key = format!("{}:{}:{}:{fmt:?}\0", names.join("+"), rows, k);
    if let Some((codes, params)) = cache.get(key.as_bytes(), nc, np) {
        return Ok(PackedMat {
            codes: codes.to_vec(),
            params: params.to_vec(),
            rows,
            k,
            fmt,
        });
    }
    scratch.clear();
    if names.len() == 1 {
        let w = st.f32_weights(&names[0])?;
        scratch.extend_from_slice(&w);
    } else {
        st.concat_f32_into(names, scratch)?;
    }
    anyhow::ensure!(
        scratch.len() == rows * k,
        "{}: expected {} weights (rows={rows}, k={k}), got {}",
        names.join("+"),
        rows * k,
        scratch.len()
    );
    let (codes, params): (Vec<u8>, Vec<u8>) = match fmt {
        WeightFmt::Q4_0 => {
            let (c, p) = quantize_q4_0_rows(scratch, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q4_1 => {
            let (c, p) = quantize_q4_1_rows(scratch, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q5_0 => {
            let (c, p) = quantize_q5_0_rows(scratch, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::Q8_0 => {
            let (c, p) = quantize_q8_0_rows(scratch, rows, k);
            (c, bytemuck::cast_slice(&p).to_vec())
        }
        WeightFmt::F16 => {
            let mut c = Vec::with_capacity(rows * k * 2);
            for &v in scratch.iter() {
                c.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            (c, Vec::new())
        }
        WeightFmt::Bf16 => {
            let mut c = Vec::with_capacity(rows * k * 2);
            for &v in scratch.iter() {
                c.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            (c, Vec::new())
        }
    };
    anyhow::ensure!(codes.len() == nc, "{}: packed codes size mismatch", names.join("+"));
    anyhow::ensure!(params.len() == np, "{}: packed params size mismatch", names.join("+"));
    cache.put(key.as_bytes(), &codes, &params);
    Ok(PackedMat { codes, params, rows, k, fmt })
}


pub(crate) struct SubW {
    pub(crate) c0_w: Vec<f32>,
    pub(crate) c0_b: Vec<f32>,
    pub(crate) c2_w: Vec<f32>,
    pub(crate) c2_b: Vec<f32>,
    pub(crate) c3_w: PackedMat,
    pub(crate) c3_b: Vec<f32>,
    pub(crate) c5_w: Vec<f32>,
    pub(crate) c5_b: Vec<f32>,
    pub(crate) c6_w: PackedMat,
    pub(crate) c6_b: Vec<f32>,
    pub(crate) out_w: PackedMat,
    pub(crate) out_b: Vec<f32>,
}

pub(crate) struct EncLayer {
    norm_ff1: Vec<f32>,
    ff1_gu: PackedMat,
    ff1_gu_b: Vec<f32>,
    ff1_dn: PackedMat,
    ff1_dn_b: Vec<f32>,

    norm_attn: Vec<f32>,
    qkv: PackedMat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o_proj: PackedMat,
    o_bias: Vec<f32>,

    norm_conv: Vec<f32>,
    pw1: PackedMat,
    pw1_b: Vec<f32>,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    pw2: PackedMat,
    pw2_b: Vec<f32>,

    norm_ff2: Vec<f32>,
    ff2_gu: PackedMat,
    ff2_gu_b: Vec<f32>,
    ff2_dn: PackedMat,
    ff2_dn_b: Vec<f32>,
}

pub(crate) struct Encoder {
    sub: SubW,
    layers: Vec<EncLayer>,
    final_norm: Vec<f32>,
    bridge: PackedMat,
}

fn silu_f(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn fold_batch_norm(
    dw_w: &[f32],
    dw_b: &[f32],
    bn_w: &[f32],
    bn_b: &[f32],
    bn_mean: &[f32],
    bn_var: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let channels = dw_b.len();
    let ks = dw_w.len() / channels;
    let mut folded_w = vec![0.0f32; dw_w.len()];
    let mut folded_b = vec![0.0f32; channels];
    for c in 0..channels {
        let s = bn_w[c] / (bn_var[c] + 1e-5f32).sqrt();
        for k in 0..ks {
            folded_w[c * ks + k] = dw_w[c * ks + k] * s;
        }
        folded_b[c] = (dw_b[c] - bn_mean[c]) * s + bn_b[c];
    }
    (folded_w, folded_b)
}

#[inline]
fn rope_pair(x0: f32, x1: f32, cos: f32, sin: f32) -> (f32, f32) {
    (x0 * cos - x1 * sin, x1 * cos + x0 * sin)
}

fn rms_norm_rows(x: &mut [f32], rows: usize, dim: usize, w: &[f32], eps: f32) {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(w.len(), dim);
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in row.iter() {
            ss += v * v;
        }
        let scale = (ss / dim as f32 + eps).sqrt().recip();
        for i in 0..dim {
            row[i] = row[i] * scale * w[i];
        }
    }
}

fn run_gemm(mat: &PackedMat, x: &[f32], m: usize, y: &mut [f32], simd: SimdPath, pool: &Pool) {
    gemm(mat, x, m, y, simd, pool);
}

fn read_tensor(st: &Safetensors, name: &str, expected: usize) -> anyhow::Result<Vec<f32>> {
    let values = st.read_f32(name)?;
    anyhow::ensure!(
        values.len() == expected,
        "{name}: expected {expected} values, got {}",
        values.len()
    );
    Ok(values)
}

fn concat_tensors(st: &Safetensors, names: &[String], expected: usize) -> anyhow::Result<Vec<f32>> {
    let values = st.concat_f32(names)?;
    anyhow::ensure!(
        values.len() == expected,
        "{}: expected {expected} concatenated values, got {}",
        names.join("+"),
        values.len()
    );
    Ok(values)
}

impl Encoder {
    pub(crate) fn load(
        cache: &mut Cache,
        st: &Safetensors,
        cfg: &CohereAsrConfig,
        enc_mode: WeightFmt,
        scratch: &mut Vec<f32>,
    ) -> anyhow::Result<Self> {
        validate_config(cfg)?;
        let d = cfg.enc_dim;
        let dh = cfg.enc_head_dim;
        let inter = cfg.enc_inter;
        let out_k = cfg.enc_sub_channels * (cfg.num_mel_bins / cfg.enc_sub_factor);
        let sub = SubW {
            c0_w: read_tensor(st, "encoder.pre_encode.conv.0.weight", 256 * 9)?,
            c0_b: read_tensor(st, "encoder.pre_encode.conv.0.bias", 256)?,
            c2_w: read_tensor(st, "encoder.pre_encode.conv.2.weight", 256 * 9)?,
            c2_b: read_tensor(st, "encoder.pre_encode.conv.2.bias", 256)?,
            c3_w: load_packed_mat(
                cache,
                st,
                &["encoder.pre_encode.conv.3.weight".into()],
                256,
                256,
                WeightFmt::F16,
                scratch,
            )?,
            c3_b: read_tensor(st, "encoder.pre_encode.conv.3.bias", 256)?,
            c5_w: read_tensor(st, "encoder.pre_encode.conv.5.weight", 256 * 9)?,
            c5_b: read_tensor(st, "encoder.pre_encode.conv.5.bias", 256)?,
            c6_w: load_packed_mat(
                cache,
                st,
                &["encoder.pre_encode.conv.6.weight".into()],
                256,
                256,
                WeightFmt::F16,
                scratch,
            )?,
            c6_b: read_tensor(st, "encoder.pre_encode.conv.6.bias", 256)?,
            out_w: load_packed_mat(
                cache,
                st,
                &["encoder.pre_encode.out.weight".into()],
                d,
                out_k,
                WeightFmt::F16,
                scratch,
            )?,
            out_b: read_tensor(st, "encoder.pre_encode.out.bias", d)?,
        };

        let mut layers = Vec::with_capacity(cfg.enc_layers);
        for l in 0..cfg.enc_layers {
            let p = format!("encoder.layers.{l}");
            let names = |suffixes: &[&str]| -> Vec<String> {
                suffixes.iter().map(|s| format!("{p}.{s}")).collect()
            };
            let ff1_gu = load_packed_mat(
                cache,
                st,
                &names(&["feed_forward1.gate_proj.weight", "feed_forward1.up_proj.weight"]),
                2 * inter,
                d,
                enc_mode,
                scratch,
            )?;
            let ff1_gu_b = concat_tensors(
                st,
                &names(&["feed_forward1.gate_proj.bias", "feed_forward1.up_proj.bias"]),
                2 * inter,
            )?;
            let ff1_dn = load_packed_mat(
                cache,
                st,
                &names(&["feed_forward1.down_proj.weight"]),
                d,
                inter,
                enc_mode,
                scratch,
            )?;
            let ff1_dn_b = read_tensor(st, &format!("{p}.feed_forward1.down_proj.bias"), d)?;

            let qkv = load_packed_mat(
                cache,
                st,
                &names(&[
                    "self_attn.linear_q.weight",
                    "self_attn.linear_k.weight",
                    "self_attn.linear_v.weight",
                ]),
                3 * d,
                d,
                enc_mode,
                scratch,
            )?;
            let o_proj = load_packed_mat(
                cache,
                st,
                &names(&["self_attn.linear_out.weight"]),
                d,
                d,
                enc_mode,
                scratch,
            )?;
            let o_bias = read_tensor(st, &format!("{p}.self_attn.linear_out.bias"), d)?;

            let pw1 = load_packed_mat(
                cache,
                st,
                &names(&["conv.pointwise_conv1.weight"]),
                2 * d,
                d,
                enc_mode,
                scratch,
            )?;
            let pw1_b = read_tensor(st, &format!("{p}.conv.pointwise_conv1.bias"), 2 * d)?;
            let pw2 = load_packed_mat(
                cache,
                st,
                &names(&["conv.pointwise_conv2.weight"]),
                d,
                d,
                enc_mode,
                scratch,
            )?;
            let pw2_b = read_tensor(st, &format!("{p}.conv.pointwise_conv2.bias"), d)?;
            let dw_raw = read_tensor(st, &format!("{p}.conv.depthwise_conv.weight"), d * 9)?;
            let dw_b_raw = read_tensor(st, &format!("{p}.conv.depthwise_conv.bias"), d)?;
            let bn_w = read_tensor(st, &format!("{p}.conv.batch_norm.weight"), d)?;
            let bn_b = read_tensor(st, &format!("{p}.conv.batch_norm.bias"), d)?;
            let bn_mean = read_tensor(st, &format!("{p}.conv.batch_norm.running_mean"), d)?;
            let bn_var = read_tensor(st, &format!("{p}.conv.batch_norm.running_var"), d)?;
            let (dw_w, dw_b) = fold_batch_norm(&dw_raw, &dw_b_raw, &bn_w, &bn_b, &bn_mean, &bn_var);

            let ff2_gu = load_packed_mat(
                cache,
                st,
                &names(&["feed_forward2.gate_proj.weight", "feed_forward2.up_proj.weight"]),
                2 * inter,
                d,
                enc_mode,
                scratch,
            )?;
            let ff2_gu_b = concat_tensors(
                st,
                &names(&["feed_forward2.gate_proj.bias", "feed_forward2.up_proj.bias"]),
                2 * inter,
            )?;
            let ff2_dn = load_packed_mat(
                cache,
                st,
                &names(&["feed_forward2.down_proj.weight"]),
                d,
                inter,
                enc_mode,
                scratch,
            )?;
            let ff2_dn_b = read_tensor(st, &format!("{p}.feed_forward2.down_proj.bias"), d)?;

            layers.push(EncLayer {
                norm_ff1: read_tensor(st, &format!("{p}.norm_feed_forward1.weight"), d)?,
                ff1_gu,
                ff1_gu_b,
                ff1_dn,
                ff1_dn_b,
                norm_attn: read_tensor(st, &format!("{p}.norm_self_att.weight"), d)?,
                qkv,
                q_norm: read_tensor(st, &format!("{p}.self_attn.q_norm.weight"), dh)?,
                k_norm: read_tensor(st, &format!("{p}.self_attn.k_norm.weight"), dh)?,
                o_proj,
                o_bias,
                norm_conv: read_tensor(st, &format!("{p}.norm_conv.weight"), d)?,
                pw1,
                pw1_b,
                dw_w,
                dw_b,
                pw2,
                pw2_b,
                norm_ff2: read_tensor(st, &format!("{p}.norm_feed_forward2.weight"), d)?,
                ff2_gu,
                ff2_gu_b,
                ff2_dn,
                ff2_dn_b,
            });
        }

        let final_norm = read_tensor(st, "encoder.final_norm.weight", d)?;
        let bridge = load_packed_mat(
            cache,
            st,
            &["transf_decoder._decoder.encoder_bridge.weight".into()],
            cfg.dec_dim,
            d,
            WeightFmt::F16,
            scratch,
        )?;
        Ok(Self { sub, layers, final_norm, bridge })
    }

    pub(crate) fn forward(
        &self,
        cfg: &CohereAsrConfig,
        mel: &[f32],
        mel_frames: usize,
        t_enc: usize,
        simd: SimdPath,
        pool: &Pool,
    ) -> anyhow::Result<Vec<f32>> {
        validate_config(cfg)?;
        let d = cfg.enc_dim;
        let mut h = subsample_forward(&self.sub, cfg, mel, mel_frames, simd, pool)?;
        let actual_t = h.len() / d;
        anyhow::ensure!(
            actual_t == t_enc,
            "subsampler produced {actual_t} frames, expected {t_enc}"
        );
        for layer in &self.layers {
            encoder_layer_forward(layer, cfg, &mut h, t_enc, simd, pool)?;
        }
        rms_norm_rows_par(&mut h, t_enc, d, &self.final_norm, cfg.enc_rms_eps, pool);
        let mut out = vec![0.0f32; t_enc * cfg.dec_dim];
        run_gemm(&self.bridge, &h, t_enc, &mut out, simd, pool);
        Ok(out)
    }
}

fn subsample_forward(
    sub: &SubW,
    cfg: &CohereAsrConfig,
    mel: &[f32],
    mel_frames: usize,
    simd: SimdPath,
    pool: &Pool,
) -> anyhow::Result<Vec<f32>> {
    let f0 = cfg.num_mel_bins;
    let channels = cfg.enc_sub_channels;
    anyhow::ensure!(mel.len() == mel_frames * f0, "mel length {} != {}*{}", mel.len(), mel_frames, f0);
    let t1 = (mel_frames + 1) / 2;
    let f1 = f0 / 2;
    let t2 = (t1 + 1) / 2;
    let f2 = f1 / 2;
    let t3 = (t2 + 1) / 2;
    let f3 = f2 / 2;

    // Layer 0: Conv2d 1 -> 256, k=3 s=2 p=1, SiLU, layout [C, T1, F1].
    let mut sub0 = vec![0.0f32; channels * t1 * f1];
    let sub0_ptr = SharedPtr(sub0.as_mut_ptr());
    par_for_each(pool, t1 * f1, |idx| {
        let ti = idx / f1;
        let fi = idx % f1;
        let mut patch = [0.0f32; 9];
        for kt in 0..3 {
            let it = ti as isize * 2 + kt as isize - 1;
            for kf in 0..3 {
                let jf = fi as isize * 2 + kf as isize - 1;
                if it >= 0
                    && it < mel_frames as isize
                    && jf >= 0
                    && jf < f0 as isize
                {
                    patch[kt * 3 + kf] = mel[it as usize * f0 + jf as usize];
                }
            }
        }
        for c in 0..channels {
            let mut acc = sub.c0_b[c];
            for k in 0..9 {
                acc += sub.c0_w[c * 9 + k] * patch[k];
            }
            unsafe { sub0_ptr.write((c * t1 + ti) * f1 + fi, silu_f(acc)) };
        }
    });

    // Layer 1: depthwise k=3 s=2 p=1 -> [T2*F2, C], pointwise 256x256 -> bias+SiLU+transpose [C, T2, F2].
    let mut dw1 = vec![0.0f32; t2 * f2 * channels];
    let dw1_ptr = SharedPtr(dw1.as_mut_ptr());
    par_for_each(pool, t2 * f2, |p| {
        let to = p / f2;
        let fo = p % f2;
        for c in 0..channels {
            let mut acc = sub.c2_b[c];
            for kt in 0..3 {
                let it = to as isize * 2 + kt as isize - 1;
                if it < 0 || it >= t1 as isize {
                    continue;
                }
                for kf in 0..3 {
                    let jf = fo as isize * 2 + kf as isize - 1;
                    if jf < 0 || jf >= f1 as isize {
                        continue;
                    }
                    acc += sub.c2_w[c * 9 + kt * 3 + kf]
                        * unsafe { sub0_ptr.read((c * t1 + it as usize) * f1 + jf as usize) };
                }
            }
            unsafe { dw1_ptr.write(p * channels + c, acc) };
        }
    });
    let mut pw1 = vec![0.0f32; t2 * f2 * channels];
    run_gemm(&sub.c3_w, &dw1, t2 * f2, &mut pw1, simd, pool);
    let mut sub1 = vec![0.0f32; channels * t2 * f2];
    let sub1_ptr = SharedPtr(sub1.as_mut_ptr());
    par_for_each(pool, t2 * f2, |p| {
        let to = p / f2;
        let fo = p % f2;
        for c in 0..channels {
            unsafe {
                sub1_ptr.write(
                    (c * t2 + to) * f2 + fo,
                    silu_f(pw1[p * channels + c] + sub.c3_b[c]),
                )
            };
        }
    });

    // Layer 2: same depthwise/pointwise, then flatten [T3, C*F3] in frame/channel/freq order.
    let mut dw2 = vec![0.0f32; t3 * f3 * channels];
    let dw2_ptr = SharedPtr(dw2.as_mut_ptr());
    par_for_each(pool, t3 * f3, |p| {
        let to = p / f3;
        let fo = p % f3;
        for c in 0..channels {
            let mut acc = sub.c5_b[c];
            for kt in 0..3 {
                let it = to as isize * 2 + kt as isize - 1;
                if it < 0 || it >= t2 as isize {
                    continue;
                }
                for kf in 0..3 {
                    let jf = fo as isize * 2 + kf as isize - 1;
                    if jf < 0 || jf >= f2 as isize {
                        continue;
                    }
                    acc += sub.c5_w[c * 9 + kt * 3 + kf]
                        * unsafe { sub1_ptr.read((c * t2 + it as usize) * f2 + jf as usize) };
                }
            }
            unsafe { dw2_ptr.write(p * channels + c, acc) };
        }
    });
    let mut pw2 = vec![0.0f32; t3 * f3 * channels];
    run_gemm(&sub.c6_w, &dw2, t3 * f3, &mut pw2, simd, pool);
    let flat_k = channels * f3;
    anyhow::ensure!(sub.out_w.k == flat_k, "unexpected pre_encode.out k {}", sub.out_w.k);
    let mut flat = vec![0.0f32; t3 * flat_k];
    let flat_ptr = SharedPtr(flat.as_mut_ptr());
    par_for_each(pool, t3 * f3, |p| {
        let to = p / f3;
        let fo = p % f3;
        for c in 0..channels {
            unsafe {
                flat_ptr.write(
                    to * flat_k + c * f3 + fo,
                    silu_f(pw2[p * channels + c] + sub.c6_b[c]),
                )
            };
        }
    });
    let d = cfg.enc_dim;
    let mut out = vec![0.0f32; t3 * d];
    run_gemm(&sub.out_w, &flat, t3, &mut out, simd, pool);
    let out_ptr = SharedPtr(out.as_mut_ptr());
    par_for_each(pool, t3, |ti| {
        for i in 0..d {
            let v = unsafe { out_ptr.read(ti * d + i) };
            unsafe { out_ptr.write(ti * d + i, v + sub.out_b[i]) };
        }
    });
    Ok(out)
}

fn encoder_layer_forward(
    l: &EncLayer,
    cfg: &CohereAsrConfig,
    h: &mut [f32],
    t: usize,
    simd: SimdPath,
    pool: &Pool,
) -> anyhow::Result<()> {
    let d = cfg.enc_dim;
    let inters = cfg.enc_inter;
    let scale = cfg.enc_ff_scale;
    let eps = cfg.enc_rms_eps;

    // FF1
    let mut n = h.to_vec();
    rms_norm_rows_par(&mut n, t, d, &l.norm_ff1, eps, pool);
    let mut gu = vec![0.0f32; t * 2 * inters];
    run_gemm(&l.ff1_gu, &n, t, &mut gu, simd, pool);
    let mut act = vec![0.0f32; t * inters];
    swiglu_rows(&gu, &l.ff1_gu_b, &mut act, t, inters, pool);
    let mut ff = vec![0.0f32; t * d];
    run_gemm(&l.ff1_dn, &act, t, &mut ff, simd, pool);
    add_scaled_bias(h, &ff, &l.ff1_dn_b, t, d, scale, pool);

    // Self-attention
    let mut n = h.to_vec();
    rms_norm_rows_par(&mut n, t, d, &l.norm_attn, eps, pool);
    let mut qkv = vec![0.0f32; t * 3 * d];
    run_gemm(&l.qkv, &n, t, &mut qkv, simd, pool);
    let attn = encoder_attention(&qkv, l, cfg, t, pool);
    let mut ao = vec![0.0f32; t * d];
    run_gemm(&l.o_proj, &attn, t, &mut ao, simd, pool);
    add_scaled_bias(h, &ao, &l.o_bias, t, d, 1.0, pool);

    // Conformer convolution module
    let mut n = h.to_vec();
    rms_norm_rows_par(&mut n, t, d, &l.norm_conv, eps, pool);
    let mut gu = vec![0.0f32; t * 2 * d];
    run_gemm(&l.pw1, &n, t, &mut gu, simd, pool);
    let mut glu = vec![0.0f32; t * d];
    let glu_ptr = SharedPtr(glu.as_mut_ptr());
    par_for_each(pool, t, |ti| {
        let base = ti * 2 * d;
        for c in 0..d {
            let a = gu[base + c] + l.pw1_b[c];
            let b = gu[base + d + c] + l.pw1_b[d + c];
            unsafe { glu_ptr.write(ti * d + c, a * sigmoid_f(b)) };
        }
    });
    let mut conv = vec![0.0f32; t * d];
    let conv_ptr = SharedPtr(conv.as_mut_ptr());
    par_for_each(pool, t, |ti| {
        for c in 0..d {
            let mut s = l.dw_b[c];
            for k in 0..9 {
                let it = ti as isize + k as isize - 4;
                if it >= 0 && it < t as isize {
                    s += l.dw_w[c * 9 + k] * unsafe { glu_ptr.read(it as usize * d + c) };
                }
            }
            unsafe { conv_ptr.write(ti * d + c, silu_f(s)) };
        }
    });
    let mut pw2 = vec![0.0f32; t * d];
    run_gemm(&l.pw2, &conv, t, &mut pw2, simd, pool);
    add_scaled_bias(h, &pw2, &l.pw2_b, t, d, 1.0, pool);

    // FF2
    let mut n = h.to_vec();
    rms_norm_rows_par(&mut n, t, d, &l.norm_ff2, eps, pool);
    let mut gu = vec![0.0f32; t * 2 * inters];
    run_gemm(&l.ff2_gu, &n, t, &mut gu, simd, pool);
    let mut act = vec![0.0f32; t * inters];
    swiglu_rows(&gu, &l.ff2_gu_b, &mut act, t, inters, pool);
    let mut ff = vec![0.0f32; t * d];
    run_gemm(&l.ff2_dn, &act, t, &mut ff, simd, pool);
    add_scaled_bias(h, &ff, &l.ff2_dn_b, t, d, scale, pool);
    Ok(())
}

fn encoder_attention(
    qkv: &[f32],
    l: &EncLayer,
    cfg: &CohereAsrConfig,
    t: usize,
    pool: &Pool,
) -> Vec<f32> {
    let d = cfg.enc_dim;
    let heads = cfg.enc_heads;
    let dh = cfg.enc_head_dim;
    let half = dh / 2;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let mut q = vec![0.0f32; heads * t * dh];
    let mut k = vec![0.0f32; heads * t * dh];
    let mut v = vec![0.0f32; heads * t * dh];
    let qp = SharedPtr(q.as_mut_ptr());
    let kp = SharedPtr(k.as_mut_ptr());
    let vp = SharedPtr(v.as_mut_ptr());
    par_for_each(pool, heads * t, |idx| {
        let h = idx / t;
        let ti = idx % t;
        let qbase = ti * 3 * d + h * dh;
        let kbase = ti * 3 * d + d + h * dh;
        let vbase = ti * 3 * d + 2 * d + h * dh;
        let row = idx * dh;
        let mut qtmp = vec![0.0f32; dh];
        let mut ktmp = vec![0.0f32; dh];
        let mut qss = 0.0f32;
        let mut kss = 0.0f32;
        for j in 0..dh {
            let qv = qkv[qbase + j];
            let kv = qkv[kbase + j];
            qtmp[j] = qv * l.q_norm[j];
            ktmp[j] = kv * l.k_norm[j];
            unsafe { vp.write(row + j, qkv[vbase + j]) };
            qss += qv * qv;
            kss += kv * kv;
        }
        let qscale = (qss / dh as f32 + cfg.enc_rms_eps).sqrt().recip();
        let kscale = (kss / dh as f32 + cfg.enc_rms_eps).sqrt().recip();
        for j in 0..dh {
            qtmp[j] *= qscale;
            ktmp[j] *= kscale;
        }
        for i in 0..half {
            let inv_freq = (cfg.enc_rope_theta as f64).powf(-(2.0 * i as f64) / dh as f64);
            let ang = ti as f64 * inv_freq;
            let (cos, sin) = (ang.cos() as f32, ang.sin() as f32);
            let (a, b) = rope_pair(qtmp[i], qtmp[i + half], cos, sin);
            qtmp[i] = a;
            qtmp[i + half] = b;
            let (a, b) = rope_pair(ktmp[i], ktmp[i + half], cos, sin);
            ktmp[i] = a;
            ktmp[i + half] = b;
        }
        for j in 0..dh {
            unsafe {
                qp.write(row + j, qtmp[j] * scale);
                kp.write(row + j, ktmp[j]);
            }
        }
    });
    let mut out = vec![0.0f32; t * d];
    let outp = SharedPtr(out.as_mut_ptr());
    let chunks = ((t + 15) / 16).clamp(1, 8);
    par_for_each(pool, heads * chunks, |task| {
        let h = task / chunks;
        let ci = task % chunks;
        let per = t.div_ceil(chunks);
        let qs = ci * per;
        let qe = (qs + per).min(t);
        if qs >= qe {
            return;
        }
        let mut acc = vec![0.0f32; dh];
        let mut scores = vec![0.0f32; t];
        for tq in qs..qe {
            for x in acc.iter_mut() {
                *x = 0.0;
            }
            let qrow = (h * t + tq) * dh;
            let mut m = f32::NEG_INFINITY;
            for tk in 0..t {
                let krow = (h * t + tk) * dh;
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut j = 0usize;
                while j + 4 <= dh {
                    s0 += q[qrow + j] * k[krow + j];
                    s1 += q[qrow + j + 1] * k[krow + j + 1];
                    s2 += q[qrow + j + 2] * k[krow + j + 2];
                    s3 += q[qrow + j + 3] * k[krow + j + 3];
                    j += 4;
                }
                let mut dot = (s0 + s1) + (s2 + s3);
                while j < dh {
                    dot += q[qrow + j] * k[krow + j];
                    j += 1;
                }
                scores[tk] = dot;
                if dot > m {
                    m = dot;
                }
            }
            let mut z = 0.0f32;
            for tk in 0..t {
                let w = (scores[tk] - m).exp();
                z += w;
                let vrow = (h * t + tk) * dh;
                let mut j = 0usize;
                while j + 4 <= dh {
                    acc[j] += w * v[vrow + j];
                    acc[j + 1] += w * v[vrow + j + 1];
                    acc[j + 2] += w * v[vrow + j + 2];
                    acc[j + 3] += w * v[vrow + j + 3];
                    j += 4;
                }
                while j < dh {
                    acc[j] += w * v[vrow + j];
                    j += 1;
                }
            }
            let inv = 1.0 / z;
            for j in 0..dh {
                unsafe { outp.write(tq * d + h * dh + j, acc[j] * inv) };
            }
        }
    });
    out
}


pub(crate) struct DecLayer {
    self_norm: Vec<f32>,
    self_qkv: PackedMat,
    self_q_norm: Vec<f32>,
    self_k_norm: Vec<f32>,
    self_o: PackedMat,
    cross_norm: Vec<f32>,
    cross_q: PackedMat,
    cross_q_norm: Vec<f32>,
    cross_kv: PackedMat,
    cross_k_norm: Vec<f32>,
    cross_o: PackedMat,
    ffn_norm: Vec<f32>,
    ffn_gu: PackedMat,
    ffn_dn: PackedMat,
}

struct CrossCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

const MAX_MEL_FRAMES: usize = 3600;
const MAX_ENC_FRAMES: usize = 512;
const MAX_DEC_TOKENS: usize = 512;
const PROMPT_LEN_FIXED: usize = 6;

fn max_gen_tokens(prompt_len: usize, max_tokens: usize) -> usize {
    max_tokens.min(MAX_DEC_TOKENS.saturating_sub(prompt_len))
}

fn should_record_cross_row(pos: usize) -> bool {
    pos >= PROMPT_LEN_FIXED - 1
}

fn accumulate_cross_row(row: &mut [f32], weights: &[f32]) {
    for (r, w) in row.iter_mut().zip(weights.iter()) {
        *r += *w;
    }
}

fn run_gemv(mat: &PackedMat, x: &[f32], y: &mut [f32], simd: SimdPath, pool: &Pool) {
    gemv(mat, x, y, simd, pool);
}

#[derive(Clone, Copy)]
struct SharedPtr<T>(*mut T);
unsafe impl<T> Send for SharedPtr<T> {}
unsafe impl<T> Sync for SharedPtr<T> {}
impl<T> SharedPtr<T> {
    #[inline]
    unsafe fn write(self, idx: usize, v: T) {
        unsafe { *self.0.add(idx) = v };
    }
}
impl SharedPtr<f32> {
    #[inline]
    unsafe fn read(self, idx: usize) -> f32 {
        unsafe { *self.0.add(idx) }
    }
}

fn par_for_each(pool: &Pool, n: usize, task: impl Fn(usize) + Sync) {
    if n == 0 {
        return;
    }
    if n < 4 || pool.threads() <= 1 {
        for i in 0..n {
            task(i);
        }
        return;
    }
    let threads = pool.threads();
    pool.run(&|worker| {
        let mut i = worker;
        while i < n {
            task(i);
            i += threads;
        }
    });
}

fn rms_norm_rows_par(
    x: &mut [f32],
    rows: usize,
    dim: usize,
    w: &[f32],
    eps: f32,
    pool: &Pool,
) {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(w.len(), dim);
    if rows <= 1 || pool.threads() <= 1 {
        rms_norm_rows(x, rows, dim, w, eps);
        return;
    }
    let ptr = SharedPtr(x.as_mut_ptr());
    par_for_each(pool, rows, |r| {
        let base = r * dim;
        let mut ss = 0.0f32;
        for i in 0..dim {
            let v = unsafe { ptr.read(base + i) };
            ss += v * v;
        }
        let scale = (ss / dim as f32 + eps).sqrt().recip();
        for i in 0..dim {
            let v = unsafe { ptr.read(base + i) };
            unsafe { ptr.write(base + i, v * scale * w[i]) };
        }
    });
}

fn swiglu_rows(
    gu: &[f32],
    bias: &[f32],
    act: &mut [f32],
    rows: usize,
    inter: usize,
    pool: &Pool,
) {
    let ptr = SharedPtr(act.as_mut_ptr());
    par_for_each(pool, rows, |ti| {
        let gbase = ti * 2 * inter;
        let abase = ti * inter;
        for i in 0..inter {
            let g = gu[gbase + i] + bias[i];
            let u = gu[gbase + inter + i] + bias[inter + i];
            unsafe { ptr.write(abase + i, silu_f(g) * u) };
        }
    });
}

fn add_scaled_bias(
    h: &mut [f32],
    out: &[f32],
    bias: &[f32],
    rows: usize,
    dim: usize,
    scale: f32,
    pool: &Pool,
) {
    let ptr = SharedPtr(h.as_mut_ptr());
    par_for_each(pool, rows, |ti| {
        let base = ti * dim;
        for i in 0..dim {
            let v = unsafe { ptr.read(base + i) };
            unsafe { ptr.write(base + i, v + scale * (out[base + i] + bias[i])) };
        }
    });
}

fn packed_bytes(mat: &PackedMat) -> usize {
    mat.codes.len() + mat.params.len()
}

#[allow(clippy::too_many_arguments)]
fn gqa_self_attention(
    qkv: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    rope_row: &[f32],
    dec_heads: usize,
    dec_kv_heads: usize,
    dh: usize,
    pos: usize,
    max_pos: usize,
    eps: f32,
    cache_k: &mut [f32],
    cache_v: &mut [f32],
) -> Vec<f32> {
    let q_dim = dec_heads * dh;
    let kv_dim = dec_kv_heads * dh;
    assert_eq!(cache_k.len(), dec_kv_heads * max_pos * dh);
    assert_eq!(cache_v.len(), cache_k.len());
    let half = dh / 2;
    let group = dec_heads / dec_kv_heads;
    for kvh in 0..dec_kv_heads {
        let ksrc = &qkv[q_dim + kvh * dh..q_dim + (kvh + 1) * dh];
        let vsrc = &qkv[q_dim + kv_dim + kvh * dh..q_dim + kv_dim + (kvh + 1) * dh];
        let mut kn = ksrc.to_vec();
        let ss: f32 = kn.iter().map(|v| v * v).sum();
        let sc = (ss / dh as f32 + eps).sqrt().recip();
        for j in 0..dh {
            kn[j] *= sc * k_norm[j];
        }
        for i in 0..half {
            let (a, b) = rope_pair(kn[i], kn[i + half], rope_row[2 * i], rope_row[2 * i + 1]);
            kn[i] = a;
            kn[i + half] = b;
        }
        let co = (kvh * max_pos + pos) * dh;
        cache_k[co..co + dh].copy_from_slice(&kn);
        cache_v[co..co + dh].copy_from_slice(vsrc);
    }
    let mut out = vec![0.0f32; q_dim];
    let qscale = (dh as f32).sqrt().recip();
    let mut scores = vec![0.0f32; pos + 1];
    for hq in 0..dec_heads {
        let kvh = hq / group;
        let mut q = qkv[hq * dh..(hq + 1) * dh].to_vec();
        let ss: f32 = q.iter().map(|v| v * v).sum();
        let sc = (ss / dh as f32 + eps).sqrt().recip();
        for j in 0..dh {
            q[j] *= sc * q_norm[j];
        }
        for i in 0..half {
            let (a, b) = rope_pair(q[i], q[i + half], rope_row[2 * i], rope_row[2 * i + 1]);
            q[i] = a;
            q[i + half] = b;
        }
        for v in q.iter_mut() {
            *v *= qscale;
        }
        let mut max_s = f32::NEG_INFINITY;
        for p in 0..=pos {
            let kb = (kvh * max_pos + p) * dh;
            let mut dot = 0.0f32;
            for j in 0..dh {
                dot += q[j] * cache_k[kb + j];
            }
            scores[p] = dot;
            if dot > max_s {
                max_s = dot;
            }
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        for p in 0..=pos {
            let w = scores[p] * inv;
            let vb = (kvh * max_pos + p) * dh;
            for j in 0..dh {
                out[hq * dh + j] += w * cache_v[vb + j];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cross_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    q_norm: &[f32],
    dec_heads: usize,
    dh: usize,
    t_enc: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let q_dim = dec_heads * dh;
    assert_eq!(q.len(), q_dim);
    let mut out = vec![0.0f32; q_dim];
    let mut weights = vec![0.0f32; dec_heads * t_enc];
    let qscale = (dh as f32).sqrt().recip();
    let mut scores = vec![0.0f32; t_enc];
    for h in 0..dec_heads {
        let mut qn = q[h * dh..(h + 1) * dh].to_vec();
        let ss: f32 = qn.iter().map(|v| v * v).sum();
        let sc = (ss / dh as f32 + eps).sqrt().recip() * qscale;
        for j in 0..dh {
            qn[j] *= sc * q_norm[j];
        }
        let mut max_s = f32::NEG_INFINITY;
        for p in 0..t_enc {
            let kb = (h * t_enc + p) * dh;
            let mut dot = 0.0f32;
            for j in 0..dh {
                dot += qn[j] * k_cache[kb + j];
            }
            scores[p] = dot;
            if dot > max_s {
                max_s = dot;
            }
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        for p in 0..t_enc {
            let w = scores[p] * inv;
            weights[h * t_enc + p] = w;
            let vb = (h * t_enc + p) * dh;
            for j in 0..dh {
                out[h * dh + j] += w * v_cache[vb + j];
            }
        }
    }
    (out, weights)
}

fn embed_row(embed: &PackedMat, tok: usize, dec_dim: usize) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(tok < embed.rows, "token id {tok} out of range {}", embed.rows);
    let nb = dec_dim / 32;
    let mut out = vec![0.0f32; dec_dim];
    let mut block = [0.0f32; 32];
    for b in 0..nb {
        dequant_block_scalar(embed.fmt, &embed.codes, &embed.params, tok * nb + b, &mut block);
        out[b * 32..(b + 1) * 32].copy_from_slice(&block);
    }
    Ok(out)
}

fn build_cross_caches(
    layers: &[DecLayer],
    enc: &[f32],
    cfg: &CohereAsrConfig,
    t_enc: usize,
    simd: SimdPath,
    pool: &Pool,
) -> anyhow::Result<Vec<CrossCache>> {
    let heads = cfg.dec_heads;
    let dh = cfg.dec_head_dim;
    let q_dim = heads * dh;
    let eps = cfg.dec_rms_eps;
    let mut out = Vec::with_capacity(layers.len());
    for dl in layers {
        let mut kv = vec![0.0f32; t_enc * 2 * q_dim];
        run_gemm(&dl.cross_kv, enc, t_enc, &mut kv, simd, pool);
        let mut k = vec![0.0f32; heads * t_enc * dh];
        let mut v = vec![0.0f32; heads * t_enc * dh];
        for t in 0..t_enc {
            for h in 0..heads {
                let kraw = &kv[t * 2 * q_dim + h * dh..t * 2 * q_dim + (h + 1) * dh];
                let mut ss = 0.0f32;
                for &x in kraw {
                    ss += x * x;
                }
                let sc = (ss / dh as f32 + eps).sqrt().recip();
                let kbase = (h * t_enc + t) * dh;
                let vbase = (h * t_enc + t) * dh;
                for j in 0..dh {
                    k[kbase + j] = kraw[j] * sc * dl.cross_k_norm[j];
                    v[vbase + j] = kv[t * 2 * q_dim + q_dim + h * dh + j];
                }
            }
        }
        out.push(CrossCache { k, v });
    }
    Ok(out)
}

struct DecodeCtx<'a> {
    cfg: &'a CohereAsrConfig,
    layers: &'a [DecLayer],
    final_norm: &'a [f32],
    embed: &'a PackedMat,
    lm_head: Option<&'a PackedMat>,
    rope: &'a [f32],
    cross: &'a [CrossCache],
    t_enc: usize,
    simd: SimdPath,
    pool: &'a Pool,
}

impl<'a> DecodeCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        tok: u32,
        pos: usize,
        self_k: &mut [Vec<f32>],
        self_v: &mut [Vec<f32>],
        record_weights: bool,
        mut cross_row: Option<&mut [f32]>,
    ) -> anyhow::Result<u32> {
        let cfg = self.cfg;
        let dec_dim = cfg.dec_dim;
        let heads = cfg.dec_heads;
        let kv_heads = cfg.dec_kv_heads;
        let dh = cfg.dec_head_dim;
        let q_dim = heads * dh;
        let kv_dim = kv_heads * dh;
        let eps = cfg.dec_rms_eps;
        let mut h = embed_row(self.embed, tok as usize, dec_dim)?;
        let half = dh / 2;
        let rope_row = &self.rope[pos * half * 2..(pos + 1) * half * 2];
        for (li, dl) in self.layers.iter().enumerate() {
            let mut n = h.clone();
            rms_norm_rows(&mut n, 1, dec_dim, &dl.self_norm, eps);
            let mut qkv = vec![0.0f32; q_dim + 2 * kv_dim];
            run_gemv(&dl.self_qkv, &n, &mut qkv, self.simd, self.pool);
            let attn_out = gqa_self_attention(
                &qkv,
                &dl.self_q_norm,
                &dl.self_k_norm,
                rope_row,
                heads,
                kv_heads,
                dh,
                pos,
                MAX_DEC_TOKENS,
                eps,
                &mut self_k[li],
                &mut self_v[li],
            );
            let mut sub = vec![0.0f32; dec_dim];
            run_gemv(&dl.self_o, &attn_out, &mut sub, self.simd, self.pool);
            for i in 0..dec_dim {
                h[i] += sub[i];
            }

            let mut n = h.clone();
            rms_norm_rows(&mut n, 1, dec_dim, &dl.cross_norm, eps);
            let mut q = vec![0.0f32; q_dim];
            run_gemv(&dl.cross_q, &n, &mut q, self.simd, self.pool);
            let (cout, weights) = cross_attention(
                &q,
                &self.cross[li].k,
                &self.cross[li].v,
                &dl.cross_q_norm,
                heads,
                dh,
                self.t_enc,
                eps,
            );
            if record_weights {
                if let Some(row) = cross_row.as_deref_mut() {
                    accumulate_cross_row(row, &weights);
                }
            }
            let mut sub = vec![0.0f32; dec_dim];
            run_gemv(&dl.cross_o, &cout, &mut sub, self.simd, self.pool);
            for i in 0..dec_dim {
                h[i] += sub[i];
            }

            let mut n = h.clone();
            rms_norm_rows(&mut n, 1, dec_dim, &dl.ffn_norm, eps);
            let mut gu = vec![0.0f32; 2 * cfg.dec_inter];
            run_gemv(&dl.ffn_gu, &n, &mut gu, self.simd, self.pool);
            let mut act = vec![0.0f32; cfg.dec_inter];
            for i in 0..cfg.dec_inter {
                act[i] = silu_f(gu[i]) * gu[cfg.dec_inter + i];
            }
            let mut sub = vec![0.0f32; dec_dim];
            run_gemv(&dl.ffn_dn, &act, &mut sub, self.simd, self.pool);
            for i in 0..dec_dim {
                h[i] += sub[i];
            }
        }
        rms_norm_rows(&mut h, 1, dec_dim, self.final_norm, eps);
        let lm = self.lm_head.unwrap_or(self.embed);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        run_gemv(lm, &h, &mut logits, self.simd, self.pool);
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        Ok(best as u32)
    }
}

impl Encoder {
    fn packed_bytes(&self) -> usize {
        let mut total = packed_bytes(&self.sub.c3_w)
            + packed_bytes(&self.sub.c6_w)
            + packed_bytes(&self.sub.out_w)
            + packed_bytes(&self.bridge);
        for l in &self.layers {
            total += packed_bytes(&l.ff1_gu)
                + packed_bytes(&l.ff1_dn)
                + packed_bytes(&l.qkv)
                + packed_bytes(&l.o_proj)
                + packed_bytes(&l.pw1)
                + packed_bytes(&l.pw2)
                + packed_bytes(&l.ff2_gu)
                + packed_bytes(&l.ff2_dn);
        }
        total
    }
}

fn accumulate_chunk_timing(
    total: &mut CohereTiming,
    tm: CohereTiming,
    offset_s: f64,
    has_text: bool,
) {
    for mut w in tm.words {
        w.start = ((w.start + offset_s) * 100.0).round() / 100.0;
        w.end = ((w.end + offset_s) * 100.0).round() / 100.0;
        total.words.push(w);
    }
    if !tm.timestamps_exact && has_text {
        total.timestamps_exact = false;
    }
    total.mel_ms += tm.mel_ms;
    total.enc_ms += tm.enc_ms;
    total.dec_ms += tm.dec_ms;
    total.total_ms += tm.total_ms;
    total.enc_frames += tm.enc_frames;
    total.n_tokens += tm.n_tokens;
}

pub struct CohereAsrCpu {
    cfg: CohereAsrConfig,
    simd: SimdPath,
    threads: usize,
    tok: CohereAsrTokenizer,
    mel: MelFrontend,
    encoder: Encoder,
    dec_layers: Vec<DecLayer>,
    dec_final_norm: Vec<f32>,
    embed: PackedMat,
    lm_head: Option<PackedMat>,
    dec_rope: Vec<f32>,
}

impl CohereAsrCpu {
    pub fn load(dir: &Path, quant: CohereQuant) -> anyhow::Result<Self> {
        let t0 = Instant::now();
        let cfg = CohereAsrConfig::from_dir(dir)?;
        validate_config(&cfg)?;
        let simd = SimdPath::resolve(std::env::var("LUNATIC_ASR_SIMD").ok().as_deref())?;
        let threads = resolve_threads(std::env::var("LUNATIC_ASR_THREADS").ok().as_deref())?;
        let tok = CohereAsrTokenizer::from_dir(dir)?;
        let st = Safetensors::open_dir(dir)?;
        let fb_opt = if st.contains("preprocessor.featurizer.fb") {
            Some(st.read_f32("preprocessor.featurizer.fb")?)
        } else {
            None
        };
        let win_opt = if st.contains("preprocessor.featurizer.window") {
            Some(st.read_f32("preprocessor.featurizer.window")?)
        } else {
            None
        };
        let mel = MelFrontend::new(fb_opt, win_opt);
        let enc_mode = quant.enc;
        let dec_mode = quant.dec;
        let mut cache = Cache::open(dir, &st, &format!("cohere-cpu-{enc_mode:?}-{dec_mode:?}"));
        let mut scratch = Vec::new();
        let encoder = Encoder::load(&mut cache, &st, &cfg, enc_mode, &mut scratch)?;
        let dec_dim = cfg.dec_dim;
        let dec_heads = cfg.dec_heads;
        let dec_kv_heads = cfg.dec_kv_heads;
        let dec_dh = cfg.dec_head_dim;
        let q_dim = dec_heads * dec_dh;
        let kv_dim = dec_kv_heads * dec_dh;
        let mut dec_layers = Vec::with_capacity(cfg.dec_layers);
        for l in 0..cfg.dec_layers {
            let p = format!("transf_decoder._decoder.layers.{l}");
            let names = |suffixes: &[&str]| -> Vec<String> {
                suffixes.iter().map(|s| format!("{p}.{s}")).collect()
            };
            let self_qkv = load_packed_mat(
                &mut cache,
                &st,
                &names(&[
                    "self_attention.q_proj.weight",
                    "self_attention.k_proj.weight",
                    "self_attention.v_proj.weight",
                ]),
                q_dim + 2 * kv_dim,
                dec_dim,
                dec_mode,
                &mut scratch,
            )?;
            let self_o = load_packed_mat(
                &mut cache,
                &st,
                &names(&["self_attention.o_proj.weight"]),
                dec_dim,
                q_dim,
                dec_mode,
                &mut scratch,
            )?;
            let cross_q = load_packed_mat(
                &mut cache,
                &st,
                &names(&["cross_attention.q_proj.weight"]),
                q_dim,
                dec_dim,
                dec_mode,
                &mut scratch,
            )?;
            let cross_kv = load_packed_mat(
                &mut cache,
                &st,
                &names(&[
                    "cross_attention.k_proj.weight",
                    "cross_attention.v_proj.weight",
                ]),
                2 * q_dim,
                dec_dim,
                WeightFmt::F16,
                &mut scratch,
            )?;
            let cross_o = load_packed_mat(
                &mut cache,
                &st,
                &names(&["cross_attention.o_proj.weight"]),
                dec_dim,
                q_dim,
                dec_mode,
                &mut scratch,
            )?;
            let ffn_gu = load_packed_mat(
                &mut cache,
                &st,
                &names(&["ffn.gate_proj.weight", "ffn.up_proj.weight"]),
                2 * cfg.dec_inter,
                dec_dim,
                dec_mode,
                &mut scratch,
            )?;
            let ffn_dn = load_packed_mat(
                &mut cache,
                &st,
                &names(&["ffn.down_proj.weight"]),
                dec_dim,
                cfg.dec_inter,
                dec_mode,
                &mut scratch,
            )?;
            dec_layers.push(DecLayer {
                self_norm: read_tensor(&st, &format!("{p}.self_norm.weight"), dec_dim)?,
                self_qkv,
                self_q_norm: read_tensor(&st, &format!("{p}.self_attention.q_norm.weight"), dec_dh)?,
                self_k_norm: read_tensor(&st, &format!("{p}.self_attention.k_norm.weight"), dec_dh)?,
                self_o,
                cross_norm: read_tensor(&st, &format!("{p}.cross_norm.weight"), dec_dim)?,
                cross_q,
                cross_q_norm: read_tensor(&st, &format!("{p}.cross_attention.q_norm.weight"), dec_dh)?,
                cross_kv,
                cross_k_norm: read_tensor(&st, &format!("{p}.cross_attention.k_norm.weight"), dec_dh)?,
                cross_o,
                ffn_norm: read_tensor(&st, &format!("{p}.ffn_norm.weight"), dec_dim)?,
                ffn_gu,
                ffn_dn,
            });
        }
        let dec_final_norm = read_tensor(&st, "transf_decoder._decoder.final_norm.weight", dec_dim)?;
        let embed = load_packed_mat(
            &mut cache,
            &st,
            &["transf_decoder._decoder.embedding.token_embedding.weight".into()],
            cfg.vocab_size,
            dec_dim,
            WeightFmt::F16,
            &mut scratch,
        )?;
        let lm_head = if dec_mode == WeightFmt::F16 {
            None
        } else {
            Some(load_packed_mat(
                &mut cache,
                &st,
                &["transf_decoder._decoder.embedding.token_embedding.weight".into()],
                cfg.vocab_size,
                dec_dim,
                dec_mode,
                &mut scratch,
            )?)
        };
        let half = dec_dh / 2;
        let mut dec_rope = Vec::with_capacity(MAX_DEC_TOKENS * half * 2);
        for pos in 0..MAX_DEC_TOKENS {
            for i in 0..half {
                let inv_freq = (cfg.dec_rope_theta as f64).powf(-(2.0 * i as f64) / dec_dh as f64);
                let ang = pos as f64 * inv_freq;
                dec_rope.push(ang.cos() as f32);
                dec_rope.push(ang.sin() as f32);
            }
        }
        cache.finish();
        let mut weight_bytes = encoder.packed_bytes() + packed_bytes(&embed);
        if let Some(lm) = &lm_head {
            weight_bytes += packed_bytes(lm);
        }
        for dl in &dec_layers {
            weight_bytes += packed_bytes(&dl.self_qkv)
                + packed_bytes(&dl.self_o)
                + packed_bytes(&dl.cross_q)
                + packed_bytes(&dl.cross_kv)
                + packed_bytes(&dl.cross_o)
                + packed_bytes(&dl.ffn_gu)
                + packed_bytes(&dl.ffn_dn);
        }
        eprintln!(
            "CohereAsrCpu loaded: {}L enc (d={}) + {}L dec (d={}) [{:?}] {:.1} MiB CPU [{} , {} threads] in {:.0} ms",
            cfg.enc_layers,
            cfg.enc_dim,
            cfg.dec_layers,
            cfg.dec_dim,
            quant,
            weight_bytes as f64 / (1024.0 * 1024.0),
            simd.as_str(),
            threads,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(Self {
            cfg,
            simd,
            threads,
            tok,
            mel,
            encoder,
            dec_layers,
            dec_final_norm,
            embed,
            lm_head,
            dec_rope,
        })
    }

    pub fn supports_auto_fallback(cfg: &CohereAsrConfig) -> bool {
        is_nano_config(cfg)
    }

    pub fn simd_path(&self) -> SimdPath {
        self.simd
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        lang: Option<&str>,
        mode: &str,
        pnc: bool,
        max_tokens: usize,
    ) -> anyhow::Result<(String, CohereTiming)> {
        let chunks = split_audio_chunks(pcm);
        if chunks.len() == 1 {
            let (txt, _, tm) = self.transcribe_chunk(chunks[0], lang, mode, pnc, max_tokens)?;
            return Ok((txt, tm));
        }
        let mut texts = Vec::with_capacity(chunks.len());
        let mut total = CohereTiming {
            audio_s: pcm.len() as f64 / SAMPLE_RATE as f64,
            timestamps_exact: true,
            ..Default::default()
        };
        let mut offset_samples = 0usize;
        for ch in chunks {
            let offset_s = offset_samples as f64 / SAMPLE_RATE as f64;
            let (txt, _, tm) = self.transcribe_chunk(ch, lang, mode, pnc, max_tokens)?;
            let has_text = !txt.is_empty();
            if has_text {
                texts.push(txt);
            }
            accumulate_chunk_timing(&mut total, tm, offset_s, has_text);
            offset_samples += ch.len();
        }
        Ok((texts.join(" "), total))
    }

    fn transcribe_chunk(
        &self,
        pcm: &[f32],
        lang: Option<&str>,
        mode: &str,
        pnc: bool,
        max_tokens: usize,
    ) -> anyhow::Result<(String, Vec<u32>, CohereTiming)> {
        let t_all = Instant::now();
        let audio_s = pcm.len() as f64 / SAMPLE_RATE as f64;
        let t_mel = Instant::now();
        let (mel_data, mel_frames) = self.mel.extract(pcm);
        let mel_ms = t_mel.elapsed().as_secs_f64() * 1e3;
        if mel_frames == 0 {
            return Ok((
                String::new(),
                Vec::new(),
                CohereTiming { audio_s, mel_ms, ..Default::default() },
            ));
        }
        anyhow::ensure!(mel_frames <= MAX_MEL_FRAMES, "mel_frames {mel_frames} exceeds {MAX_MEL_FRAMES}");
        let t_enc = self.cfg.subsampled_len(mel_frames);
        anyhow::ensure!(t_enc <= MAX_ENC_FRAMES, "t_enc {t_enc} exceeds {MAX_ENC_FRAMES}");
        let pool = Pool::new(self.threads)?;

        let t_enc_start = Instant::now();
        let enc_out = self.encoder.forward(
            &self.cfg,
            &mel_data,
            mel_frames,
            t_enc,
            self.simd,
            &pool,
        )?;
        let cross = build_cross_caches(
            &self.dec_layers,
            &enc_out,
            &self.cfg,
            t_enc,
            self.simd,
            &pool,
        )?;
        let enc_ms = t_enc_start.elapsed().as_secs_f64() * 1e3;

        let t_dec_start = Instant::now();
        let prompt = self.tok.build_prompt(lang, mode, pnc)?;
        anyhow::ensure!(
            prompt.len() == PROMPT_LEN_FIXED,
            "expected {PROMPT_LEN_FIXED} prompt tokens, got {}",
            prompt.len()
        );
        let max_gen = max_gen_tokens(prompt.len(), max_tokens);
        let mut self_k = vec![
            vec![0.0f32; self.cfg.dec_kv_heads * MAX_DEC_TOKENS * self.cfg.dec_head_dim];
            self.cfg.dec_layers
        ];
        let mut self_v = self_k.clone();
        let ctx = DecodeCtx {
            cfg: &self.cfg,
            layers: &self.dec_layers,
            final_norm: &self.dec_final_norm,
            embed: &self.embed,
            lm_head: self.lm_head.as_ref(),
            rope: &self.dec_rope,
            cross: &cross,
            t_enc,
            simd: self.simd,
            pool: &pool,
        };
        for pos in 0..(PROMPT_LEN_FIXED - 1) {
            ctx.step(prompt[pos], pos, &mut self_k, &mut self_v, false, None)?;
        }
        let mut out_ids = Vec::new();
        let mut attn_w = Vec::new();
        if max_gen > 0 {
            let mut pos = PROMPT_LEN_FIXED - 1;
            let mut row = vec![0.0f32; self.cfg.dec_heads * t_enc];
            let mut tok = ctx.step(
                prompt[PROMPT_LEN_FIXED - 1],
                pos,
                &mut self_k,
                &mut self_v,
                should_record_cross_row(pos),
                Some(&mut row),
            )?;
            loop {
                if tok == self.cfg.eos_token_id || out_ids.len() >= max_gen {
                    break;
                }
                out_ids.push(tok);
                attn_w.extend_from_slice(&row);
                if out_ids.len() >= max_gen {
                    break;
                }
                pos += 1;
                if pos >= MAX_DEC_TOKENS {
                    break;
                }
                row.fill(0.0);
                tok = ctx.step(
                    tok,
                    pos,
                    &mut self_k,
                    &mut self_v,
                    should_record_cross_row(pos),
                    Some(&mut row),
                )?;
            }
        }
        let dec_ms = t_dec_start.elapsed().as_secs_f64() * 1e3;
        let text = self.tok.decode(&out_ids);
        let words = if !out_ids.is_empty() && t_enc > 0 {
            align_word_timestamps_dtw(
                &self.tok,
                &out_ids,
                &attn_w,
                self.cfg.dec_heads,
                t_enc,
                t_enc,
                0.0,
                audio_s,
            )
        } else {
            Vec::new()
        };
        let timestamps_exact = !words.is_empty();
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok((
            text,
            out_ids.clone(),
            CohereTiming {
                audio_s,
                mel_ms,
                enc_ms,
                dec_ms,
                total_ms,
                enc_frames: t_enc,
                n_tokens: out_ids.len(),
                words,
                timestamps_exact,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr_cache::Cache;
    use crate::cohere_asr::{quantize_q4_1_rows, CohereAsrConfig, WeightFmt};
    use crate::safetensors::Safetensors;

    #[test]
    fn validate_config_structural_invariants() {
        let cfg = test_support::tiny_config(1);
        validate_config(&cfg).unwrap();
        let mut bad = cfg.clone();
        bad.enc_head_dim = 8;
        assert!(validate_config(&bad).is_err());
        let mut bad = cfg.clone();
        bad.dec_heads = 3;
        bad.dec_kv_heads = 2;
        assert!(validate_config(&bad).is_err());
        let mut bad = cfg.clone();
        bad.enc_conv_kernel = 7;
        assert!(validate_config(&bad).is_err());
    }

    #[test]
    fn nano_auto_fallback_matches_only_nano_dims() {
        let nano = CohereAsrConfig {
            enc_layers: 24,
            enc_dim: 768,
            enc_heads: 8,
            enc_head_dim: 96,
            enc_inter: 2304,
            enc_conv_kernel: 9,
            enc_ff_scale: 0.5,
            enc_rms_eps: 2.44140625e-10,
            enc_rope_theta: 10_000.0,
            enc_sub_channels: 256,
            enc_sub_factor: 8,
            num_mel_bins: 128,
            dec_layers: 4,
            dec_dim: 1024,
            dec_heads: 8,
            dec_kv_heads: 4,
            dec_head_dim: 128,
            dec_inter: 3072,
            dec_rms_eps: 2.44140625e-10,
            dec_rope_theta: 10_000.0,
            dec_max_pos: 4096,
            vocab_size: 16384,
            eos_token_id: 3,
            bos_token_id: 4,
            decoder_start_token_id: 13764,
        };
        assert!(is_nano_config(&nano));
        let mut c = nano.clone();
        c.enc_layers = 12;
        assert!(!is_nano_config(&c));
        let mut c = nano.clone();
        c.dec_heads = 4;
        assert!(!is_nano_config(&c));
        let mut c = nano.clone();
        c.vocab_size = 8192;
        assert!(!is_nano_config(&c));
        let mut c = nano;
        c.enc_dim = 512;
        assert!(!is_nano_config(&c));
    }

    fn packed_f16_row_one(rows: usize, k: usize) -> PackedMat {
        let mut codes = vec![0u8; rows * k * 2];
        codes[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
        PackedMat { codes, params: Vec::new(), rows, k, fmt: WeightFmt::F16 }
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    #[test]
    fn batch_norm_fold_matches_formula() {
        let dw_w = [1.0f32, -2.0, 0.5];
        let dw_b = [0.25f32, 0.0, -1.0];
        let bn_w = [2.0f32, 1.5, 0.75];
        let bn_b = [0.5f32, -0.25, 0.1];
        let bn_mean = [0.1f32, -0.2, 0.3];
        let bn_var = [4.0f32, 0.25, 1.0];
        let (w, b) = fold_batch_norm(&dw_w, &dw_b, &bn_w, &bn_b, &bn_mean, &bn_var);
        for c in 0..3 {
            let s = bn_w[c] / (bn_var[c] + 1e-5f32).sqrt();
            assert!((w[c] - dw_w[c] * s).abs() < 1e-6);
            assert!((b[c] - ((dw_b[c] - bn_mean[c]) * s + bn_b[c])).abs() < 1e-6);
        }
    }

    #[test]
    fn subsampler_conv_shapes_and_values() {
        let cfg = test_support::tiny_config(1);
        let d = cfg.enc_dim;
        let mut c0_w = vec![0.0f32; 256 * 9];
        let mut c0_b = vec![0.0f32; 256];
        c0_b[0] = 1.0;
        let _ = &mut c0_w;
        let mut c2_w = vec![0.0f32; 256 * 9];
        c2_w[4] = 1.0; // channel 0 center kernel (kt=1,kf=1)
        let mut c5_w = vec![0.0f32; 256 * 9];
        c5_w[4] = 1.0;
        let sub = SubW {
            c0_w,
            c0_b,
            c2_w,
            c2_b: vec![0.0; 256],
            c3_w: packed_f16_row_one(256, 256),
            c3_b: vec![0.0; 256],
            c5_w,
            c5_b: vec![0.0; 256],
            c6_w: packed_f16_row_one(256, 256),
            c6_b: vec![0.0; 256],
            out_w: packed_f16_row_one(d, 4096),
            out_b: vec![0.0; d],
        };
        let mel_frames = 5usize;
        let mel = vec![0.3f32; mel_frames * 128];
        let pool = Pool::new(1).unwrap();
        let out = subsample_forward(&sub, &cfg, &mel, mel_frames, SimdPath::Scalar, &pool).unwrap();
        assert_eq!(out.len(), 1 * d);
        let s1 = silu(1.0);
        let s3 = silu(silu(s1));
        assert!((out[0] - s3).abs() < 1e-4, "got {} expect {s3}", out[0]);
        assert!(out[1..].iter().all(|&v| v.abs() < 1e-6));
    }

    #[test]
    fn rope_bidirectional_attention_and_ff_scale() {
        let (a, b) = rope_pair(1.0, 2.0, 0.0, 1.0);
        assert!((a + 2.0).abs() < 1e-6);
        assert!((b - 1.0).abs() < 1e-6);
        let (a, b) = rope_pair(1.0, 2.0, 1.0, 0.0);
        assert!((a - 1.0).abs() < 1e-6 && (b - 2.0).abs() < 1e-6);

        let dir = tempfile::tempdir().unwrap();
        let cfg05 = test_support::tiny_config(1);
        test_support::write_tiny_encoder(dir.path(), &cfg05, false).unwrap();
        let st = Safetensors::open_dir(dir.path()).unwrap();
        let mut cache = Cache::default();
        let mut scratch = Vec::new();
        let enc = Encoder::load(&mut cache, &st, &cfg05, WeightFmt::F16, &mut scratch).unwrap();
        let mel_frames = 9usize;
        let mel: Vec<f32> = (0..mel_frames * 128)
            .map(|i| (((i * 29) % 97) as f32 / 97.0 - 0.4) * 0.5)
            .collect();
        let pool = Pool::new(1).unwrap();
        let out05 = enc.forward(&cfg05, &mel, mel_frames, 2, SimdPath::Scalar, &pool).unwrap();
        let mut cfg025 = cfg05.clone();
        cfg025.enc_ff_scale = 0.25;
        let out025 = enc.forward(&cfg025, &mel, mel_frames, 2, SimdPath::Scalar, &pool).unwrap();
        let max_diff = out05
            .iter()
            .zip(out025.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-5, "expected ff scale to change output, diff={max_diff}");

        // Zero layer weights/biases must leave the residual stream unchanged.
        let dir2 = tempfile::tempdir().unwrap();
        test_support::write_tiny_encoder(dir2.path(), &cfg05, true).unwrap();
        let st2 = Safetensors::open_dir(dir2.path()).unwrap();
        let mut cache2 = Cache::default();
        let enc0 = Encoder::load(&mut cache2, &st2, &cfg05, WeightFmt::F16, &mut scratch).unwrap();
        let out0 = enc0.forward(&cfg05, &mel, mel_frames, 2, SimdPath::Scalar, &pool).unwrap();
        let expected = (cfg05.enc_dim as f32).sqrt();
        for t in 0..2 {
            assert!((out0[t * cfg05.dec_dim] - expected).abs() < 1e-3, "got {}", out0[t * cfg05.dec_dim]);
            assert!(out0[t * cfg05.dec_dim + 1..(t + 1) * cfg05.dec_dim].iter().all(|&v| v.abs() < 1e-4));
        }
    }

    #[test]
    fn encoder_forward_deterministic_and_shaped() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_support::tiny_config(1);
        test_support::write_tiny_encoder(dir.path(), &cfg, false).unwrap();
        let st = Safetensors::open_dir(dir.path()).unwrap();
        let mut cache = Cache::default();
        let mut scratch = Vec::new();
        let enc = Encoder::load(&mut cache, &st, &cfg, WeightFmt::F16, &mut scratch).unwrap();
        let mel_frames = 9usize;
        let mel: Vec<f32> = (0..mel_frames * 128).map(|i| ((i % 31) as f32) * 0.01).collect();
        let pool = Pool::new(1).unwrap();
        let t_enc = cfg.subsampled_len(mel_frames);
        assert_eq!(t_enc, 2);
        let a = enc.forward(&cfg, &mel, mel_frames, t_enc, SimdPath::Scalar, &pool).unwrap();
        let b = enc.forward(&cfg, &mel, mel_frames, t_enc, SimdPath::Scalar, &pool).unwrap();
        assert_eq!(a.len(), t_enc * cfg.dec_dim);
        assert_eq!(a, b);
    }

    #[test]
    fn packed_matrix_loader_roundtrip_and_cache_hit() {
        let dir = tempfile::tempdir().unwrap();
        let data: Vec<f32> = (0..4 * 64).map(|i| ((i * 17) % 23) as f32 * 0.25 - 2.0).collect();
        test_support::write_safetensors(dir.path(), &[("w", &[4, 64], &data)]).unwrap();
        let st = Safetensors::open_dir(dir.path()).unwrap();
        let mut scratch = Vec::new();
        let names = vec!["w".to_string()];
        let mut cache = Cache::open(dir.path(), &st, "cohere-cpu-test");
        let mat = load_packed_mat(&mut cache, &st, &names, 4, 64, WeightFmt::Q4_1, &mut scratch).unwrap();
        cache.finish();
        let (codes, params) = quantize_q4_1_rows(&data, 4, 64);
        assert_eq!(mat.codes, codes);
        assert_eq!(mat.params, bytemuck::cast_slice::<u16, u8>(&params).to_vec());
        let cache_path = dir.path().join(".lunatic-cohere-cpu-test.asrc");
        assert!(cache_path.is_file(), "cache file missing at {}", cache_path.display());

        let mut cache2 = Cache::open(dir.path(), &st, "cohere-cpu-test");
        let mat2 = load_packed_mat(&mut cache2, &st, &names, 4, 64, WeightFmt::Q4_1, &mut scratch).unwrap();
        assert_eq!(mat.codes, mat2.codes);
        assert_eq!(mat.params, mat2.params);
        cache2.finish();

        let mut cache3 = Cache::open(dir.path(), &st, "cohere-cpu-test-f16");
        let f16_mat = load_packed_mat(&mut cache3, &st, &names, 4, 64, WeightFmt::F16, &mut scratch).unwrap();
        assert_eq!(f16_mat.params.len(), 0);
        assert_eq!(f16_mat.codes.len(), 4 * 64 * 2);
        cache3.finish();

        let mut cache4 = Cache::open(dir.path(), &st, "cohere-cpu-test");
        assert!(load_packed_mat(&mut cache4, &st, &names, 5, 64, WeightFmt::Q4_1, &mut scratch).is_err());
        assert!(load_packed_mat(&mut cache4, &st, &["missing".to_string()], 4, 64, WeightFmt::Q4_1, &mut scratch).is_err());
    }

    #[test]
    fn decoder_gqa_attention_toy_values() {
        let dec_heads = 2usize;
        let dec_kv_heads = 1usize;
        let dh = 4usize;
        let max_pos = 8usize;
        let mut cache_k = vec![0.0f32; dec_kv_heads * max_pos * dh];
        let mut cache_v = vec![0.0f32; dec_kv_heads * max_pos * dh];
        for j in 0..dh {
            cache_v[7 * dh + j] = 9.0;
        }
        let q_norm = vec![1.0f32; dh];
        let k_norm = vec![1.0f32; dh];
        let rope = [1.0f32, 0.0, 1.0, 0.0];
        let qkv0 = vec![
            1.0, 0.0, 0.0, 0.0, // q head 0
            0.0, 1.0, 0.0, 0.0, // q head 1
            1.0, 0.0, 0.0, 0.0, // k kv head 0
            2.0, 3.0, 4.0, 5.0, // v kv head 0
        ];
        let out0 = gqa_self_attention(
            &qkv0, &q_norm, &k_norm, &rope, dec_heads, dec_kv_heads, dh, 0, max_pos, 1e-6,
            &mut cache_k, &mut cache_v,
        );
        for h in 0..dec_heads {
            for j in 0..dh {
                assert!((out0[h * dh + j] - [2.0, 3.0, 4.0, 5.0][j]).abs() < 1e-5);
            }
        }
        let qkv1 = vec![
            0.0, 1.0, 0.0, 0.0, // q head 0
            0.0, 0.0, 1.0, 0.0, // q head 1
            0.0, 1.0, 0.0, 0.0, // k kv head 0
            1.0, 0.0, 0.0, 0.0, // v kv head 0
        ];
        let out1 = gqa_self_attention(
            &qkv1, &q_norm, &k_norm, &rope, dec_heads, dec_kv_heads, dh, 1, max_pos, 1e-6,
            &mut cache_k, &mut cache_v,
        );
        for j in 0..dh {
            assert!((cache_v[dh + j] - qkv1[12 + j]).abs() < 1e-5);
        }
        let e2 = (2.0f32).exp();
        let w1 = e2 / (1.0 + e2);
        let w0 = 1.0 - w1;
        let v0 = [2.0f32, 3.0, 4.0, 5.0];
        let v1 = [1.0f32, 0.0, 0.0, 0.0];
        for j in 0..dh {
            let expect0 = w0 * v0[j] + w1 * v1[j];
            assert!((out1[j] - expect0).abs() < 1e-4, "head0 j={j}: {} vs {expect0}", out1[j]);
            let expect1 = 0.5 * v0[j] + 0.5 * v1[j];
            assert!((out1[4 + j] - expect1).abs() < 1e-4, "head1 j={j}: {} vs {expect1}", out1[4 + j]);
        }
    }

    #[test]
    fn cross_attention_records_row_per_generation_step() {
        let dec_heads = 2usize;
        let dh = 4usize;
        let t_enc = 3usize;
        let k: Vec<f32> = (0..dec_heads * t_enc * dh)
            .map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.4)
            .collect();
        let v: Vec<f32> = (0..dec_heads * t_enc * dh)
            .map(|i| ((i * 5) % 11) as f32 * 0.2 - 0.5)
            .collect();
        let q: Vec<f32> = (0..dec_heads * dh)
            .map(|i| ((i * 3) % 7) as f32 * 0.3 - 0.6)
            .collect();
        let q_norm = vec![1.0f32; dh];
        let (out, weights) = cross_attention(&q, &k, &v, &q_norm, dec_heads, dh, t_enc, 1e-6);
        assert_eq!(out.len(), dec_heads * dh);
        assert_eq!(weights.len(), dec_heads * t_enc);
        for h in 0..dec_heads {
            let s: f32 = weights[h * t_enc..(h + 1) * t_enc].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "head {h} weights sum {s}");
            assert!(weights[h * t_enc..(h + 1) * t_enc].iter().all(|&w| w >= 0.0));
        }
        let mut row = vec![0.0f32; dec_heads * t_enc];
        for _ in 0..2 {
            accumulate_cross_row(&mut row, &weights);
        }
        for h in 0..dec_heads {
            let s: f32 = row[h * t_enc..(h + 1) * t_enc].iter().sum();
            assert!((s - 2.0).abs() < 1e-4, "head {h} row sum {s}");
        }
        for pos in 0..5 {
            assert!(!should_record_cross_row(pos));
        }
        assert!(should_record_cross_row(5));
        assert!(should_record_cross_row(6));
    }

    #[test]
    fn max_tokens_cap_math() {
        assert_eq!(max_gen_tokens(6, 0), 0);
        assert_eq!(max_gen_tokens(6, 448), 448);
        assert_eq!(max_gen_tokens(6, 1000), 506);
    }

    #[test]
    fn nano_fallback_only_for_nano() {
        let nano = test_support::nano_config();
        assert!(CohereAsrCpu::supports_auto_fallback(&nano));
        let mut full = nano.clone();
        full.enc_layers = 48;
        full.enc_dim = 1280;
        full.enc_head_dim = 160;
        full.enc_inter = 3840;
        full.dec_layers = 8;
        full.dec_inter = 3840;
        assert!(!CohereAsrCpu::supports_auto_fallback(&full));
        assert!(!CohereAsrCpu::supports_auto_fallback(&test_support::tiny_config(1)));
    }

    #[test]
    fn chunk_timing_offsets_words_and_accumulates() {
        let mut total = CohereTiming { timestamps_exact: true, ..Default::default() };
        let tm = CohereTiming {
            mel_ms: 1.0,
            enc_ms: 2.0,
            dec_ms: 3.0,
            total_ms: 6.0,
            enc_frames: 5,
            n_tokens: 7,
            timestamps_exact: true,
            words: vec![crate::cohere_asr::WordTimestamp {
                word: "hi".into(),
                start: 1.0,
                end: 1.5,
            }],
            ..Default::default()
        };
        accumulate_chunk_timing(&mut total, tm, 10.0, true);
        assert_eq!(total.words.len(), 1);
        assert!((total.words[0].start - 11.0).abs() < 1e-6);
        assert!((total.words[0].end - 11.5).abs() < 1e-6);
        assert_eq!(total.enc_frames, 5);
        assert_eq!(total.n_tokens, 7);
        assert!((total.total_ms - 6.0).abs() < 1e-6);
        assert!(total.timestamps_exact);
        let tm2 = CohereTiming { timestamps_exact: false, ..Default::default() };
        accumulate_chunk_timing(&mut total, tm2, 20.0, true);
        assert!(!total.timestamps_exact);
    }

    #[test]
    fn decoder_logits_simd_argmax_match_scalar() {
        let (rows, k) = (65usize, 64usize);
        let w: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 43 + 7) % 97) as f32 - 48.0) / 90.0)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 53 + 11) % 71) as f32 - 35.0) / 50.0)
            .collect();
        let (codes, params) = quantize_q4_1_rows(&w, rows, k);
        let mat = PackedMat {
            codes,
            params: bytemuck::cast_slice::<u16, u8>(&params).to_vec(),
            rows,
            k,
            fmt: WeightFmt::Q4_1,
        };
        let mut scalar_logits = vec![0.0f32; rows];
        gemv_scalar(&mat, &x, &mut scalar_logits);
        let path = if SimdPath::resolve(Some("avx2")).is_ok() {
            SimdPath::Avx2
        } else {
            SimdPath::Scalar
        };
        let pool = Pool::new(4).unwrap();
        let mut simd_logits = vec![0.0f32; rows];
        gemv(&mat, &x, &mut simd_logits, path, &pool);
        let max_diff = scalar_logits
            .iter()
            .zip(simd_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "max_diff={max_diff}");
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &val)| {
                    if val > bv {
                        (i, val)
                    } else {
                        (bi, bv)
                    }
                })
                .0
        };
        assert_eq!(argmax(&scalar_logits), argmax(&simd_logits));
    }

    #[test]
    fn encoder_ff_scale_applied_in_full_model_math() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_support::tiny_config(1);
        test_support::write_tiny_encoder(dir.path(), &cfg, false).unwrap();
        let st = Safetensors::open_dir(dir.path()).unwrap();
        let mut cache = Cache::default();
        let mut scratch = Vec::new();
        let enc = Encoder::load(&mut cache, &st, &cfg, WeightFmt::F16, &mut scratch).unwrap();
        let mel_frames = 9usize;
        let mel: Vec<f32> = (0..mel_frames * 128)
            .map(|i| (((i * 17) % 89) as f32 / 89.0 - 0.45) * 0.4)
            .collect();
        let pool = Pool::new(1).unwrap();
        let a = enc.forward(&cfg, &mel, mel_frames, 2, SimdPath::Scalar, &pool).unwrap();
        let mut cfg2 = cfg.clone();
        cfg2.enc_ff_scale = 0.25;
        let b = enc.forward(&cfg2, &mel, mel_frames, 2, SimdPath::Scalar, &pool).unwrap();
        let diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(diff > 1e-5, "ff scale diff={diff}");
    }
}
