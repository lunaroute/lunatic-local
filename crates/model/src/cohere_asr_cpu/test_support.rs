//! Test-only helpers for tiny synthetic Cohere checkpoints.

use anyhow::{Context, Result};
use serde_json::json;
use std::path::Path;

use crate::cohere_asr::CohereAsrConfig;

pub(crate) fn write_safetensors(
    dir: &Path,
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        for &v in *values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            (*name).to_string(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), out).context("write test safetensors")?;
    Ok(())
}

pub(crate) fn tiny_config(layers: usize) -> CohereAsrConfig {
    CohereAsrConfig {
        enc_layers: layers.max(1),
        enc_dim: 32,
        enc_heads: 2,
        enc_head_dim: 16,
        enc_inter: 64,
        enc_conv_kernel: 9,
        enc_ff_scale: 0.5,
        enc_rms_eps: 2.44140625e-10,
        enc_rope_theta: 10_000.0,
        enc_sub_channels: 256,
        enc_sub_factor: 8,
        num_mel_bins: 128,
        dec_layers: layers.max(1),
        dec_dim: 32,
        dec_heads: 2,
        dec_kv_heads: 1,
        dec_head_dim: 16,
        dec_inter: 64,
        dec_rms_eps: 2.44140625e-10,
        dec_rope_theta: 10_000.0,
        dec_max_pos: 512,
        vocab_size: 32,
        eos_token_id: 3,
        bos_token_id: 4,
        decoder_start_token_id: 13_764,
    }
}

#[allow(dead_code)]
pub(crate) fn write_tiny_tokenizer(dir: &Path, vocab: usize) -> Result<()> {
    let specials = [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|verbatim|>",
        "<|clean|>",
        "<|unklang|>",
        "<|en|>",
    ];
    let mut map = serde_json::Map::new();
    let mut added = Vec::new();
    for (i, piece) in specials.iter().enumerate() {
        map.insert((*piece).to_string(), json!(i));
        added.push(json!({"id": i, "content": piece, "special": true}));
    }
    let mut i = specials.len();
    while i < vocab {
        let piece = format!("▁w{i}");
        map.insert(piece, json!(i));
        i += 1;
    }
    let tok = json!({
        "model": {"vocab": map},
        "added_tokens": added,
    });
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    Ok(())
}

fn det(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = ((i * 37 + seed * 101 + 13) % 97) as f32 / 97.0 - 0.5;
            v * scale
        })
        .collect()
}

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

#[allow(dead_code)]
pub(crate) fn write_tiny_encoder(dir: &Path, cfg: &CohereAsrConfig, zero_layers: bool) -> Result<()> {
    let d = cfg.enc_dim;
    let dh = cfg.enc_head_dim;
    let inter = cfg.enc_inter;
    let layers = cfg.enc_layers;
    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    macro_rules! push {
        ($name:expr, $shape:expr, $data:expr) => {
            owned.push(($name, $shape, $data));
        };
    }
    let zero = |n: usize| vec![0.0f32; n];
    // Subsampler
    let c0w = if zero_layers { zero(256 * 9) } else { det(256 * 9, 1, 0.05) };
    let c0b = if zero_layers { {
        let mut v = zero(256);
        v[0] = 1.0;
        v
    } } else { det(256, 2, 0.05) };
    push!("encoder.pre_encode.conv.0.weight".into(), vec![256, 9], c0w);
    push!("encoder.pre_encode.conv.0.bias".into(), vec![256], c0b);
    for (name, seed) in [
        ("encoder.pre_encode.conv.2.weight", 3usize),
        ("encoder.pre_encode.conv.5.weight", 6usize),
    ] {
        let w = if zero_layers { zero(256 * 9) } else { det(256 * 9, seed, 0.05) };
        push!(name.into(), vec![256, 9], w);
        let b = zero(256);
        let bname = name.replace(".weight", ".bias");
        push!(bname, vec![256], b);
    }
    for (name, seed) in [
        ("encoder.pre_encode.conv.3.weight", 4usize),
        ("encoder.pre_encode.conv.6.weight", 7usize),
    ] {
        let w = if zero_layers { zero(256 * 256) } else { det(256 * 256, seed, 0.03) };
        push!(name.into(), vec![256, 256], w);
        let b = zero(256);
        push!(name.replace(".weight", ".bias"), vec![256], b);
    }
    let out_k = 256 * 16;
    let out_w = if zero_layers { zero(d * out_k) } else { det(d * out_k, 8, 0.01) };
    let out_b = if zero_layers { {
        let mut v = zero(d);
        v[0] = 1.0;
        v
    } } else { det(d, 9, 0.02) };
    push!("encoder.pre_encode.out.weight".into(), vec![d, out_k], out_w);
    push!("encoder.pre_encode.out.bias".into(), vec![d], out_b);

    for l in 0..layers {
        let p = format!("encoder.layers.{l}");
        macro_rules! add_w {
            ($suffix:expr, $shape:expr, $seed:expr, $scale:expr) => {{
                let shape: Vec<usize> = $shape;
                let n: usize = shape.iter().product();
                let data = if zero_layers { zero(n) } else { det(n, $seed + l * 31, $scale) };
                push!(format!("{p}.{}", $suffix), shape, data);
            }};
        }
        macro_rules! add_b {
            ($suffix:expr, $n:expr, $seed:expr, $scale:expr) => {{
                let n: usize = $n;
                let data = if zero_layers { zero(n) } else { det(n, $seed + l * 37, $scale) };
                push!(format!("{p}.{}", $suffix), vec![n], data);
            }};
        }
        macro_rules! add_norm {
            ($suffix:expr, $n:expr) => {{
                let n: usize = $n;
                push!(format!("{p}.{}", $suffix), vec![n], ones(n));
            }};
        }
        add_norm!("norm_feed_forward1.weight", d);
        add_w!("feed_forward1.gate_proj.weight", vec![inter, d], 10, 0.05);
        add_b!("feed_forward1.gate_proj.bias", inter, 11, 0.03);
        add_w!("feed_forward1.up_proj.weight", vec![inter, d], 12, 0.05);
        add_b!("feed_forward1.up_proj.bias", inter, 13, 0.03);
        add_w!("feed_forward1.down_proj.weight", vec![d, inter], 14, 0.05);
        add_b!("feed_forward1.down_proj.bias", d, 15, 0.03);

        add_norm!("norm_self_att.weight", d);
        add_w!("self_attn.linear_q.weight", vec![d, d], 16, 0.05);
        add_w!("self_attn.linear_k.weight", vec![d, d], 17, 0.05);
        add_w!("self_attn.linear_v.weight", vec![d, d], 18, 0.05);
        push!(format!("{p}.self_attn.q_norm.weight"), vec![dh], ones(dh));
        push!(format!("{p}.self_attn.k_norm.weight"), vec![dh], ones(dh));
        add_w!("self_attn.linear_out.weight", vec![d, d], 19, 0.05);
        add_b!("self_attn.linear_out.bias", d, 20, 0.03);

        add_norm!("norm_conv.weight", d);
        add_w!("conv.pointwise_conv1.weight", vec![2 * d, d], 21, 0.05);
        add_b!("conv.pointwise_conv1.bias", 2 * d, 22, 0.03);
        add_w!("conv.depthwise_conv.weight", vec![d, 9], 23, 0.05);
        add_b!("conv.depthwise_conv.bias", d, 24, 0.03);
        push!(format!("{p}.conv.batch_norm.weight"), vec![d], ones(d));
        push!(format!("{p}.conv.batch_norm.bias"), vec![d], zero(d));
        push!(format!("{p}.conv.batch_norm.running_mean"), vec![d], zero(d));
        push!(format!("{p}.conv.batch_norm.running_var"), vec![d], ones(d));
        add_w!("conv.pointwise_conv2.weight", vec![d, d], 25, 0.05);
        add_b!("conv.pointwise_conv2.bias", d, 26, 0.03);

        add_norm!("norm_feed_forward2.weight", d);
        add_w!("feed_forward2.gate_proj.weight", vec![inter, d], 27, 0.05);
        add_b!("feed_forward2.gate_proj.bias", inter, 28, 0.03);
        add_w!("feed_forward2.up_proj.weight", vec![inter, d], 29, 0.05);
        add_b!("feed_forward2.up_proj.bias", inter, 30, 0.03);
        add_w!("feed_forward2.down_proj.weight", vec![d, inter], 31, 0.05);
        add_b!("feed_forward2.down_proj.bias", d, 32, 0.03);
    }
    push!("encoder.final_norm.weight".into(), vec![d], ones(d));
    let bridge = if zero_layers {
        let mut v = zero(cfg.dec_dim * d);
        v[0] = 1.0;
        v
    } else {
        det(cfg.dec_dim * d, 33, 0.05)
    };
    push!("transf_decoder._decoder.encoder_bridge.weight".into(), vec![cfg.dec_dim, d], bridge);

    let refs: Vec<(&str, &[usize], &[f32])> = owned
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
        .collect();
    write_safetensors(dir, &refs)
}

#[allow(dead_code)]
pub(crate) fn nano_config() -> CohereAsrConfig {
    CohereAsrConfig {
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
    }
}
