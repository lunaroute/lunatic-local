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
        enc_inter: 48,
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
        dec_inter: 48,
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
