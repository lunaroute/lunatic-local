//! Hugging Face safetensors directory importer for NVIDIA `Nemotron-3.5-Decision-8B`
//! (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` and `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`).
//!
//! Streams a local HF directory (`config.json` + optional `decision.json` + `model*.safetensors` +
//! `tokenizer.json`) once into a cached `.gguf` + `.qsc` sidecar pair:
//! - Preserves native `Canonical::Nvfp4` + `<stem>.scale` (`weight_scale_2`) on ModelOpt NVFP4
//!   projections, converts per-tensor `F8_E4M3` (+ scalar `weight_scale`) to `Canonical::Q8` by
//!   default (`--quant native`), and supports on-load `--quant bf16|q8_0|q4_1` re-quantization.
//! - Permutes `q_proj` and `k_proj` rows from HF `Ministral3` half-split `rotate_half` order to
//!   GGUF `mistral3` adjacent-pair RoPE order (losslessly on BF16, FP8, and packed NVFP4 rows).

use crate::nemotron_decision::default_decision_labels;
use crate::safetensors::{Dtype, Safetensors};
use anyhow::{bail, ensure, Context, Result};
use gguf::GgufType;
use half::{bf16, f16};
use quant::Canonical;
use serde_json::Value;
use sha2::{Digest, Sha256};
use sidecar::{Entry, Sidecar, SidecarHeader, MAGIC, VERSION};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// Weight precision applied to 2D trunk projections during HF -> `.qsc` import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronDecisionQuant {
    /// Keep BF16 on BF16 checkpoints, and native NVFP4 (+ FP8 -> Q8_0) on NVFP4 checkpoints.
    Native,
    Bf16,
    Q8_0,
    Q4_1,
}

impl NemotronDecisionQuant {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "native" => Ok(Self::Native),
            "bf16" | "f16" => Ok(Self::Bf16),
            "q8" | "q8_0" => Ok(Self::Q8_0),
            "q4" | "q4_1" => Ok(Self::Q4_1),
            other => bail!("unsupported nemotron-decision quant {other:?}: expected native, bf16, q8_0, or q4_1"),
        }
    }

    pub fn from_env() -> Result<Self> {
        match std::env::var("LUNATIC_NEMOTRON_DECISION_QUANT") {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v),
            _ => Ok(Self::Native),
        }
    }

    pub fn suffix(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_1 => "q4_1",
        }
    }
}

/// Fast header-only summary of a `Nemotron-3.5-Decision` HF directory (for `info`, `proxy`).
#[derive(Debug, Clone)]
pub struct NemotronDecisionHfSummary {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub ctx_len: u32,
    pub vocab_size: u32,
    pub is_nvfp4: bool,
    pub native_trunk_bytes: u64,
    pub bf16_trunk_bytes: u64,
}

impl NemotronDecisionHfSummary {
    pub fn estimated_weight_bytes(&self, quant: NemotronDecisionQuant) -> u64 {
        match quant {
            NemotronDecisionQuant::Native => self.native_trunk_bytes,
            NemotronDecisionQuant::Bf16 => self.bf16_trunk_bytes,
            NemotronDecisionQuant::Q8_0 => self.bf16_trunk_bytes * 34 / 64,
            NemotronDecisionQuant::Q4_1 => self.bf16_trunk_bytes * 20 / 64,
        }
    }
}

/// Cached `.gguf` + `.qsc` pair produced from a `Nemotron-3.5-Decision` HF directory.
#[derive(Debug, Clone)]
pub struct NemotronDecisionHfCache {
    pub gguf_path: PathBuf,
    pub qsc_path: PathBuf,
}

/// Returns `true` when `dir` is a Hugging Face `NemotronForDecision` (`ministral3`, `is_causal=false`)
/// safetensors checkpoint directory.
pub fn is_nemotron_decision_hf_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if !dir.join("config.json").is_file() || !dir.join("tokenizer.json").is_file() {
        return false;
    }
    if list_model_shards(dir).map(|v| v.is_empty()).unwrap_or(true) {
        return false;
    }
    let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    let arch_match = v
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|x| x.as_str() == Some("NemotronForDecision")));
    let ministral_noncausal = v.get("model_type").and_then(Value::as_str) == Some("ministral3")
        && v.get("is_causal").and_then(Value::as_bool) == Some(false)
        && dir.join("decision.json").is_file();
    arch_match || ministral_noncausal
}

fn list_model_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = std::fs::read_to_string(&idx_path)?;
        let v: Value = serde_json::from_str(&raw)?;
        if let Some(wm) = v.get("weight_map").and_then(Value::as_object) {
            let mut names: Vec<String> = wm
                .values()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect();
            names.sort();
            names.dedup();
            let mut paths = Vec::with_capacity(names.len());
            for n in names {
                let p = dir.join(&n);
                ensure!(p.is_file(), "missing shard listed in index: {}", p.display());
                paths.push(p);
            }
            if !paths.is_empty() {
                return Ok(paths);
            }
        }
    }
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|s| s.starts_with("model") && s.ends_with(".safetensors"))
        })
        .collect();
    shards.sort();
    Ok(shards)
}

/// Fast header-only metadata summary (reads `config.json` and shard headers only).
pub fn summarize_nemotron_decision_hf(dir: &Path) -> Result<NemotronDecisionHfSummary> {
    ensure!(is_nemotron_decision_hf_dir(dir), "{}: not a Nemotron-3.5-Decision HF directory", dir.display());
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let req_u32 = |k: &str| -> Result<u32> {
        cfg.get(k)
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .with_context(|| format!("config.json missing {k}"))
    };
    let n_layer = req_u32("num_hidden_layers")?;
    let n_embd = req_u32("hidden_size")?;
    let n_ff = req_u32("intermediate_size")?;
    let n_head = req_u32("num_attention_heads")?;
    let n_kv = req_u32("num_key_value_heads")?;
    let head_dim = cfg.get("head_dim").and_then(Value::as_u64).unwrap_or((n_embd / n_head) as u64) as u32;
    let vocab_size = req_u32("vocab_size")?;
    let max_pos = cfg.get("max_position_embeddings").and_then(Value::as_u64).unwrap_or(262_144);
    let model_max = cfg.get("model_max_length").and_then(Value::as_u64).unwrap_or(131_072);
    let ctx_len = max_pos.min(model_max.max(1)).min(131_072) as u32;

    let is_nvfp4 = cfg.get("quantization_config").is_some();
    let per_layer_elems: u64 = (n_head * head_dim) as u64 * n_embd as u64
        + 2 * (n_kv * head_dim) as u64 * n_embd as u64
        + (n_head * head_dim) as u64 * n_embd as u64
        + 3 * n_ff as u64 * n_embd as u64;
    let bf16_trunk_bytes = per_layer_elems * n_layer as u64 * 2;
    let native_trunk_bytes = if is_nvfp4 {
        let shards = list_model_shards(dir)?;
        let st = Safetensors::open_files(&shards)?;
        let mut bytes = 0u64;
        let tails = [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ];
        for il in 0..n_layer {
            for tail in tails {
                if let Some(info) = st.info(&format!("model.layers.{il}.{tail}")) {
                    if info.shape.len() == 2 {
                        let (r, c) = (info.shape[0] as u64, info.shape[1] as u64);
                        bytes += match info.dtype {
                            Dtype::U8 => r * ((c * 2) / 64) * 36,
                            Dtype::F8E4M3 => r * (c / 32) * 34,
                            _ => r * c * 2,
                        };
                    }
                }
            }
        }
        if bytes > 0 { bytes } else { bf16_trunk_bytes / 3 }
    } else {
        bf16_trunk_bytes
    };

    Ok(NemotronDecisionHfSummary {
        n_layer,
        n_embd,
        n_ff,
        n_head,
        n_kv,
        head_dim,
        ctx_len,
        vocab_size,
        is_nvfp4,
        native_trunk_bytes,
        bf16_trunk_bytes,
    })
}

fn compute_fingerprint(dir: &Path, quant: NemotronDecisionQuant, align: u64) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    h.update(b"lunatic-nemotron-decision-hf-v1:");
    h.update(quant.suffix().as_bytes());
    h.update(align.to_le_bytes());
    for name in ["config.json", "decision.json"] {
        let p = dir.join(name);
        if p.is_file() {
            h.update(name.as_bytes());
            h.update(&std::fs::read(&p)?);
        }
    }
    for sp in list_model_shards(dir)? {
        let meta = std::fs::metadata(&sp)?;
        h.update(sp.file_name().unwrap_or_default().as_encoded_bytes());
        h.update(meta.len().to_le_bytes());
        h.update(meta.mtime().to_le_bytes());
    }
    Ok(h.finalize().into())
}

fn resolve_cache_dir(dir: &Path) -> Result<PathBuf> {
    let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(canon.to_string_lossy().as_bytes());
    let hex = format!("{:x}", hasher.finalize());
    let sub = &hex[..16];

    if let Ok(raw) = std::env::var("LUNATIC_QSC_CACHE_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let out = PathBuf::from(trimmed).join(sub);
            std::fs::create_dir_all(&out)?;
            return Ok(out);
        }
    }
    let probe = dir.join(format!(".lunatic-write-test-{}", std::process::id()));
    if std::fs::OpenOptions::new().write(true).create_new(true).open(&probe).is_ok() {
        let _ = std::fs::remove_file(&probe);
        return Ok(dir.to_path_buf());
    }
    let base = std::env::var("XDG_CACHE_HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|p| PathBuf::from(p).join("lunatic-local/qsc-cache"))
        .unwrap_or_else(|| {
            let uid = std::fs::metadata("/proc/self")
                .or_else(|_| std::fs::metadata(dir))
                .map(|m| m.uid())
                .unwrap_or(0);
            std::env::temp_dir().join(format!("lunatic-qsc-cache-{uid}"))
        });
    let out = base.join(sub);
    std::fs::create_dir_all(&out)?;
    Ok(out)
}

#[inline]
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0 {
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && mant == 7 {
        0.0
    } else {
        let e = (exp as i32) - 7;
        sign * (1.0 + (mant as f32) * 0.125) * (2.0f32).powi(e)
    }
}

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Map GGUF adjacent-pair RoPE row index (`h*hd + 2*k` / `h*hd + 2*k + 1`) to HF `rotate_half`
/// source row index (`h*hd + k` / `h*hd + hd/2 + k`).
fn rope_hf_from_gguf(n_head: usize, hd: usize) -> Vec<usize> {
    let half = hd / 2;
    let mut map = Vec::with_capacity(n_head * hd);
    for h in 0..n_head {
        let base = h * hd;
        for k in 0..half {
            map.push(base + k);
            map.push(base + half + k);
        }
    }
    map
}

#[inline]
fn pack_modelopt_nvfp4_row(w_row: &[u8], s_row: &[u8], cols: usize, dst_codes: &mut [u8], dst_params: &mut [u8]) {
    for g in 0..cols / 16 {
        dst_params[g] = s_row[g] & 0x7F;
        let pg = &w_row[g * 8..g * 8 + 8];
        let dst = &mut dst_codes[g * 8..g * 8 + 8];
        for j in 0..8 {
            let sh = (j & 1) * 4;
            let e_lo = (pg[j / 2] >> sh) & 0x0F;
            let e_hi = (pg[4 + j / 2] >> sh) & 0x0F;
            dst[j] = e_lo | (e_hi << 4);
        }
    }
}

fn read_scalar_f32(shards: &Safetensors, name: &str) -> Result<f32> {
    let (v, raw) = shards.raw(name)?;
    ensure!(
        v.dtype == Dtype::F32 && raw.len() == 4 && v.shape.iter().product::<usize>() == 1,
        "{name}: expected scalar F32, got {:?} {:?}",
        v.dtype,
        v.shape
    );
    let val = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    ensure!(val.is_finite() && val > 0.0, "{name}: non-positive or non-finite scale {val}");
    Ok(val)
}

fn read_1d_f32(shards: &Safetensors, name: &str) -> Result<Vec<f32>> {
    let (v, raw) = shards.raw(name)?;
    let ne: usize = v.shape.iter().product();
    let mut out = vec![0.0f32; ne];
    match v.dtype {
        Dtype::F32 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Dtype::Bf16 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            }
        }
        Dtype::F16 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        other => bail!("{name}: unsupported 1D dtype {other:?}"),
    }
    Ok(out)
}

fn read_2d_bf16_bytes(shards: &Safetensors, name: &str) -> Result<(usize, usize, Vec<u8>)> {
    let (v, raw) = shards.raw(name)?;
    ensure!(v.shape.len() == 2, "{name}: expected 2D tensor, got {:?}", v.shape);
    let (rows, cols) = (v.shape[0], v.shape[1]);
    let bytes = match v.dtype {
        Dtype::Bf16 => raw.to_vec(),
        Dtype::F16 => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for c in raw.chunks_exact(2) {
                let x = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                out.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
            }
            out
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for c in raw.chunks_exact(4) {
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
            }
            out
        }
        other => bail!("{name}: unsupported embedding/head dtype {other:?}"),
    };
    Ok((rows, cols, bytes))
}

fn dequant_matrix_to_f32(
    shards: &Safetensors,
    name: &str,
    row_map: Option<&[usize]>,
) -> Result<(usize, usize, Vec<f32>)> {
    let (v, raw) = shards.raw(name)?;
    ensure!(v.shape.len() == 2, "{name}: expected 2D matrix, got {:?}", v.shape);
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    let (rows, cols, src_f32) = match v.dtype {
        Dtype::Bf16 => {
            let (r, c) = (v.shape[0], v.shape[1]);
            let mut out = vec![0.0f32; r * c];
            for (d, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16);
            }
            (r, c, out)
        }
        Dtype::F16 => {
            let (r, c) = (v.shape[0], v.shape[1]);
            let mut out = vec![0.0f32; r * c];
            for (d, ch) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
            }
            (r, c, out)
        }
        Dtype::F32 => {
            let (r, c) = (v.shape[0], v.shape[1]);
            let mut out = vec![0.0f32; r * c];
            for (d, ch) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
            (r, c, out)
        }
        Dtype::F8E4M3 => {
            let (r, c) = (v.shape[0], v.shape[1]);
            let sc = read_scalar_f32(shards, &format!("{stem}.weight_scale"))?;
            let mut out = vec![0.0f32; r * c];
            for (d, &b) in out.iter_mut().zip(raw.iter()) {
                *d = fp8_e4m3_to_f32(b) * sc;
            }
            (r, c, out)
        }
        Dtype::U8 => {
            let (r, c) = (v.shape[0], v.shape[1] * 2);
            let (sv, s_raw) = shards.raw(&format!("{stem}.weight_scale"))?;
            ensure!(sv.dtype == Dtype::F8E4M3 && sv.shape == [r, c / 16], "{stem}.weight_scale shape/dtype mismatch");
            let s2 = read_scalar_f32(shards, &format!("{stem}.weight_scale_2"))?;
            let mut out = vec![0.0f32; r * c];
            for ri in 0..r {
                let w_row = &raw[ri * (c / 2)..(ri + 1) * (c / 2)];
                let s_row = &s_raw[ri * (c / 16)..(ri + 1) * (c / 16)];
                let dst = &mut out[ri * c..(ri + 1) * c];
                for g in 0..c / 16 {
                    let gs = fp8_e4m3_to_f32(s_row[g] & 0x7F) * s2;
                    for j in 0..8 {
                        let byte = w_row[g * 8 + j];
                        dst[g * 16 + j * 2] = E2M1_LUT[(byte & 0x0F) as usize] * gs;
                        dst[g * 16 + j * 2 + 1] = E2M1_LUT[(byte >> 4) as usize] * gs;
                    }
                }
            }
            (r, c, out)
        }
        other => bail!("{name}: unsupported matrix dtype {other:?}"),
    };
    if let Some(rmap) = row_map {
        ensure!(rmap.len() == rows, "{name}: row_map len {} != rows {rows}", rmap.len());
        let mut perm = vec![0.0f32; rows * cols];
        for (dst_r, &src_r) in rmap.iter().enumerate() {
            perm[dst_r * cols..(dst_r + 1) * cols].copy_from_slice(&src_f32[src_r * cols..(src_r + 1) * cols]);
        }
        Ok((rows, cols, perm))
    } else {
        Ok((rows, cols, src_f32))
    }
}

fn quantize_f32_to_sidecar(
    vals: &[f32],
    rows: usize,
    cols: usize,
    target: Canonical,
) -> Result<(Vec<u8>, Vec<u8>)> {
    match target {
        Canonical::Bf16 => {
            let mut codes = Vec::with_capacity(rows * cols * 2);
            for &x in vals {
                codes.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
            }
            Ok((codes, Vec::new()))
        }
        Canonical::Q8 => {
            ensure!(cols % 32 == 0, "Q8_0 width {cols} must be multiple of 32");
            let nb = cols / 32;
            let mut codes = vec![0u8; rows * cols];
            let mut params = vec![0u8; rows * nb * 2];
            for r in 0..rows {
                for b in 0..nb {
                    let blk = &vals[r * cols + b * 32..][..32];
                    let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    let d = amax / 127.0;
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    let pb = f16::from_f32(d).to_bits().to_le_bytes();
                    let poff = (r * nb + b) * 2;
                    params[poff] = pb[0];
                    params[poff + 1] = pb[1];
                    let dst = &mut codes[r * cols + b * 32..][..32];
                    for (j, &x) in blk.iter().enumerate() {
                        dst[j] = (x * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                    }
                }
            }
            Ok((codes, params))
        }
        Canonical::Q4_1 => {
            ensure!(cols % 32 == 0, "Q4_1 width {cols} must be multiple of 32");
            let nb = cols / 32;
            let mut codes = vec![0u8; rows * nb * 16];
            let mut params = vec![0u8; rows * nb * 4];
            for r in 0..rows {
                for b in 0..nb {
                    let blk = &vals[r * cols + b * 32..][..32];
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for &x in blk {
                        mn = mn.min(x);
                        mx = mx.max(x);
                    }
                    let d = (mx - mn) / 15.0;
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    let db = f16::from_f32(d).to_bits().to_le_bytes();
                    let mb = f16::from_f32(mn).to_bits().to_le_bytes();
                    let poff = (r * nb + b) * 4;
                    params[poff..poff + 2].copy_from_slice(&db);
                    params[poff + 2..poff + 4].copy_from_slice(&mb);
                    let dst = &mut codes[(r * nb + b) * 16..][..16];
                    for j in 0..16 {
                        let q0 = ((blk[j] - mn) * inv).round().clamp(0.0, 15.0) as u8;
                        let q1 = ((blk[j + 16] - mn) * inv).round().clamp(0.0, 15.0) as u8;
                        dst[j] = q0 | (q1 << 4);
                    }
                }
            }
            Ok((codes, params))
        }
        other => bail!("unsupported target sidecar format {other:?}"),
    }
}

struct GgufWriter {
    kv: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, Vec<u64>, GgufType, Vec<u8>)>,
}

impl GgufWriter {
    fn new() -> Self {
        Self { kv: Vec::new(), tensors: Vec::new() }
    }
    fn kv_str(&mut self, k: &str, v: &str) {
        let mut b = Vec::with_capacity(8 + v.len());
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        b.extend_from_slice(v.as_bytes());
        self.kv.push((k.into(), 8, b));
    }
    fn kv_u32(&mut self, k: &str, v: u32) {
        self.kv.push((k.into(), 4, v.to_le_bytes().to_vec()));
    }
    fn kv_f32(&mut self, k: &str, v: f32) {
        self.kv.push((k.into(), 6, v.to_le_bytes().to_vec()));
    }
    fn kv_bool(&mut self, k: &str, v: bool) {
        self.kv.push((k.into(), 7, vec![u8::from(v)]));
    }
    fn kv_str_array(&mut self, k: &str, vals: &[String]) {
        let mut b = Vec::new();
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        self.kv.push((k.into(), 9, b));
    }
    fn add_tensor(&mut self, name: String, dims: Vec<u64>, ty: GgufType, data: Vec<u8>) {
        self.tensors.push((name, dims, ty, data));
    }
    fn write_atomic(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension(format!("gguf.tmp.{}", std::process::id()));
        let mut f = File::create(&tmp)?;
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, ty, val) in &self.kv {
            hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
            hdr.extend_from_slice(k.as_bytes());
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(val);
        }
        let mut cur_off = 0u64;
        for (name, dims, ty, bytes) in &self.tensors {
            cur_off = cur_off.next_multiple_of(32);
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            let ty_id: u32 = match *ty {
                GgufType::F32 => 0,
                GgufType::F16 => 1,
                GgufType::Bf16 => 30,
                other => bail!("unsupported GGUF wire type {other:?}"),
            };
            hdr.extend_from_slice(&ty_id.to_le_bytes());
            hdr.extend_from_slice(&cur_off.to_le_bytes());
            cur_off += bytes.len() as u64;
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        f.write_all(&hdr)?;
        let mut written = 0u64;
        for (_, _, _, bytes) in &self.tensors {
            let pad = (written.next_multiple_of(32) - written) as usize;
            if pad > 0 {
                f.write_all(&vec![0u8; pad])?;
                written += pad as u64;
            }
            f.write_all(bytes)?;
            written += bytes.len() as u64;
        }
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Ensure the cached `.gguf` + `.qsc` sidecar pair exists for `dir` and matches its fingerprint.
pub fn ensure_nemotron_decision_hf_cache(
    dir: &Path,
    quant: NemotronDecisionQuant,
    page_align: usize,
) -> Result<NemotronDecisionHfCache> {
    ensure!(is_nemotron_decision_hf_dir(dir), "{}: not a Nemotron-3.5-Decision HF directory", dir.display());
    let align = (page_align as u64).max(4096);
    let fp = compute_fingerprint(dir, quant, align)?;
    let cache_dir = resolve_cache_dir(dir)?;
    let stem = format!(".lunatic-nemotron-decision-v1-{}", quant.suffix());
    let gguf_path = cache_dir.join(format!("{stem}.gguf"));
    let qsc_path = cache_dir.join(format!("{stem}.qsc"));

    if gguf_path.is_file() && qsc_path.is_file() {
        if let Ok(sc) = Sidecar::open(&qsc_path) {
            if sc.header().src_sha256 == fp && sc.header().align >= align {
                return Ok(NemotronDecisionHfCache { gguf_path, qsc_path });
            }
        }
    }

    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let dec: Value = if dir.join("decision.json").is_file() {
        serde_json::from_str(&std::fs::read_to_string(dir.join("decision.json"))?)?
    } else {
        Value::Object(Default::default())
    };

    let req_u32 = |k: &str| -> Result<u32> {
        cfg.get(k)
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .with_context(|| format!("config.json missing {k}"))
    };
    let n_layer = req_u32("num_hidden_layers")?;
    let n_embd = req_u32("hidden_size")?;
    let n_ff = req_u32("intermediate_size")?;
    let n_head = req_u32("num_attention_heads")?;
    let n_kv = req_u32("num_key_value_heads")?;
    let head_dim = cfg.get("head_dim").and_then(Value::as_u64).unwrap_or((n_embd / n_head) as u64) as u32;
    let vocab_size = req_u32("vocab_size")?;
    let rms_eps = cfg.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32;
    let max_pos = cfg.get("max_position_embeddings").and_then(Value::as_u64).unwrap_or(262_144);
    let model_max = cfg.get("model_max_length").and_then(Value::as_u64).unwrap_or(131_072);
    let ctx_len = max_pos.min(model_max.max(1)).min(131_072) as u32;

    let rp = cfg.get("rope_parameters").unwrap_or(&Value::Null);
    let rope_type = rp.get("rope_type").and_then(Value::as_str).unwrap_or("");
    let rope_base = rp
        .get("rope_theta")
        .or_else(|| cfg.get("rope_theta"))
        .and_then(Value::as_f64)
        .unwrap_or(5_000_000.0) as f32;
    let rope_factor = rp.get("factor").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let rope_orig_ctx = rp.get("original_max_position_embeddings").and_then(Value::as_u64).unwrap_or(16_384) as u32;
    let yarn_beta_fast = rp.get("beta_fast").and_then(Value::as_f64).unwrap_or(32.0) as f32;
    let yarn_beta_slow = rp.get("beta_slow").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let yarn_log_mul = rp.get("mscale_all_dim").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let attn_temp_scale = rp.get("llama_4_scaling_beta").and_then(Value::as_f64).unwrap_or(0.0) as f32;

    let readout_token_id = dec
        .get("readout_token_id")
        .or_else(|| cfg.get("mask_token_id"))
        .and_then(Value::as_u64)
        .unwrap_or(100) as u32;
    let state_end_token_id = dec
        .get("state_end_token_id")
        .or_else(|| cfg.get("state_end_token_id"))
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let labels: Vec<String> = dec
        .pointer("/labels/choice")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(default_decision_labels);
    let temp_choice = dec.pointer("/temperature/choice").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let temp_score = dec.pointer("/temperature/score").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let temp_noul = dec.pointer("/temperature/noul").and_then(Value::as_f64).unwrap_or(1.0) as f32;

    let shard_files = list_model_shards(dir)?;
    let shards = Safetensors::open_files(&shard_files)?;

    let mut gw = GgufWriter::new();
    let model_name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("Nemotron-3.5-Decision-8B");
    gw.kv_str("general.architecture", "mistral3");
    gw.kv_str("general.name", model_name);
    gw.kv_str("mistral3.decision.type", "nvidia-nemotron-decision");
    gw.kv_bool("mistral3.attention.causal", false);
    gw.kv_u32("mistral3.block_count", n_layer);
    gw.kv_u32("mistral3.embedding_length", n_embd);
    gw.kv_u32("mistral3.feed_forward_length", n_ff);
    gw.kv_u32("mistral3.attention.head_count", n_head);
    gw.kv_u32("mistral3.attention.head_count_kv", n_kv);
    gw.kv_u32("mistral3.attention.key_length", head_dim);
    gw.kv_u32("mistral3.attention.value_length", head_dim);
    gw.kv_u32("mistral3.vocab_size", vocab_size);
    gw.kv_u32("mistral3.context_length", ctx_len);
    gw.kv_f32("mistral3.attention.layer_norm_rms_epsilon", rms_eps);
    gw.kv_u32("mistral3.rope.dimension_count", head_dim);
    gw.kv_f32("mistral3.rope.freq_base", rope_base);
    if rope_type == "yarn" {
        gw.kv_str("mistral3.rope.scaling.type", "yarn");
    }
    gw.kv_f32("mistral3.rope.scaling.factor", rope_factor);
    gw.kv_u32("mistral3.rope.scaling.original_context_length", rope_orig_ctx);
    gw.kv_f32("mistral3.rope.scaling.yarn_beta_fast", yarn_beta_fast);
    gw.kv_f32("mistral3.rope.scaling.yarn_beta_slow", yarn_beta_slow);
    gw.kv_f32("mistral3.rope.scaling.yarn_log_multiplier", yarn_log_mul);
    gw.kv_f32("mistral3.attention.temperature_scale", attn_temp_scale);
    gw.kv_u32("tokenizer.ggml.mask_token_id", readout_token_id);
    if let Some(se) = state_end_token_id {
        gw.kv_u32("mistral3.decision.state_end_token_id", se);
    }
    gw.kv_str_array("mistral3.decision.labels", &labels);
    gw.kv_f32("mistral3.decision.temperature.choice", temp_choice);
    gw.kv_f32("mistral3.decision.temperature.score", temp_score);
    gw.kv_f32("mistral3.decision.temperature.noul", temp_noul);

    // Token embeddings, optional untied lm_head, and final output_norm
    let (ev, ec, emb_bytes) = read_2d_bf16_bytes(&shards, "model.embed_tokens.weight")?;
    gw.add_tensor("token_embd.weight".into(), vec![ec as u64, ev as u64], GgufType::Bf16, emb_bytes);
    if shards.contains("lm_head.weight") {
        let (ov, oc, out_bytes) = read_2d_bf16_bytes(&shards, "lm_head.weight")?;
        gw.add_tensor("output.weight".into(), vec![oc as u64, ov as u64], GgufType::Bf16, out_bytes);
    }
    let out_norm = read_1d_f32(&shards, "model.norm.weight")?;
    gw.add_tensor("output_norm.weight".into(), vec![out_norm.len() as u64], GgufType::F32, bytemuck::cast_slice(&out_norm).to_vec());

    // Plan 2D trunk entries in `.qsc` sidecar (and scalar NVFP4 `.scale` into `.gguf`)
    let q_rope_map = rope_hf_from_gguf(n_head as usize, head_dim as usize);
    let k_rope_map = rope_hf_from_gguf(n_kv as usize, head_dim as usize);

    struct MatPlan {
        hf_name: String,
        gg_name: String,
        canon: Canonical,
        dims: Vec<u64>,
        rope_kind: u8, // 0=none, 1=q, 2=k
        native_nvfp4: bool,
    }
    let mut plans: Vec<MatPlan> = Vec::with_capacity(n_layer as usize * 7);

    for il in 0..n_layer {
        let an = read_1d_f32(&shards, &format!("model.layers.{il}.input_layernorm.weight"))?;
        gw.add_tensor(format!("blk.{il}.attn_norm.weight"), vec![an.len() as u64], GgufType::F32, bytemuck::cast_slice(&an).to_vec());
        let fnw = read_1d_f32(&shards, &format!("model.layers.{il}.post_attention_layernorm.weight"))?;
        gw.add_tensor(format!("blk.{il}.ffn_norm.weight"), vec![fnw.len() as u64], GgufType::F32, bytemuck::cast_slice(&fnw).to_vec());

        let projs: [(&str, &str, u8); 7] = [
            ("self_attn.q_proj.weight", "attn_q.weight", 1),
            ("self_attn.k_proj.weight", "attn_k.weight", 2),
            ("self_attn.v_proj.weight", "attn_v.weight", 0),
            ("self_attn.o_proj.weight", "attn_output.weight", 0),
            ("mlp.gate_proj.weight", "ffn_gate.weight", 0),
            ("mlp.up_proj.weight", "ffn_up.weight", 0),
            ("mlp.down_proj.weight", "ffn_down.weight", 0),
        ];

        for (hf_tail, gg_tail, rope_kind) in projs {
            let hf_name = format!("model.layers.{il}.{hf_tail}");
            let gg_name = format!("blk.{il}.{gg_tail}");
            let (v, _) = shards.raw(&hf_name)?;
            ensure!(v.shape.len() == 2, "{hf_name}: expected 2D weight, got {:?}", v.shape);
            let native_nvfp4 = quant == NemotronDecisionQuant::Native && v.dtype == Dtype::U8;
            let (rows, cols, canon) = if native_nvfp4 {
                let (r, c) = (v.shape[0], v.shape[1] * 2);
                ensure!(c % 64 == 0, "{hf_name}: NVFP4 width {c} not divisible by 64");
                let stem = hf_name.strip_suffix(".weight").unwrap_or(&hf_name);
                let s2 = read_scalar_f32(&shards, &format!("{stem}.weight_scale_2"))?;
                let gg_stem = gg_name.strip_suffix(".weight").unwrap_or(&gg_name);
                gw.add_tensor(format!("{gg_stem}.scale"), vec![1], GgufType::F32, s2.to_le_bytes().to_vec());
                (r, c, Canonical::Nvfp4)
            } else {
                let (r, c) = if v.dtype == Dtype::U8 { (v.shape[0], v.shape[1] * 2) } else { (v.shape[0], v.shape[1]) };
                let target = match quant {
                    NemotronDecisionQuant::Native => match v.dtype {
                        Dtype::F8E4M3 => Canonical::Q8,
                        _ => Canonical::Bf16,
                    },
                    NemotronDecisionQuant::Bf16 => Canonical::Bf16,
                    NemotronDecisionQuant::Q8_0 => Canonical::Q8,
                    NemotronDecisionQuant::Q4_1 => Canonical::Q4_1,
                };
                (r, c, target)
            };
            plans.push(MatPlan {
                hf_name,
                gg_name,
                canon,
                dims: vec![cols as u64, rows as u64],
                rope_kind,
                native_nvfp4,
            });
        }
    }

    // Stream `.qsc` one matrix at a time directly to its aligned offsets.
    let mut hdr = SidecarHeader {
        magic: MAGIC,
        version: VERSION,
        align,
        data_start: 0,
        src_size: 0,
        src_mtime_ns: 0,
        src_inode: 0,
        src_sha256: fp,
        hparams_fp: fp,
        tensors: plans
            .iter()
            .map(|p| Entry::new(p.gg_name.clone(), p.canon, p.dims.clone()))
            .collect(),
        bundles: Vec::new(),
    };
    let data_start = (hdr.to_bytes().len() as u64).next_multiple_of(align);
    hdr.data_start = data_start;
    let mut cursor = data_start;
    for entry in hdr.tensors.iter_mut() {
        cursor = cursor.next_multiple_of(align);
        entry.codes_off = cursor;
        cursor += entry.codes_len;
    }
    for entry in hdr.tensors.iter_mut() {
        if entry.params_len > 0 {
            cursor = cursor.next_multiple_of(align);
            entry.params_off = cursor;
            cursor += entry.params_len;
        }
    }
    let total_len = cursor.next_multiple_of(align);
    let hdr_bytes = hdr.to_bytes();

    let qsc_tmp = qsc_path.with_extension(format!("qsc.tmp.{}", std::process::id()));
    let sf = File::create(&qsc_tmp)?;
    sf.set_len(total_len)?;
    use std::os::unix::fs::FileExt;
    sf.write_all_at(&hdr_bytes, 0)?;

    for (entry, plan) in hdr.tensors.iter().zip(plans.iter()) {
        let rmap: Option<&[usize]> = match plan.rope_kind {
            1 => Some(&q_rope_map),
            2 => Some(&k_rope_map),
            _ => None,
        };
        let (codes, params) = if plan.native_nvfp4 {
            let (v, raw) = shards.raw(&plan.hf_name)?;
            let (r, c) = (v.shape[0], v.shape[1] * 2);
            let stem = plan.hf_name.strip_suffix(".weight").unwrap_or(&plan.hf_name);
            let (sv, s_raw) = shards.raw(&format!("{stem}.weight_scale"))?;
            ensure!(sv.dtype == Dtype::F8E4M3 && sv.shape == [r, c / 16], "{stem}.weight_scale mismatch");
            if let Some(m) = rmap {
                ensure!(m.len() == r, "{}: row_map len {} != rows {r}", plan.hf_name, m.len());
            }
            let bpr = c / 64;
            let mut codes = vec![0u8; r * bpr * 32];
            let mut params = vec![0u8; r * bpr * 4];
            for dst_r in 0..r {
                let src_r = rmap.map_or(dst_r, |m| m[dst_r]);
                let w_row = &raw[src_r * (c / 2)..(src_r + 1) * (c / 2)];
                let s_row = &s_raw[src_r * (c / 16)..(src_r + 1) * (c / 16)];
                pack_modelopt_nvfp4_row(
                    w_row,
                    s_row,
                    c,
                    &mut codes[dst_r * bpr * 32..(dst_r + 1) * bpr * 32],
                    &mut params[dst_r * bpr * 4..(dst_r + 1) * bpr * 4],
                );
            }
            (codes, params)
        } else {
            let (r, c, vals) = dequant_matrix_to_f32(&shards, &plan.hf_name, rmap)?;
            quantize_f32_to_sidecar(&vals, r, c, plan.canon)?
        };
        ensure!(codes.len() as u64 == entry.codes_len, "codes len mismatch for {}", plan.gg_name);
        ensure!(params.len() as u64 == entry.params_len, "params len mismatch for {}", plan.gg_name);
        sf.write_all_at(&codes, entry.codes_off)?;
        if !params.is_empty() {
            sf.write_all_at(&params, entry.params_off)?;
        }
    }
    sf.sync_all()?;
    drop(sf);

    gw.write_atomic(&gguf_path)?;
    std::fs::rename(&qsc_tmp, &qsc_path)?;

    Ok(NemotronDecisionHfCache { gguf_path, qsc_path })
}
