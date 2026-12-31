//! Hugging Face safetensors directory importer for Perplexity `pplx-decider-v4`
//! (`pplx-decider-v1.3` 27B & `pplx-decider-flash-v1.3` 5B).
//!
//! Converts a local HF directory (`config.json` + `decision_config.json` +
//! `joint_config.json` + `readout.safetensors` + `model*.safetensors` + `tokenizer.json`)
//! once into a compact cached `.gguf` + `.qsc` sidecar pair (with optional on-load
//! `bf16` / `q8_0` / `q4_1` quantization) plus an optional sibling `.mmproj.gguf`
//! extracted from `visual.*` / `model.visual.*` tensors.

use crate::pplx_decider::{
    PPLX_DEFAULT_MARKER, PPLX_DEFAULT_MAX_PIXELS, PPLX_DEFAULT_MIN_PIXELS, PPLX_DEFAULT_SEPARATOR,
};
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

/// Weight quantization applied to 2D trunk projections during HF -> `.qsc` import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PplxDeciderQuant {
    Bf16,
    Q8_0,
    Q4_1,
}

impl PplxDeciderQuant {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "native" | "bf16" | "f16" => Ok(Self::Bf16),
            "q8" | "q8_0" => Ok(Self::Q8_0),
            "q4" | "q4_1" => Ok(Self::Q4_1),
            other => bail!("unsupported pplx-decider quant {other:?}: expected bf16, q8_0, or q4_1"),
        }
    }

    pub fn from_env() -> Result<Self> {
        match std::env::var("LUNATIC_PPLX_QUANT") {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v),
            _ => Ok(Self::Bf16),
        }
    }

    pub fn suffix(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_1 => "q4_1",
        }
    }

    pub fn canonical(self) -> Canonical {
        match self {
            Self::Bf16 => Canonical::Bf16,
            Self::Q8_0 => Canonical::Q8,
            Self::Q4_1 => Canonical::Q4_1,
        }
    }
}

/// Fast header-only summary of a `pplx-decider-v4` HF directory (for `info`, `probe`, `proxy`).
#[derive(Debug, Clone)]
pub struct PplxDeciderHfSummary {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub ctx_len: u32,
    pub vocab_size: u32,
    pub n_codes: usize,
    pub temperature: f32,
    pub has_vision: bool,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub trunk_bytes_bf16: u64,
    pub vision_bytes_bf16: u64,
}

impl PplxDeciderHfSummary {
    /// Approximate GPU weight bytes for the requested quantization.
    pub fn estimated_weight_bytes(&self, quant: PplxDeciderQuant) -> u64 {
        match quant {
            PplxDeciderQuant::Bf16 => self.trunk_bytes_bf16,
            // Q8_0: 34 B per 32 elems vs 64 B BF16 (~53.1%)
            PplxDeciderQuant::Q8_0 => self.trunk_bytes_bf16 * 34 / 64,
            // Q4_1: 20 B per 32 elems vs 64 B BF16 (~31.25%)
            PplxDeciderQuant::Q4_1 => self.trunk_bytes_bf16 * 20 / 64,
        }
    }
}

/// Paths to the materialized cache artifacts for a `pplx-decider-v4` HF directory.
#[derive(Debug, Clone)]
pub struct PplxDeciderHfCache {
    pub gguf_path: PathBuf,
    pub qsc_path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
}

/// Returns `true` when `dir` is a Perplexity `pplx-decider-v4` HF safetensors directory.
pub fn is_pplx_decider_v4_hf_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    for name in ["config.json", "decision_config.json", "joint_config.json", "readout.safetensors"] {
        if !dir.join(name).is_file() {
            return false;
        }
    }
    let Ok(jraw) = std::fs::read_to_string(dir.join("joint_config.json")) else {
        return false;
    };
    let Ok(joint) = serde_json::from_str::<Value>(&jraw) else {
        return false;
    };
    if joint.get("version").and_then(Value::as_u64) != Some(4)
        || joint.get("template").and_then(Value::as_str) != Some("joint-chunked-readout-v1")
    {
        return false;
    }
    let Ok(craw) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(cfg) = serde_json::from_str::<Value>(&craw) else {
        return false;
    };
    cfg.get("model_type").and_then(Value::as_str) == Some("qwen3_5")
}

/// Fast header-only inspection of a `pplx-decider-v4` HF directory (never reads tensor payloads).
pub fn inspect_pplx_decider_v4_hf_dir(dir: &Path) -> Result<PplxDeciderHfSummary> {
    ensure!(is_pplx_decider_v4_hf_dir(dir), "{}: not a pplx-decider-v4 HF directory", dir.display());
    let cfg: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("config.json")).context("read config.json")?,
    )
    .context("parse config.json")?;
    let dec: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("decision_config.json")).context("read decision_config.json")?,
    )
    .context("parse decision_config.json")?;
    let tc = cfg.get("text_config").unwrap_or(&cfg);
    let req_u32 = |v: &Value, k: &str| -> Result<u32> {
        v.get(k)
            .and_then(Value::as_u64)
            .map(|x| x as u32)
            .with_context(|| format!("missing text_config.{k}"))
    };
    let n_layer = req_u32(tc, "num_hidden_layers")?;
    let n_embd = req_u32(tc, "hidden_size")?;
    let n_ff = req_u32(tc, "intermediate_size")?;
    let n_head = req_u32(tc, "num_attention_heads")?;
    let n_kv = req_u32(tc, "num_key_value_heads")?;
    let head_dim = req_u32(tc, "head_dim")?;
    let ctx_len = tc.get("max_position_embeddings").and_then(Value::as_u64).unwrap_or(262_144) as u32;
    let vocab_size = req_u32(tc, "vocab_size")?;
    let temperature = dec.get("temperature").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let max_pixels = dec.get("max_pixels").and_then(Value::as_u64).unwrap_or(PPLX_DEFAULT_MAX_PIXELS as u64) as usize;
    let min_pixels = dec.get("min_pixels").and_then(Value::as_u64).unwrap_or(PPLX_DEFAULT_MIN_PIXELS as u64) as usize;
    let n_codes = dec.get("codes").and_then(Value::as_array).map(|a| a.len()).unwrap_or(255);

    let shard_files = list_model_shards(dir)?;
    let (mut trunk_bytes, mut vision_bytes, mut has_vision) = (0u64, 0u64, false);
    for path in &shard_files {
        let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        use std::io::Read;
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_buf = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_buf)?;
        let hdr: Value = serde_json::from_slice(&hdr_buf)?;
        if let Some(map) = hdr.as_object() {
            for (name, v) in map {
                if name == "__metadata__" {
                    continue;
                }
                let nbytes = v
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .and_then(|a| Some(a.get(1)?.as_u64()? - a.first()?.as_u64()?))
                    .unwrap_or(0);
                if name.starts_with("visual.") || name.starts_with("model.visual.") {
                    has_vision = true;
                    vision_bytes += nbytes;
                } else {
                    trunk_bytes += nbytes;
                }
            }
        }
    }

    Ok(PplxDeciderHfSummary {
        n_layer,
        n_embd,
        n_ff,
        n_head,
        n_kv,
        head_dim,
        ctx_len,
        vocab_size,
        n_codes,
        temperature,
        has_vision: has_vision && cfg.get("vision_config").is_some(),
        min_pixels,
        max_pixels,
        trunk_bytes_bf16: trunk_bytes,
        vision_bytes_bf16: vision_bytes,
    })
}

fn list_model_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read {}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            name.ends_with(".safetensors") && name != "readout.safetensors"
        })
        .collect();
    files.sort();
    ensure!(!files.is_empty(), "{}: no model *.safetensors shards found", dir.display());
    Ok(files)
}

fn sha256_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

fn tmp_sibling(path: &Path) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("cache");
    path.with_file_name(format!("{name}.pid-{}-{seq}.tmp", std::process::id()))
}

fn dir_writable(dir: &Path) -> bool {
    if std::fs::metadata(dir).map(|m| m.permissions().readonly()).unwrap_or(true) {
        return false;
    }
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let probe = dir.join(format!(".lunatic-write-probe-{}-{seq}", std::process::id()));
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn dir_path_hash(dir: &Path) -> String {
    let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut h = Sha256::new();
    h.update(canon.to_string_lossy().as_bytes());
    sha256_hex(&h.finalize()[..8])
}

fn resolve_cache_dir(dir: &Path) -> Result<PathBuf> {
    if let Ok(ov) = std::env::var("LUNATIC_QSC_CACHE_DIR") {
        if !ov.trim().is_empty() {
            let p = PathBuf::from(ov).join(dir_path_hash(dir));
            std::fs::create_dir_all(&p)?;
            return Ok(p);
        }
    }
    if dir_writable(dir) {
        return Ok(dir.to_path_buf());
    }
    let base = match std::env::var("XDG_CACHE_HOME") {
        Ok(x) if !x.trim().is_empty() => PathBuf::from(x).join("lunatic-local").join("qsc-cache"),
        _ => {
            let uid = unsafe { libc::getuid() };
            PathBuf::from(format!("/tmp/lunatic-qsc-cache-{uid}"))
        }
    };
    let p = base.join(dir_path_hash(dir));
    std::fs::create_dir_all(&p)?;
    Ok(p)
}

fn compute_fingerprint(dir: &Path, quant: PplxDeciderQuant) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    h.update(b"pplx-decider-v4-cache-v1:");
    h.update(quant.suffix().as_bytes());
    let mut names: Vec<PathBuf> = std::fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            matches!(n, "config.json" | "decision_config.json" | "joint_config.json" | "tokenizer.json")
                || n.ends_with(".safetensors")
        })
        .collect();
    names.sort();
    for p in names {
        let md = std::fs::metadata(&p)?;
        let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        h.update(n.as_bytes());
        h.update(&md.len().to_le_bytes());
        h.update(&md.mtime().to_le_bytes());
        h.update(&md.mtime_nsec().to_le_bytes());
    }
    let out: [u8; 32] = h.finalize().into();
    Ok(out)
}

fn find_tensor_name(st: &Safetensors, candidates: &[&str]) -> Option<String> {
    candidates.iter().find(|&&c| st.contains(c)).map(|&c| c.to_string())
}

fn require_tensor_name(st: &Safetensors, candidates: &[&str]) -> Result<String> {
    find_tensor_name(st, candidates)
        .with_context(|| format!("missing HF tensor (tried {candidates:?})"))
}

fn read_tensor_f32(st: &Safetensors, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let (info, raw) = st.raw(name)?;
    let ne: usize = info.shape.iter().product();
    let mut out = vec![0.0f32; ne];
    match info.dtype {
        Dtype::F32 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Dtype::Bf16 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                let b = u16::from_le_bytes([c[0], c[1]]);
                *d = f32::from_bits((b as u32) << 16);
            }
        }
        Dtype::F16 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                let b = u16::from_le_bytes([c[0], c[1]]);
                *d = f16::from_bits(b).to_f32();
            }
        }
        other => bail!("unsupported HF tensor dtype {other:?} for {name}"),
    }
    Ok((info.shape.clone(), out))
}

fn read_tensor_bf16_bytes(st: &Safetensors, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let (info, raw) = st.raw(name)?;
    match info.dtype {
        Dtype::Bf16 => Ok((info.shape.clone(), raw.to_vec())),
        _ => {
            let (shape, f32s) = read_tensor_f32(st, name)?;
            let mut out = Vec::with_capacity(f32s.len() * 2);
            for v in f32s {
                out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok((shape, out))
        }
    }
}

fn quantize_matrix_streams(
    f32s: &[f32],
    rows: usize,
    k: usize,
    canon: Canonical,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(f32s.len() == rows * k, "matrix len {} != {rows}*{k}", f32s.len());
    match canon {
        Canonical::Bf16 => {
            let mut codes = Vec::with_capacity(rows * k * 2);
            for &v in f32s {
                codes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok((codes, Vec::new()))
        }
        Canonical::Q8 => {
            ensure!(k % 32 == 0, "Q8_0 requires k % 32 == 0 (got {k})");
            let nb = rows * (k / 32);
            let mut codes = vec![0u8; nb * 32];
            let mut params = vec![0u8; nb * 2];
            for (bi, blk) in f32s.chunks_exact(32).enumerate() {
                let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d_f16 = f16::from_f32(amax / 127.0);
                let d = d_f16.to_f32();
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                params[bi * 2..bi * 2 + 2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
                let dst = &mut codes[bi * 32..bi * 32 + 32];
                for (j, &v) in blk.iter().enumerate() {
                    dst[j] = ((v * inv).round().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            Ok((codes, params))
        }
        Canonical::Q4_1 => {
            ensure!(k % 32 == 0, "Q4_1 requires k % 32 == 0 (got {k})");
            let nb = rows * (k / 32);
            let mut codes = vec![0u8; nb * 16];
            let mut params = vec![0u8; nb * 4];
            for (bi, blk) in f32s.chunks_exact(32).enumerate() {
                let mut vmin = f32::INFINITY;
                let mut vmax = f32::NEG_INFINITY;
                for &v in blk {
                    vmin = vmin.min(v);
                    vmax = vmax.max(v);
                }
                let d_f16 = f16::from_f32((vmax - vmin) / 15.0);
                let m_f16 = f16::from_f32(vmin);
                let d = d_f16.to_f32();
                let m = m_f16.to_f32();
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                params[bi * 4..bi * 4 + 2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
                params[bi * 4 + 2..bi * 4 + 4].copy_from_slice(&m_f16.to_bits().to_le_bytes());
                let dst = &mut codes[bi * 16..bi * 16 + 16];
                for j in 0..16 {
                    let q0 = ((blk[j] - m) * inv).round().clamp(0.0, 15.0) as u8;
                    let q1 = ((blk[j + 16] - m) * inv).round().clamp(0.0, 15.0) as u8;
                    dst[j] = q0 | (q1 << 4);
                }
            }
            Ok((codes, params))
        }
        other => bail!("unsupported quant canonical {other:?}"),
    }
}

enum Kv {
    Str(String),
    U32(u32),
    F32(f32),
    Bool(bool),
    I32Arr(Vec<i32>),
    StrArr(Vec<String>),
}

fn encode_kvs(kvs: &[(String, Kv)]) -> Vec<u8> {
    fn put_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    let mut buf = Vec::new();
    for (k, v) in kvs {
        put_str(&mut buf, k);
        match v {
            Kv::Str(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                put_str(&mut buf, s);
            }
            Kv::U32(x) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&x.to_le_bytes());
            }
            Kv::F32(x) => {
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&x.to_le_bytes());
            }
            Kv::Bool(x) => {
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.push(u8::from(*x));
            }
            Kv::I32Arr(vals) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&5u32.to_le_bytes());
                buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                for &x in vals {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            Kv::StrArr(vals) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&8u32.to_le_bytes());
                buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
                for s in vals {
                    put_str(&mut buf, s);
                }
            }
        }
    }
    buf
}

fn ggml_type_id(ty: GgufType) -> u32 {
    (0..=50u32)
        .find(|&id| GgufType::from_u32(id) == Some(ty))
        .expect("ggml type id")
}

struct GgufTensorRec {
    name: String,
    dims: Vec<u64>,
    ty: GgufType,
    bytes: Vec<u8>,
}

fn write_gguf_atomic(path: &Path, kvs: &[(String, Kv)], tensors: &[GgufTensorRec]) -> Result<()> {
    let tmp = tmp_sibling(path);
    let mut f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    let kv_bytes = encode_kvs(kvs);
    f.write_all(b"GGUF")?;
    f.write_all(&3u32.to_le_bytes())?;
    f.write_all(&(tensors.len() as u64).to_le_bytes())?;
    f.write_all(&(kvs.len() as u64).to_le_bytes())?;
    f.write_all(&kv_bytes)?;

    let mut hdr_tail = Vec::new();
    let mut off = 0u64;
    for t in tensors {
        hdr_tail.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        hdr_tail.extend_from_slice(t.name.as_bytes());
        hdr_tail.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            hdr_tail.extend_from_slice(&d.to_le_bytes());
        }
        hdr_tail.extend_from_slice(&ggml_type_id(t.ty).to_le_bytes());
        hdr_tail.extend_from_slice(&off.to_le_bytes());
        off += align_up(t.bytes.len() as u64, 32);
    }
    f.write_all(&hdr_tail)?;
    let cur = 24 + kv_bytes.len() + hdr_tail.len();
    let pad0 = align_up(cur as u64, 32) as usize - cur;
    if pad0 > 0 {
        f.write_all(&vec![0u8; pad0])?;
    }
    let zeros = [0u8; 32];
    for t in tensors {
        f.write_all(&t.bytes)?;
        let rem = t.bytes.len() % 32;
        if rem != 0 {
            f.write_all(&zeros[..32 - rem])?;
        }
    }
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path).with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

fn read_tokenizer_tokens_from_hf(dir: &Path) -> Result<Vec<String>> {
    let path = dir.join("tokenizer.json");
    let raw = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    let root: Value = serde_json::from_str(&raw)?;
    let vocab = root
        .pointer("/model/vocab")
        .and_then(Value::as_object)
        .context("tokenizer.json missing model.vocab")?;
    let mut tokens: Vec<String> = Vec::new();
    let mut put = |id: usize, s: &str| {
        if id >= tokens.len() {
            tokens.resize(id + 1, String::new());
        }
        tokens[id] = s.to_string();
    };
    for (tok, id) in vocab {
        if let Some(i) = id.as_u64() {
            put(i as usize, tok);
        }
    }
    if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            if let (Some(i), Some(s)) = (
                item.get("id").and_then(Value::as_u64),
                item.get("content").and_then(Value::as_str),
            ) {
                put(i as usize, s);
            }
        }
    }
    Ok(tokens)
}

fn write_mmproj_gguf(
    mm_path: &Path,
    vc: &Value,
    shards: &Safetensors,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<()> {
    let req_u32 = |k: &str| -> Result<u32> {
        vc.get(k)
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .with_context(|| format!("missing vision_config.{k}"))
    };
    let n_layer = req_u32("depth")?;
    let n_embd = req_u32("hidden_size")?;
    let n_head = req_u32("num_heads")?;
    let n_ff = req_u32("intermediate_size")?;
    let proj_dim = req_u32("out_hidden_size")?;
    let patch_size = req_u32("patch_size")?;
    let n_merge = vc.get("spatial_merge_size").and_then(Value::as_u64).unwrap_or(2) as u32;
    let rope_base = vc
        .pointer("/rope_parameters/rope_theta")
        .and_then(Value::as_f64)
        .unwrap_or(10_000.0) as f32;

    let find_vis = |tail: &str| -> Result<String> {
        let a = format!("visual.{tail}");
        let b = format!("model.visual.{tail}");
        require_tensor_name(shards, &[&a, &b])
    };

    let mut tensors: Vec<GgufTensorRec> = Vec::new();

    // Patch conv3d [ve, 3, T=2, ph, pw] -> sum across T into v.patch_embd.weight [k_patch, ve] F32
    let pname = find_vis("patch_embed.proj.weight")?;
    let (pshape, pf32) = read_tensor_f32(shards, &pname)?;
    let k_patch = 3 * (patch_size as usize) * (patch_size as usize);
    let ve = n_embd as usize;
    let mut patch_sum = vec![0.0f32; ve * k_patch];
    if pshape.len() == 5 && pshape[2] == 2 {
        let hw = (patch_size as usize) * (patch_size as usize);
        for oc in 0..ve {
            for c in 0..3 {
                for p in 0..hw {
                    let i0 = (((oc * 3 + c) * 2 + 0) * hw) + p;
                    let i1 = (((oc * 3 + c) * 2 + 1) * hw) + p;
                    patch_sum[(oc * 3 + c) * hw + p] = pf32[i0] + pf32[i1];
                }
            }
        }
    } else {
        ensure!(pf32.len() == ve * k_patch, "unexpected patch_embed shape {pshape:?}");
        patch_sum.copy_from_slice(&pf32);
    }
    tensors.push(GgufTensorRec {
        name: "v.patch_embd.weight".into(),
        dims: vec![k_patch as u64, ve as u64],
        ty: GgufType::F32,
        bytes: bytemuck::cast_slice(&patch_sum).to_vec(),
    });
    if let Some(bname) = find_tensor_name(shards, &["visual.patch_embed.proj.bias", "model.visual.patch_embed.proj.bias"]) {
        let (_, b) = read_tensor_f32(shards, &bname)?;
        tensors.push(GgufTensorRec {
            name: "v.patch_embd.bias".into(),
            dims: vec![ve as u64],
            ty: GgufType::F32,
            bytes: bytemuck::cast_slice(&b).to_vec(),
        });
    }

    let push_f32_1d = |tensors: &mut Vec<GgufTensorRec>, gg: &str, tail: &str| -> Result<()> {
        let nm = find_vis(tail)?;
        let (_, v) = read_tensor_f32(shards, &nm)?;
        tensors.push(GgufTensorRec {
            name: gg.into(),
            dims: vec![v.len() as u64],
            ty: GgufType::F32,
            bytes: bytemuck::cast_slice(&v).to_vec(),
        });
        Ok(())
    };
    let push_f16_2d = |tensors: &mut Vec<GgufTensorRec>, gg: &str, tail: &str| -> Result<()> {
        let nm = find_vis(tail)?;
        let (sh, v) = read_tensor_f32(shards, &nm)?;
        ensure!(sh.len() == 2, "{nm}: expected 2D tensor, got {sh:?}");
        let f16s: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        tensors.push(GgufTensorRec {
            name: gg.into(),
            dims: vec![sh[1] as u64, sh[0] as u64],
            ty: GgufType::F16,
            bytes: bytemuck::cast_slice(&f16s).to_vec(),
        });
        Ok(())
    };

    {
        let nm = find_vis("pos_embed.weight")?;
        let (sh, v) = read_tensor_f32(shards, &nm)?;
        ensure!(sh.len() == 2, "pos_embed.weight expected 2D, got {sh:?}");
        tensors.push(GgufTensorRec {
            name: "v.position_embd.weight".into(),
            dims: vec![sh[1] as u64, sh[0] as u64],
            ty: GgufType::F32,
            bytes: bytemuck::cast_slice(&v).to_vec(),
        });
    }

    for il in 0..n_layer {
        let vgg = |s: &str| format!("v.blk.{il}.{s}");
        let vhf = |s: &str| format!("blocks.{il}.{s}");
        push_f32_1d(&mut tensors, &vgg("ln1.weight"), &vhf("norm1.weight"))?;
        push_f32_1d(&mut tensors, &vgg("ln1.bias"), &vhf("norm1.bias"))?;
        push_f32_1d(&mut tensors, &vgg("ln2.weight"), &vhf("norm2.weight"))?;
        push_f32_1d(&mut tensors, &vgg("ln2.bias"), &vhf("norm2.bias"))?;
        push_f16_2d(&mut tensors, &vgg("attn_qkv.weight"), &vhf("attn.qkv.weight"))?;
        push_f32_1d(&mut tensors, &vgg("attn_qkv.bias"), &vhf("attn.qkv.bias"))?;
        push_f16_2d(&mut tensors, &vgg("attn_out.weight"), &vhf("attn.proj.weight"))?;
        push_f32_1d(&mut tensors, &vgg("attn_out.bias"), &vhf("attn.proj.bias"))?;
        push_f16_2d(&mut tensors, &vgg("ffn_up.weight"), &vhf("mlp.linear_fc1.weight"))?;
        push_f32_1d(&mut tensors, &vgg("ffn_up.bias"), &vhf("mlp.linear_fc1.bias"))?;
        push_f16_2d(&mut tensors, &vgg("ffn_down.weight"), &vhf("mlp.linear_fc2.weight"))?;
        push_f32_1d(&mut tensors, &vgg("ffn_down.bias"), &vhf("mlp.linear_fc2.bias"))?;
    }

    push_f32_1d(&mut tensors, "v.post_ln.weight", "merger.norm.weight")?;
    push_f32_1d(&mut tensors, "v.post_ln.bias", "merger.norm.bias")?;
    push_f16_2d(&mut tensors, "mm.0.weight", "merger.linear_fc1.weight")?;
    push_f32_1d(&mut tensors, "mm.0.bias", "merger.linear_fc1.bias")?;
    push_f16_2d(&mut tensors, "mm.2.weight", "merger.linear_fc2.weight")?;
    push_f32_1d(&mut tensors, "mm.2.bias", "merger.linear_fc2.bias")?;

    let kvs = vec![
        ("clip.projector_type".into(), Kv::Str("qwen3vl_merger".into())),
        ("clip.vision.block_count".into(), Kv::U32(n_layer)),
        ("clip.vision.embedding_length".into(), Kv::U32(n_embd)),
        ("clip.vision.attention.head_count".into(), Kv::U32(n_head)),
        ("clip.vision.feed_forward_length".into(), Kv::U32(n_ff)),
        ("clip.vision.projection_dim".into(), Kv::U32(proj_dim)),
        ("clip.vision.patch_size".into(), Kv::U32(patch_size)),
        ("clip.vision.spatial_merge_size".into(), Kv::U32(n_merge)),
        ("clip.vision.image_size".into(), Kv::U32(768)),
        ("clip.vision.image_min_pixels".into(), Kv::U32(min_pixels as u32)),
        ("clip.vision.image_max_pixels".into(), Kv::U32(max_pixels as u32)),
        ("clip.vision.rope.freq_base".into(), Kv::F32(rope_base)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Kv::F32(1e-6)),
    ];
    write_gguf_atomic(mm_path, &kvs, &tensors)
}

/// Map GGUF modulo V-head index (`hv % nk`) to HF grouped V-head index (`hk * (nv / nk) + r`),
/// matching `crates/cuda/src/qwen35_hf.rs::gdn_hf_from_gguf`.
fn gdn_hf_from_gguf(hv_gguf: usize, nk: usize, nv: usize) -> usize {
    let rep = nv / nk;
    let hk = hv_gguf % nk;
    let r = hv_gguf / nk;
    hk * rep + r
}

fn permute_rows(src: &[f32], k: usize, row_map: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0f32; row_map.len() * k];
    for (dst_r, &src_r) in row_map.iter().enumerate() {
        out[dst_r * k..(dst_r + 1) * k].copy_from_slice(&src[src_r * k..(src_r + 1) * k]);
    }
    out
}

fn permute_col_blocks(src: &[f32], rows: usize, n_blocks: usize, block_w: usize, block_map: &[usize]) -> Vec<f32> {
    let k = n_blocks * block_w;
    let mut out = vec![0.0f32; rows * k];
    for r in 0..rows {
        let srow = &src[r * k..(r + 1) * k];
        let drow = &mut out[r * k..(r + 1) * k];
        for (db, &sb) in block_map.iter().enumerate() {
            drow[db * block_w..(db + 1) * block_w].copy_from_slice(&srow[sb * block_w..(sb + 1) * block_w]);
        }
    }
    out
}

/// Ensure the cached `.gguf`, `.qsc`, and optional `.mmproj.gguf` exist and match `dir`.
pub fn ensure_pplx_decider_hf_cache(
    dir: &Path,
    quant: PplxDeciderQuant,
    page_align: usize,
) -> Result<PplxDeciderHfCache> {
    ensure!(is_pplx_decider_v4_hf_dir(dir), "{}: not a pplx-decider-v4 HF directory", dir.display());
    let fp = compute_fingerprint(dir, quant)?;
    let cache_dir = resolve_cache_dir(dir)?;
    let stem = format!(".lunatic-pplx-decider-v1-{}", quant.suffix());
    let gguf_path = cache_dir.join(format!("{stem}.gguf"));
    let qsc_path = cache_dir.join(format!("{stem}.qsc"));
    let mmproj_candidate = cache_dir.join(".lunatic-pplx-decider-v1.mmproj.gguf");

    // Fast path: reuse existing cache if sidecar fingerprint matches.
    if gguf_path.is_file() && qsc_path.is_file() {
        if let Ok(sc) = Sidecar::open(&qsc_path) {
            if sc.header().src_sha256 == fp {
                let mm = if mmproj_candidate.is_file() { Some(mmproj_candidate) } else { None };
                return Ok(PplxDeciderHfCache { gguf_path, qsc_path, mmproj_path: mm });
            }
        }
    }

    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let dec: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("decision_config.json"))?)?;
    let joint: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("joint_config.json"))?)?;
    let tc = cfg.get("text_config").unwrap_or(&cfg);

    let req_u32 = |k: &str| -> Result<u32> {
        tc.get(k)
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .with_context(|| format!("missing text_config.{k}"))
    };
    let n_layer = req_u32("num_hidden_layers")?;
    let e = req_u32("hidden_size")?;
    let n_ff = req_u32("intermediate_size")?;
    let n_head = req_u32("num_attention_heads")?;
    let n_kv = req_u32("num_key_value_heads")?;
    let hd = req_u32("head_dim")?;
    let ds = req_u32("linear_key_head_dim")?;
    let nk = req_u32("linear_num_key_heads")?;
    let nv = req_u32("linear_num_value_heads")?;
    let ck = req_u32("linear_conv_kernel_dim")?;
    ensure!(nk > 0 && nv >= nk && nv % nk == 0, "invalid GDN heads nk={nk}, nv={nv}");
    let full_int = tc.get("full_attention_interval").and_then(Value::as_u64).unwrap_or(4) as u32;
    let rms_eps = tc.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32;
    let rope_base = tc
        .pointer("/rope_parameters/rope_theta")
        .or_else(|| tc.get("rope_theta"))
        .and_then(Value::as_f64)
        .unwrap_or(10_000_000.0) as f32;
    let partial_rot = tc
        .pointer("/rope_parameters/partial_rotary_factor")
        .or_else(|| tc.get("partial_rotary_factor"))
        .and_then(Value::as_f64)
        .unwrap_or(0.25);
    let rope_dims = ((hd as f64) * partial_rot).round() as u32;
    let mut rope_sections = [11i32, 11, 10, 0];
    if let Some(arr) = tc.pointer("/rope_parameters/mrope_section").and_then(Value::as_array) {
        for (i, v) in arr.iter().take(4).enumerate() {
            if let Some(x) = v.as_i64() {
                rope_sections[i] = x as i32;
            }
        }
    }
    let ctx_len = tc.get("max_position_embeddings").and_then(Value::as_u64).unwrap_or(262_144) as u32;
    let temperature = dec.get("temperature").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let max_pixels = dec.get("max_pixels").and_then(Value::as_u64).unwrap_or(PPLX_DEFAULT_MAX_PIXELS as u64) as usize;
    let min_pixels = dec.get("min_pixels").and_then(Value::as_u64).unwrap_or(PPLX_DEFAULT_MIN_PIXELS as u64) as usize;
    let marker = joint.get("marker").and_then(Value::as_str).unwrap_or(PPLX_DEFAULT_MARKER).to_string();
    let separator = joint.get("separator").and_then(Value::as_str).unwrap_or(PPLX_DEFAULT_SEPARATOR).to_string();
    let decision_codes: Vec<String> = dec
        .get("codes")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(crate::pplx_decider::canonical_pplx_codes);
    let eos_id = tc
        .get("eos_token_id")
        .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
        .unwrap_or(0) as u32;

    let shard_files = list_model_shards(dir)?;
    let shards = Safetensors::open_files(&shard_files)?;
    let find_lm = |tail: &str| -> Result<String> {
        let a = format!("language_model.{tail}");
        let b = format!("model.language_model.{tail}");
        let c = format!("model.{tail}");
        require_tensor_name(&shards, &[&a, &b, &c])
    };

    let mut gguf_tensors: Vec<GgufTensorRec> = Vec::new();
    enum ScPlanSrc {
        Single { hf_name: String, perm: ScPerm },
        FusedBa { hf_b: String, hf_a: String },
    }
    enum ScPerm {
        Identity,
        GdnQkvRows,
        GdnZRows,
        GdnOutCols,
    }
    struct ScPlan {
        gguf_name: String,
        canon: Canonical,
        dims: Vec<u64>,
        src: ScPlanSrc,
    }
    let mut sc_plans: Vec<ScPlan> = Vec::new();

    // Precompute GDN HF-grouped -> GGUF-modulo head permutations
    let nk_u = nk as usize;
    let nv_u = nv as usize;
    let ds_u = ds as usize;
    let kd_u = nk_u * ds_u;
    let vd_u = nv_u * ds_u;
    let cd_u = 2 * kd_u + vd_u;
    let v_head_map: Vec<usize> = (0..nv_u).map(|hv| gdn_hf_from_gguf(hv, nk_u, nv_u)).collect();
    let qkv_row_map: Vec<usize> = (0..2 * kd_u)
        .chain(v_head_map.iter().flat_map(|&src_hv| (0..ds_u).map(move |j| 2 * kd_u + src_hv * ds_u + j)))
        .collect();
    let z_row_map: Vec<usize> = v_head_map
        .iter()
        .flat_map(|&src_hv| (0..ds_u).map(move |j| src_hv * ds_u + j))
        .collect();

    // 1. Embeddings -> cached GGUF BF16
    {
        let nm = find_lm("embed_tokens.weight")?;
        let (sh, bytes) = read_tensor_bf16_bytes(&shards, &nm)?;
        ensure!(sh.len() == 2 && sh[1] == e as usize, "embed_tokens shape {sh:?} != [vocab, {e}]");
        gguf_tensors.push(GgufTensorRec {
            name: "token_embd.weight".into(),
            dims: vec![sh[1] as u64, sh[0] as u64],
            ty: GgufType::Bf16,
            bytes,
        });
    }

    // 2. Final RMSNorm (+1.0 HF offset!)
    {
        let nm = find_lm("norm.weight")?;
        let (_, mut v) = read_tensor_f32(&shards, &nm)?;
        for x in &mut v {
            *x += 1.0;
        }
        gguf_tensors.push(GgufTensorRec {
            name: "output_norm.weight".into(),
            dims: vec![v.len() as u64],
            ty: GgufType::F32,
            bytes: bytemuck::cast_slice(&v).to_vec(),
        });
    }

    // 3. Compact readout.weight [e, n_codes] F32 from readout.safetensors
    {
        let rst = Safetensors::open_file(&dir.join("readout.safetensors"))?;
        let (sh, v) = read_tensor_f32(&rst, "weight")?;
        ensure!(sh.len() == 2 && sh[1] == e as usize, "readout.safetensors weight shape {sh:?}");
        gguf_tensors.push(GgufTensorRec {
            name: "readout.weight".into(),
            dims: vec![sh[1] as u64, sh[0] as u64],
            ty: GgufType::F32,
            bytes: bytemuck::cast_slice(&v).to_vec(),
        });
    }

    let push_norm = |gguf_tensors: &mut Vec<GgufTensorRec>, gg: &str, tail: &str, add_one: bool| -> Result<()> {
        let nm = find_lm(tail)?;
        let (_, mut v) = read_tensor_f32(&shards, &nm)?;
        if add_one {
            for x in &mut v {
                *x += 1.0;
            }
        }
        gguf_tensors.push(GgufTensorRec {
            name: gg.into(),
            dims: vec![v.len() as u64],
            ty: GgufType::F32,
            bytes: bytemuck::cast_slice(&v).to_vec(),
        });
        Ok(())
    };

    let plan_mat = |sc_plans: &mut Vec<ScPlan>, gg: &str, tail: &str, c_target: Canonical, perm: ScPerm| -> Result<()> {
        let nm = find_lm(tail)?;
        let view = shards.view(&nm)?;
        ensure!(view.shape.len() == 2, "{nm}: expected 2D tensor, got {:?}", view.shape);
        let (rows, k) = (view.shape[0], view.shape[1]);
        let canon = if k % 32 == 0 { c_target } else { Canonical::Bf16 };
        sc_plans.push(ScPlan {
            gguf_name: gg.into(),
            canon,
            dims: vec![k as u64, rows as u64],
            src: ScPlanSrc::Single { hf_name: nm, perm },
        });
        Ok(())
    };

    let mat_canon = quant.canonical();
    let ba_canon = match quant {
        PplxDeciderQuant::Bf16 => Canonical::Bf16,
        PplxDeciderQuant::Q8_0 | PplxDeciderQuant::Q4_1 => Canonical::Q8,
    };

    let layer_types: Vec<bool> = if let Some(arr) = tc.get("layer_types").and_then(Value::as_array) {
        arr.iter().map(|v| v.as_str() == Some("linear_attention")).collect()
    } else {
        (0..n_layer).map(|il| (il + 1) % full_int != 0).collect()
    };
    ensure!(layer_types.len() == n_layer as usize, "layer_types len mismatch");

    for il in 0..n_layer as usize {
        let gg = |s: &str| format!("blk.{il}.{s}");
        let hf = |s: &str| format!("layers.{il}.{s}");
        push_norm(&mut gguf_tensors, &gg("attn_norm.weight"), &hf("input_layernorm.weight"), true)?;
        push_norm(&mut gguf_tensors, &gg("post_attention_norm.weight"), &hf("post_attention_layernorm.weight"), true)?;

        if layer_types[il] {
            plan_mat(&mut sc_plans, &gg("attn_qkv.weight"), &hf("linear_attn.in_proj_qkv.weight"), mat_canon, ScPerm::GdnQkvRows)?;
            plan_mat(&mut sc_plans, &gg("attn_gate.weight"), &hf("linear_attn.in_proj_z.weight"), mat_canon, ScPerm::GdnZRows)?;
            let nm_b = find_lm(&hf("linear_attn.in_proj_b.weight"))?;
            let nm_a = find_lm(&hf("linear_attn.in_proj_a.weight"))?;
            let sh_b = &shards.view(&nm_b)?.shape;
            let sh_a = &shards.view(&nm_a)?.shape;
            ensure!(sh_b == &[nv_u, e as usize] && sh_a == &[nv_u, e as usize], "ba shape mismatch");
            let eff_ba_canon = if (e as usize) % 32 == 0 { ba_canon } else { Canonical::Bf16 };
            sc_plans.push(ScPlan {
                gguf_name: gg("ssm_beta_alpha.weight"),
                canon: eff_ba_canon,
                dims: vec![e as u64, (2 * nv) as u64],
                src: ScPlanSrc::FusedBa { hf_b: nm_b, hf_a: nm_a },
            });

            // conv1d.weight [cd, 1, ck] -> permute V channels from HF grouped to GGUF modulo -> GGUF [ck, cd] F32
            let nm_c = find_lm(&hf("linear_attn.conv1d.weight"))?;
            let (sh_c, vc) = read_tensor_f32(&shards, &nm_c)?;
            ensure!(vc.len() == cd_u * ck as usize, "conv1d shape {sh_c:?} len mismatch");
            let vc_perm = permute_rows(&vc, ck as usize, &qkv_row_map);
            gguf_tensors.push(GgufTensorRec {
                name: gg("ssm_conv1d.weight"),
                dims: vec![ck as u64, cd_u as u64],
                ty: GgufType::F32,
                bytes: bytemuck::cast_slice(&vc_perm).to_vec(),
            });

            // A_log -> permute V heads -> ssm_a = -exp(A_log)
            let nm_al = find_lm(&hf("linear_attn.A_log"))?;
            let (_, al) = read_tensor_f32(&shards, &nm_al)?;
            ensure!(al.len() == nv_u, "A_log len {} != nv {nv_u}", al.len());
            let ssm_a: Vec<f32> = v_head_map.iter().map(|&src_hv| -al[src_hv].exp()).collect();
            gguf_tensors.push(GgufTensorRec {
                name: gg("ssm_a"),
                dims: vec![ssm_a.len() as u64],
                ty: GgufType::F32,
                bytes: bytemuck::cast_slice(&ssm_a).to_vec(),
            });

            // dt_bias -> permute V heads
            let nm_dt = find_lm(&hf("linear_attn.dt_bias"))?;
            let (_, dt) = read_tensor_f32(&shards, &nm_dt)?;
            ensure!(dt.len() == nv_u, "dt_bias len {} != nv {nv_u}", dt.len());
            let dt_perm: Vec<f32> = v_head_map.iter().map(|&src_hv| dt[src_hv]).collect();
            gguf_tensors.push(GgufTensorRec {
                name: gg("ssm_dt.bias"),
                dims: vec![dt_perm.len() as u64],
                ty: GgufType::F32,
                bytes: bytemuck::cast_slice(&dt_perm).to_vec(),
            });

            // linear_attn.norm.weight is NOT +1.0 shifted in HF Qwen3.5!
            push_norm(&mut gguf_tensors, &gg("ssm_norm.weight"), &hf("linear_attn.norm.weight"), false)?;
            plan_mat(&mut sc_plans, &gg("ssm_out.weight"), &hf("linear_attn.out_proj.weight"), mat_canon, ScPerm::GdnOutCols)?;
        } else {
            plan_mat(&mut sc_plans, &gg("attn_q.weight"), &hf("self_attn.q_proj.weight"), mat_canon, ScPerm::Identity)?;
            plan_mat(&mut sc_plans, &gg("attn_k.weight"), &hf("self_attn.k_proj.weight"), mat_canon, ScPerm::Identity)?;
            plan_mat(&mut sc_plans, &gg("attn_v.weight"), &hf("self_attn.v_proj.weight"), mat_canon, ScPerm::Identity)?;
            push_norm(&mut gguf_tensors, &gg("attn_q_norm.weight"), &hf("self_attn.q_norm.weight"), true)?;
            push_norm(&mut gguf_tensors, &gg("attn_k_norm.weight"), &hf("self_attn.k_norm.weight"), true)?;
            plan_mat(&mut sc_plans, &gg("attn_output.weight"), &hf("self_attn.o_proj.weight"), mat_canon, ScPerm::Identity)?;
        }

        plan_mat(&mut sc_plans, &gg("ffn_gate.weight"), &hf("mlp.gate_proj.weight"), mat_canon, ScPerm::Identity)?;
        plan_mat(&mut sc_plans, &gg("ffn_up.weight"), &hf("mlp.up_proj.weight"), mat_canon, ScPerm::Identity)?;
        plan_mat(&mut sc_plans, &gg("ffn_down.weight"), &hf("mlp.down_proj.weight"), mat_canon, ScPerm::Identity)?;
    }

    let tokens = read_tokenizer_tokens_from_hf(dir)?;
    let vd = nv * ds;
    let kvs = vec![
        ("general.architecture".into(), Kv::Str("qwen35".into())),
        ("qwen35.block_count".into(), Kv::U32(n_layer)),
        ("qwen35.embedding_length".into(), Kv::U32(e)),
        ("qwen35.feed_forward_length".into(), Kv::U32(n_ff)),
        ("qwen35.attention.head_count".into(), Kv::U32(n_head)),
        ("qwen35.attention.head_count_kv".into(), Kv::U32(n_kv)),
        ("qwen35.attention.key_length".into(), Kv::U32(hd)),
        ("qwen35.attention.value_length".into(), Kv::U32(hd)),
        ("qwen35.attention.layer_norm_rms_epsilon".into(), Kv::F32(rms_eps)),
        ("qwen35.rope.dimension_count".into(), Kv::U32(rope_dims)),
        ("qwen35.rope.freq_base".into(), Kv::F32(rope_base)),
        ("qwen35.rope.dimension_sections".into(), Kv::I32Arr(rope_sections.to_vec())),
        ("qwen35.full_attention_interval".into(), Kv::U32(full_int)),
        ("qwen35.ssm.conv_kernel".into(), Kv::U32(ck)),
        ("qwen35.ssm.state_size".into(), Kv::U32(ds)),
        ("qwen35.ssm.group_count".into(), Kv::U32(nk)),
        ("qwen35.ssm.time_step_rank".into(), Kv::U32(nv)),
        ("qwen35.ssm.inner_size".into(), Kv::U32(vd)),
        ("qwen35.context_length".into(), Kv::U32(ctx_len)),
        ("qwen35.decision.type".into(), Kv::Str("pplx-decider-v4".into())),
        ("qwen35.attention.causal".into(), Kv::Bool(false)),
        ("qwen35.decision.temperature.choice".into(), Kv::F32(temperature)),
        ("qwen35.decision.temperature.score".into(), Kv::F32(temperature)),
        ("qwen35.decision.temperature.noul".into(), Kv::F32(temperature)),
        ("qwen35.decision.min_pixels".into(), Kv::U32(min_pixels as u32)),
        ("qwen35.decision.max_pixels".into(), Kv::U32(max_pixels as u32)),
        ("qwen35.decision.marker".into(), Kv::Str(marker)),
        ("qwen35.decision.separator".into(), Kv::Str(separator)),
        ("qwen35.decision.codes".into(), Kv::StrArr(decision_codes)),
        ("tokenizer.ggml.tokens".into(), Kv::StrArr(tokens)),
        ("tokenizer.ggml.eos_token_id".into(), Kv::U32(eos_id)),
    ];
    write_gguf_atomic(&gguf_path, &kvs, &gguf_tensors)?;

    // Stream .qsc sidecar one matrix at a time (keeps peak import RAM ~1 tensor, not full 27B!)
    let align = (page_align as u64).max(4096);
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
        tensors: sc_plans
            .iter()
            .map(|p| Entry::new(p.gguf_name.clone(), p.canon, p.dims.clone()))
            .collect(),
        bundles: Vec::new(),
    };
    let data_start = align_up(hdr.to_bytes().len() as u64, align);
    hdr.data_start = data_start;
    let mut cursor = data_start;
    for entry in hdr.tensors.iter_mut() {
        cursor = align_up(cursor, align);
        entry.codes_off = cursor;
        cursor += entry.codes_len;
    }
    for entry in hdr.tensors.iter_mut() {
        if entry.params_len > 0 {
            cursor = align_up(cursor, align);
            entry.params_off = cursor;
            cursor += entry.params_len;
        }
    }
    let total_len = align_up(cursor, align);
    let hdr_bytes = hdr.to_bytes();

    let tmp_sc = tmp_sibling(&qsc_path);
    let sf = File::create(&tmp_sc)?;
    sf.set_len(total_len)?;
    use std::os::unix::fs::FileExt;
    sf.write_all_at(&hdr_bytes, 0)?;
    for (entry, plan) in hdr.tensors.iter().zip(sc_plans.iter()) {
        let k = plan.dims[0] as usize;
        let rows = plan.dims[1] as usize;
        let mat_f32: Vec<f32> = match &plan.src {
            ScPlanSrc::Single { hf_name, perm } => {
                let (_, v) = read_tensor_f32(&shards, hf_name)?;
                match perm {
                    ScPerm::Identity => v,
                    ScPerm::GdnQkvRows => permute_rows(&v, k, &qkv_row_map),
                    ScPerm::GdnZRows => permute_rows(&v, k, &z_row_map),
                    ScPerm::GdnOutCols => permute_col_blocks(&v, rows, nv_u, ds_u, &v_head_map),
                }
            }
            ScPlanSrc::FusedBa { hf_b, hf_a } => {
                let (_, vb) = read_tensor_f32(&shards, hf_b)?;
                let (_, va) = read_tensor_f32(&shards, hf_a)?;
                let vb_p = permute_rows(&vb, k, &v_head_map);
                let va_p = permute_rows(&va, k, &v_head_map);
                let mut vba = Vec::with_capacity(vb_p.len() + va_p.len());
                vba.extend_from_slice(&vb_p);
                vba.extend_from_slice(&va_p);
                vba
            }
        };
        let (codes, params) = quantize_matrix_streams(&mat_f32, rows, k, plan.canon)?;
        ensure!(codes.len() as u64 == entry.codes_len, "codes len mismatch for {}", plan.gguf_name);
        ensure!(params.len() as u64 == entry.params_len, "params len mismatch for {}", plan.gguf_name);
        sf.write_all_at(&codes, entry.codes_off)?;
        if !params.is_empty() {
            sf.write_all_at(&params, entry.params_off)?;
        }
    }
    sf.sync_all()?;
    drop(sf);
    std::fs::rename(&tmp_sc, &qsc_path)?;

    // Optional vision projector extraction: always rewrite on cache rebuild, remove stale if absent
    let has_vis_weights = find_tensor_name(
        &shards,
        &["visual.patch_embed.proj.weight", "model.visual.patch_embed.proj.weight"],
    )
    .is_some();
    let mmproj_path = if has_vis_weights {
        if let Some(vc) = cfg.get("vision_config") {
            write_mmproj_gguf(&mmproj_candidate, vc, &shards, min_pixels, max_pixels)?;
            Some(mmproj_candidate)
        } else {
            let _ = std::fs::remove_file(&mmproj_candidate);
            None
        }
    } else {
        let _ = std::fs::remove_file(&mmproj_candidate);
        None
    };

    Ok(PplxDeciderHfCache { gguf_path, qsc_path, mmproj_path })
}
