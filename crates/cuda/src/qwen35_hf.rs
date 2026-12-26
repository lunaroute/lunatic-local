//! Direct HuggingFace `qwen3_5` / `qwen3_5_moe` safetensors directory importer (`modelopt` +
//! `compressed-tensors` `NVFP4` / `FP8` / `BF16` + `mtp.*`) for `Qwen35Cuda`.
//!
//! Converts a HF checkpoint directory once into a checkpoint-local (or fallback cache-dir)
//! `.lunatic-qwen35-v1[-bf16].qsc` sidecar + metadata `.lunatic-qwen35-v1[-bf16].gguf`, so
//! `info`, `serve`, and `perf_qwen35` share the exact `.qsc`/`Qwen35Cuda` execution path without a
//! duplicate engine. Cache reuse is keyed by a SHA-256 fingerprint over every `config.json` +
//! `*.safetensors` `(name, len, mtime_ns)` plus the `bf16_mtp` tag.

use crate::safetensors::{Dtype, Safetensors};
use anyhow::{bail, ensure, Context as _, Result};
use gguf::GgufType;
use half::{bf16, f16};
use quant::{fp8_e4m3_to_f32, pack_f32_to_q8_0_row, Canonical};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use sidecar::{Entry, SidecarHeader, MAGIC, VERSION};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

const CACHE_FORMAT_TAG: &str = "lunatic-qwen35-v1";
const CACHE_STEM: &str = ".lunatic-qwen35-v1";
const SIDECAR_ALIGN: u64 = 4096;
const GGUF_ALIGN: u64 = 32;

/// Memory budget estimate for a Qwen 3.5/3.6/3.8 HF checkpoint directory (header-only, no weight reads).
#[derive(Debug, Clone)]
pub struct Qwen35HfBudget {
    pub arch: &'static str,
    pub n_blocks: usize,
    pub n_attn: usize,
    pub n_gdn: usize,
    pub hidden: usize,
    pub has_mtp: bool,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub fixed_bytes: u64,
}

fn config_json(dir: &Path) -> Option<Value> {
    let raw = std::fs::read_to_string(dir.join("config.json")).ok()?;
    serde_json::from_str(&raw).ok()
}

/// True when `dir/config.json` is a `qwen3_5` / `qwen3_5_moe` text or multimodal checkpoint.
pub fn is_qwen35_hf_dir(dir: &Path) -> bool {
    let Some(v) = config_json(dir) else { return false };
    let matches_q35 = |s: &str| {
        matches!(s, "qwen3_5" | "qwen3_5_moe" | "qwen3_5_text" | "qwen3_5_moe_text")
    };
    if v.get("model_type").and_then(Value::as_str).is_some_and(matches_q35) {
        return true;
    }
    v.get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(Value::as_str)
        .is_some_and(matches_q35)
}

#[derive(Debug, Clone)]
enum Fp8Scales {
    Scalar(f32),
    PerChannel(Vec<f32>),
    Block { n_col_blocks: usize, vals: Vec<f32> },
}

#[derive(Debug, Clone)]
struct HfConfig {
    arch: &'static str,
    is_moe: bool,
    hidden: usize,
    n_layers: usize,
    n_ff_dense: usize,
    n_ff_exp: usize,
    n_ff_shexp: usize,
    n_experts: usize,
    n_expert_used: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    n_group: usize,      // linear_num_key_heads
    n_head_v: usize,     // linear_num_value_heads
    d_state: usize,      // linear_key_head_dim == linear_value_head_dim
    conv_kernel: usize,
    is_recr: Vec<bool>,
    full_attn_interval: usize,
    rms_eps: f32,
    rope_theta: f32,
    rope_dims: usize,
    vocab: usize,
    ctx_len: usize,
    mtp_layers: usize,
}

impl HfConfig {
    fn key_dim(&self) -> usize {
        self.n_group * self.d_state
    }
    fn val_dim(&self) -> usize {
        self.n_head_v * self.d_state
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.val_dim()
    }

    fn load(dir: &Path) -> Result<Self> {
        let root = config_json(dir).with_context(|| format!("parse {}/config.json", dir.display()))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let get = |k: &str| tc.get(k).or_else(|| root.get(k));
        let get_u = |k: &str| get(k).and_then(Value::as_u64).map(|v| v as usize);
        let req_u = |k: &str| get_u(k).with_context(|| format!("config.json: missing {k}"));
        let get_f = |k: &str| get(k).and_then(Value::as_f64).map(|v| v as f32);

        let hidden = req_u("hidden_size")?;
        let n_layers = req_u("num_hidden_layers")?;
        let vocab = req_u("vocab_size")?;
        let head_count = req_u("num_attention_heads")?;
        let head_count_kv = get_u("num_key_value_heads").unwrap_or(head_count);
        let head_dim = get_u("head_dim").unwrap_or(hidden / head_count.max(1));
        let n_group = req_u("linear_num_key_heads")?;
        let n_head_v = req_u("linear_num_value_heads")?;
        let d_state = req_u("linear_key_head_dim")?;
        let val_head_dim = req_u("linear_value_head_dim")?;
        let conv_kernel = get_u("linear_conv_kernel_dim").unwrap_or(4);
        ensure!(
            d_state == val_head_dim && d_state > 0 && n_group > 0 && n_head_v > 0 && n_head_v % n_group == 0,
            "unsupported GDN geometry: linear_key_head_dim={d_state}, linear_value_head_dim={val_head_dim}, key_heads={n_group}, value_heads={n_head_v}"
        );
        let rms_eps = get_f("rms_norm_eps").unwrap_or(1e-6);
        let rp = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rp
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000_000.0) as f32;
        let partial = rp
            .and_then(|r| r.get("partial_rotary_factor"))
            .or_else(|| get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .unwrap_or(0.25) as f32;
        let rope_dims = ((partial * head_dim as f32).round() as usize).clamp(2, head_dim);
        let ctx_len = get_u("max_position_embeddings").unwrap_or(262_144);

        let root_mt = root.get("model_type").and_then(Value::as_str).unwrap_or("");
        let text_mt = tc.get("model_type").and_then(Value::as_str).unwrap_or("");
        let n_experts = get_u("num_experts").unwrap_or(0);
        let is_moe = root_mt.contains("moe") || text_mt.contains("moe") || n_experts > 0;
        let (n_ff_dense, n_ff_exp, n_ff_shexp, n_expert_used) = if is_moe {
            let n_ff_exp = req_u("moe_intermediate_size")?;
            let n_ff_shexp = get_u("shared_expert_intermediate_size").unwrap_or(n_ff_exp);
            let topk = get_u("num_experts_per_tok").unwrap_or(1);
            ensure!(
                n_experts > 0 && topk > 0 && topk <= n_experts,
                "invalid MoE config: num_experts={n_experts}, num_experts_per_tok={topk}"
            );
            (0, n_ff_exp, n_ff_shexp, topk)
        } else {
            (req_u("intermediate_size")?, 0, 0, 0)
        };

        let full_attn_interval = get_u("full_attention_interval").unwrap_or(4).max(1);
        let is_recr: Vec<bool> = match get("layer_types").and_then(Value::as_array) {
            Some(arr) if arr.len() == n_layers => arr
                .iter()
                .map(|v| match v.as_str() {
                    Some("linear_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    other => bail!("unsupported layer_types entry {other:?}"),
                })
                .collect::<Result<Vec<bool>>>()?,
            _ => (0..n_layers).map(|i| (i + 1) % full_attn_interval != 0).collect(),
        };
        let mtp_layers = get_u("mtp_num_hidden_layers")
            .or_else(|| get_u("num_nextn_predict_layers"))
            .unwrap_or(0);

        Ok(Self {
            arch: if is_moe { "qwen35moe" } else { "qwen35" },
            is_moe,
            hidden,
            n_layers,
            n_ff_dense,
            n_ff_exp,
            n_ff_shexp,
            n_experts,
            n_expert_used,
            head_count,
            head_count_kv,
            head_dim,
            n_group,
            n_head_v,
            d_state,
            conv_kernel,
            is_recr,
            full_attn_interval,
            rms_eps,
            rope_theta,
            rope_dims,
            vocab,
            ctx_len,
            mtp_layers,
        })
    }
}

fn normalize_hf_name(raw: &str) -> String {
    match raw.strip_prefix("model.language_model.") {
        Some(rest) => format!("model.{rest}"),
        None => raw.to_string(),
    }
}

#[derive(Debug, Clone)]
struct HfHeader {
    raw: String,
    shape: Vec<usize>,
    dtype: Dtype,
}

#[derive(Debug, Default)]
struct HfHeaders {
    map: BTreeMap<String, HfHeader>,
}

impl HfHeaders {
    fn get(&self, norm: &str) -> Option<&HfHeader> {
        self.map.get(norm)
    }
    fn has(&self, norm: &str) -> bool {
        self.map.contains_key(norm)
    }
    fn require(&self, norm: &str) -> Result<&HfHeader> {
        self.map.get(norm).with_context(|| format!("missing HF tensor {norm}"))
    }
    fn has_mtp(&self) -> bool {
        self.has("mtp.fc.weight")
            || self.has("mtp.fc.weight_packed")
            || self.has("mtp.layers.0.input_layernorm.weight")
    }
}

fn expect_shape(hdr: &HfHeader, name: &str, expected: &[usize]) -> Result<()> {
    ensure!(
        hdr.shape.as_slice() == expected,
        "{name}: HF shape {:?} != expected {expected:?}",
        hdr.shape
    );
    Ok(())
}

/// Read-only header scan over every `*.safetensors` shard in `dir` (zero tensor data reads).
fn scan_hf_headers(dir: &Path) -> Result<HfHeaders> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read model dir {}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    let mut headers = HfHeaders::default();
    for path in files {
        let mut f = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let file_len = f.metadata()?.len();
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .with_context(|| format!("{}: truncated safetensors header length", path.display()))?;
        let hlen = u64::from_le_bytes(len_buf);
        ensure!(
            hlen > 0 && hlen <= 64 << 20 && 8 + hlen <= file_len,
            "{}: invalid safetensors header length {hlen}",
            path.display()
        );
        let mut hdr_buf = vec![0u8; hlen as usize];
        f.read_exact(&mut hdr_buf)
            .with_context(|| format!("{}: truncated safetensors header", path.display()))?;
        let map: Map<String, Value> =
            serde_json::from_slice(&hdr_buf).with_context(|| format!("{}: invalid safetensors JSON", path.display()))?;
        for (raw, val) in map {
            if raw == "__metadata__" {
                continue;
            }
            let obj = val.as_object().with_context(|| format!("{raw}: header entry not an object"))?;
            let dtype_s = obj.get("dtype").and_then(Value::as_str).with_context(|| format!("{raw}: missing dtype"))?;
            let dtype = Dtype::from_header(dtype_s).with_context(|| format!("{raw}: unsupported dtype {dtype_s}"))?;
            let shape_arr = obj.get("shape").and_then(Value::as_array).with_context(|| format!("{raw}: missing shape"))?;
            let shape: Vec<usize> = shape_arr
                .iter()
                .map(|d| d.as_u64().map(|v| v as usize).with_context(|| format!("{raw}: invalid shape dim")))
                .collect::<Result<_>>()?;
            let norm = normalize_hf_name(&raw);
            ensure!(headers.map.insert(norm.clone(), HfHeader { raw, shape, dtype }).is_none(), "duplicate HF tensor {norm}");
        }
    }
    Ok(headers)
}

// ---------------------------------------------------------------------------------------------
// Cache directory + fingerprint
// ---------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v.div_ceil(a) * a }
}

fn tmp_sibling(path: &Path) -> PathBuf {
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("cache");
    path.with_file_name(format!("{name}.pid-{}-{seq}.tmp", std::process::id()))
}

fn dir_writable(dir: &Path) -> bool {
    // Respect `chmod a-w` (`0o555`, `readonly() == true`) even when running as `uid 0` (`root`
    // with `CAP_DAC_OVERRIDE` inside Docker containers, where `create_new` would otherwise succeed).
    if std::fs::metadata(dir).map(|m| m.permissions().readonly()).unwrap_or(true) {
        return false;
    }
    static PROBE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = PROBE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
    let digest = h.finalize();
    sha256_hex(&digest[..8])
}

fn resolve_cache_dir(dir: &Path) -> Result<PathBuf> {
    if let Ok(override_dir) = std::env::var("LUNATIC_QSC_CACHE_DIR") {
        if !override_dir.trim().is_empty() {
            let p = PathBuf::from(override_dir).join(dir_path_hash(dir));
            std::fs::create_dir_all(&p).with_context(|| format!("create {}", p.display()))?;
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
    std::fs::create_dir_all(&p).with_context(|| format!("create {}", p.display()))?;
    Ok(p)
}

/// 32-byte SHA-256 fingerprint over sorted `(filename, byte_len, mtime_ns)` of `config.json` and
/// every `.safetensors` shard, plus `bf16_mtp` and the cache format tag.
fn cache_fingerprint(dir: &Path, bf16_mtp: bool) -> Result<[u8; 32]> {
    let mut entries: Vec<(String, u64, u128)> = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read model dir {}", dir.display()))? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name != "config.json" && !name.ends_with(".safetensors") {
            continue;
        }
        let meta = entry.metadata()?;
        let mtime_ns = (meta.mtime() as u128) * 1_000_000_000 + (meta.mtime_nsec() as u128).clamp(0, 999_999_999);
        entries.push((name, meta.len(), mtime_ns));
    }
    ensure!(!entries.is_empty(), "{}: no config.json or *.safetensors", dir.display());
    entries.sort();
    let mut h = Sha256::new();
    h.update(CACHE_FORMAT_TAG.as_bytes());
    h.update([u8::from(bf16_mtp)]);
    for (name, len, mtime) in entries {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(len.to_le_bytes());
        h.update(mtime.to_le_bytes());
    }
    Ok(h.finalize().into())
}

fn cache_paths(cache_dir: &Path, bf16_mtp: bool) -> (PathBuf, PathBuf) {
    let stem = if bf16_mtp { format!("{CACHE_STEM}-bf16") } else { CACHE_STEM.to_string() };
    (cache_dir.join(format!("{stem}.gguf")), cache_dir.join(format!("{stem}.qsc")))
}

/// Open an up-to-date HF cache pair, or stream-convert the safetensors directory into
/// `.lunatic-qwen35-v1[-bf16].{gguf,qsc}` (checkpoint-local when writable, else fallback cache dir).
pub fn open_or_build_hf_cache(dir: &Path, bf16_mtp: bool) -> Result<(gguf::Gguf, sidecar::Sidecar)> {
    let fingerprint = cache_fingerprint(dir, bf16_mtp)?;
    let fp_hex = sha256_hex(&fingerprint);
    let cache_dir = resolve_cache_dir(dir)?;
    let (gguf_path, qsc_path) = cache_paths(&cache_dir, bf16_mtp);

    if let Ok(g) = gguf::Gguf::open(&gguf_path) {
        if g.meta.get_str("lunatic.hf_fingerprint") == Some(fp_hex.as_str()) {
            if let Ok(sc) = sidecar::Sidecar::open(&qsc_path) {
                return Ok((g, sc));
            }
        }
    }

    let cfg = HfConfig::load(dir)?;
    let headers = scan_hf_headers(dir)?;
    build_hf_cache(dir, &cfg, &headers, bf16_mtp, &fingerprint, &fp_hex, &gguf_path, &qsc_path)?;
    let g = gguf::Gguf::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
    let sc = sidecar::Sidecar::open(&qsc_path).with_context(|| format!("open {}", qsc_path.display()))?;
    Ok((g, sc))
}

/// Two-arena KV and GDN-state bytes for a `qwen35` CUDA HF checkpoint: the c=1 arena always holds one
/// KV slot and `c1_state_slots` FP32 GDN banks, and each slot of a `LUNATIC_SLOTS >= 2` batched arena
/// (`TP = 1` only, clamped like `crate::qwen35::parse_batch_slots`) adds one KV slot, an FP16
/// (`state_per_bank / 2`) state bank and its equal-sized prefix snapshot copy.
fn hf_arena_bytes(
    kv_per_slot: usize,
    state_per_bank: usize,
    c1_state_slots: usize,
    tp_size: usize,
    slots: usize,
) -> (usize, usize) {
    let arena_slots = if tp_size <= 1 && slots > 1 { slots.min(crate::qwen35::MAX_BATCH_ROWS) } else { 0 };
    (
        kv_per_slot * (1 + arena_slots),
        state_per_bank * c1_state_slots + (state_per_bank / 2) * arena_slots * 2,
    )
}

/// Header-only footprint estimate (`< 5 ms`, zero weight reads).
pub fn estimate_hf_budget(
    dir: &Path,
    ctx: usize,
    slots: usize,
    tp_size: usize,
    bf16_mtp: bool,
) -> Result<Qwen35HfBudget> {
    let cfg = HfConfig::load(dir)?;
    let headers = scan_hf_headers(dir)?;
    let has_mtp = cfg.mtp_layers > 0 || headers.has_mtp();
    let mut weights_bytes = 0u64;
    for (name, hdr) in &headers.map {
        let elems: u64 = hdr.shape.iter().map(|&d| d as u64).product::<u64>();
        let dense_pack = hdr.shape.len() >= 2
            && (name.starts_with("mtp.") || name == "lm_head.weight")
            && matches!(hdr.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32);
        weights_bytes += if dense_pack {
            let cols = *hdr.shape.last().unwrap_or(&0) as u64;
            if !bf16_mtp && elems % 32 == 0 && cols % 32 == 0 {
                elems / 32 * 34
            } else {
                elems * 2
            }
        } else {
            elems * hdr.dtype.size_bytes() as u64
        };
    }
    let n_attn = cfg.is_recr.iter().filter(|&&r| !r).count();
    let n_gdn = cfg.n_layers - n_attn;
    let kv_per_slot = n_attn * ctx * 2 * cfg.head_count_kv * cfg.head_dim * 2;
    let n_state_slots = if has_mtp || tp_size <= 1 { 5usize } else { 1 };
    let conv_per = n_gdn * cfg.conv_dim() * (cfg.conv_kernel - 1) * 4;
    let gdn_per = n_gdn * cfg.n_head_v * cfg.d_state * cfg.d_state * 4;
    let (kv_bytes, state_bytes) = hf_arena_bytes(kv_per_slot, conv_per + gdn_per, n_state_slots, tp_size, slots);
    let (kv_bytes, state_bytes) = (kv_bytes as u64, state_bytes as u64);
    let prefix_slots = if n_state_slots >= 5 { 4usize } else { 1 };
    let fixed_bytes =
        (64u64 << 20) + (prefix_slots * (conv_per + gdn_per)) as u64 + (ctx * cfg.hidden * 2 * 8) as u64;
    Ok(Qwen35HfBudget {
        arch: cfg.arch,
        n_blocks: cfg.n_layers + usize::from(has_mtp),
        n_attn,
        n_gdn,
        hidden: cfg.hidden,
        has_mtp,
        weights_bytes,
        kv_bytes,
        state_bytes,
        fixed_bytes,
    })
}

// ---------------------------------------------------------------------------------------------
// HF tensor sources -> GGUF dims / permutations
// ---------------------------------------------------------------------------------------------

/// Map GGUF V-head index (`hv % nk` modulo layout) to HF grouped V-head index (`hk * rep + r`).
fn gdn_hf_from_gguf(hv_gguf: usize, nk: usize, nv: usize) -> usize {
    let rep = nv / nk;
    let hk = hv_gguf % nk;
    let r = hv_gguf / nk;
    hk * rep + r
}

fn identity_rows(rows: usize) -> Vec<(usize, usize)> {
    (0..rows).map(|r| (0, r)).collect()
}

fn gdn_qkv_row_map(nk: usize, nv: usize, ds: usize) -> Vec<(usize, usize)> {
    let kd = nk * ds;
    let mut m = Vec::with_capacity(2 * kd + nv * ds);
    for r in 0..2 * kd {
        m.push((0, r));
    }
    for hv in 0..nv {
        let src = gdn_hf_from_gguf(hv, nk, nv);
        for j in 0..ds {
            m.push((0, 2 * kd + src * ds + j));
        }
    }
    m
}

fn gdn_z_row_map(nk: usize, nv: usize, ds: usize) -> Vec<(usize, usize)> {
    let mut m = Vec::with_capacity(nv * ds);
    for hv in 0..nv {
        let src = gdn_hf_from_gguf(hv, nk, nv);
        for j in 0..ds {
            m.push((0, src * ds + j));
        }
    }
    m
}

fn gdn_head_row_map(nk: usize, nv: usize) -> Vec<(usize, usize)> {
    (0..nv).map(|hv| (0, gdn_hf_from_gguf(hv, nk, nv))).collect()
}

fn gdn_out_col_map(nk: usize, nv: usize) -> Vec<usize> {
    (0..nv).map(|hv| gdn_hf_from_gguf(hv, nk, nv)).collect()
}

fn gdn_conv_channel_map(nk: usize, nv: usize, ds: usize) -> Vec<usize> {
    let kd = nk * ds;
    let mut m = Vec::with_capacity(2 * kd + nv * ds);
    for c in 0..2 * kd {
        m.push(c);
    }
    for hv in 0..nv {
        let src = gdn_hf_from_gguf(hv, nk, nv);
        for j in 0..ds {
            m.push(2 * kd + src * ds + j);
        }
    }
    m
}

#[derive(Debug, Clone)]
enum SingleKind {
    Nvfp4 { weight: String, scale: String, gs: Vec<f32> },
    Fp8 { weight: String, scale: Option<Fp8Scales> },
    Dense { weight: String, dtype: Dtype },
}

#[derive(Debug, Clone)]
struct SingleSource {
    rows: usize,
    kind: SingleKind,
}

fn read_fp8_scale(
    st: &Safetensors,
    headers: &HfHeaders,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<Option<Fp8Scales>> {
    let name = format!("{prefix}.weight_scale");
    let Some(hdr) = headers.get(&name) else { return Ok(None) };
    let vals = st.read_f32(&hdr.raw).with_context(|| format!("read HF tensor {}", hdr.raw))?;
    let sh = hdr.shape.as_slice();
    if sh.is_empty() || (sh.len() == 1 && sh[0] == 1) {
        ensure!(vals.len() == 1, "{name}: scalar weight_scale has {} elements", vals.len());
        Ok(Some(Fp8Scales::Scalar(vals[0])))
    } else if (sh.len() == 1 && sh[0] == rows) || (sh.len() == 2 && sh[0] == rows && sh[1] == 1) {
        Ok(Some(Fp8Scales::PerChannel(vals)))
    } else if sh.len() == 2 {
        let n_rb = rows.div_ceil(128);
        let n_cb = cols.div_ceil(128);
        ensure!(
            sh[0] == n_rb && sh[1] == n_cb,
            "{name}: unsupported block weight_scale shape {:?} (expected [{n_rb}, {n_cb}])",
            hdr.shape
        );
        Ok(Some(Fp8Scales::Block { n_col_blocks: n_cb, vals }))
    } else {
        bail!("{name}: unsupported weight_scale shape {sh:?}")
    }
}

fn read_global_scale(
    st: &Safetensors,
    headers: &HfHeaders,
    prefix: &str,
    compressed_tensors: bool,
) -> Result<Vec<f32>> {
    let (name, label) = if compressed_tensors {
        (format!("{prefix}.weight_global_scale"), "weight_global_scale")
    } else {
        (format!("{prefix}.weight_scale_2"), "weight_scale_2")
    };
    let hdr = headers
        .get(&name)
        .with_context(|| format!("missing {name} for NVFP4 tensor {prefix}"))?;
    let raw = st.read_f32(&hdr.raw).with_context(|| format!("read HF tensor {}", hdr.raw))?;
    ensure!(!raw.is_empty(), "{name}: empty global scale");
    for &x in &raw {
        ensure!(x.is_finite() && x > 0.0, "invalid {label} {x} for {prefix} (must be finite and > 0)");
    }
    if compressed_tensors {
        Ok(raw.into_iter().map(|x| 1.0 / x).collect())
    } else {
        Ok(raw)
    }
}

fn resolve_nvfp4_parts(
    st: &Safetensors,
    headers: &HfHeaders,
    prefix: &str,
    compressed_tensors: bool,
) -> Result<SingleKind> {
    let wname = if compressed_tensors {
        format!("{prefix}.weight_packed")
    } else {
        format!("{prefix}.weight")
    };
    let sname = format!("{prefix}.weight_scale");
    let w_hdr = headers.require(&wname)?;
    let s_hdr = headers.require(&sname)?;
    ensure!(w_hdr.dtype == Dtype::U8, "{wname}: expected U8 NVFP4 codes, got {:?}", w_hdr.dtype);
    ensure!(s_hdr.dtype == Dtype::F8E4M3, "{sname}: expected F8_E4M3 NVFP4 scales, got {:?}", s_hdr.dtype);
    let gs = read_global_scale(st, headers, prefix, compressed_tensors)?;
    Ok(SingleKind::Nvfp4 {
        weight: w_hdr.raw.clone(),
        scale: s_hdr.raw.clone(),
        gs,
    })
}

/// Resolve a single 2D HF linear `[rows, cols]` (`modelopt` NVFP4, `compressed-tensors` NVFP4,
/// `FP8` with scalar/per-channel/block scales, or dense `BF16`/`F16`/`F32`).
fn resolve_linear_source(
    st: &Safetensors,
    headers: &HfHeaders,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<SingleSource> {
    let packed = format!("{prefix}.weight_packed");
    if headers.has(&packed) {
        ensure!(cols % 64 == 0, "{prefix}: NVFP4 cols {cols} must be a multiple of 64");
        expect_shape(headers.require(&packed)?, &packed, &[rows, cols / 2])?;
        expect_shape(headers.require(&format!("{prefix}.weight_scale"))?, &format!("{prefix}.weight_scale"), &[rows, cols / 16])?;
        return Ok(SingleSource {
            rows,
            kind: resolve_nvfp4_parts(st, headers, prefix, true)?,
        });
    }
    let wname = format!("{prefix}.weight");
    let w_hdr = headers
        .get(&wname)
        .with_context(|| format!("missing HF tensor {wname} or {packed}"))?;
    let kind = match w_hdr.dtype {
        Dtype::U8 => {
            ensure!(cols % 64 == 0, "{prefix}: NVFP4 cols {cols} must be a multiple of 64");
            expect_shape(w_hdr, &wname, &[rows, cols / 2])?;
            expect_shape(headers.require(&format!("{prefix}.weight_scale"))?, &format!("{prefix}.weight_scale"), &[rows, cols / 16])?;
            resolve_nvfp4_parts(st, headers, prefix, false)?
        }
        Dtype::F8E4M3 => {
            expect_shape(w_hdr, &wname, &[rows, cols])?;
            let scale = read_fp8_scale(st, headers, prefix, rows, cols)?;
            SingleKind::Fp8 { weight: w_hdr.raw.clone(), scale }
        }
        d @ (Dtype::Bf16 | Dtype::F16 | Dtype::F32) => {
            expect_shape(w_hdr, &wname, &[rows, cols])?;
            SingleKind::Dense { weight: w_hdr.raw.clone(), dtype: d }
        }
        other => bail!("{wname}: unsupported linear dtype {other:?}"),
    };
    Ok(SingleSource { rows, kind })
}

/// Resolve a 3D stacked HF linear `[experts, rows_per, cols]` (e.g. `mtp.layers.0.mlp.experts.*`).
fn resolve_stacked_source(
    st: &Safetensors,
    headers: &HfHeaders,
    prefix: &str,
    experts: usize,
    rows_per: usize,
    cols: usize,
) -> Result<SingleSource> {
    let rows = experts * rows_per;
    let packed = format!("{prefix}.weight_packed");
    if headers.has(&packed) {
        ensure!(cols % 64 == 0, "{prefix}: NVFP4 cols {cols} must be a multiple of 64");
        expect_shape(headers.require(&packed)?, &packed, &[experts, rows_per, cols / 2])?;
        expect_shape(
            headers.require(&format!("{prefix}.weight_scale"))?,
            &format!("{prefix}.weight_scale"),
            &[experts, rows_per, cols / 16],
        )?;
        return Ok(SingleSource {
            rows,
            kind: resolve_nvfp4_parts(st, headers, prefix, true)?,
        });
    }
    // Some checkpoints (e.g. `nvidia/Qwen3.6-35B-A3B-NVFP4` MTP) name the 3D stack without a
    // `.weight` suffix (`experts.gate_up_proj`).
    let (wname, w_hdr) = if headers.has(&format!("{prefix}.weight")) {
        let n = format!("{prefix}.weight");
        let hdr = headers.require(&n)?;
        (n, hdr)
    } else {
        let hdr = headers
            .get(prefix)
            .with_context(|| format!("missing HF tensor {prefix}.weight, {prefix} or {packed}"))?;
        (prefix.to_string(), hdr)
    };
    let kind = match w_hdr.dtype {
        Dtype::U8 => {
            ensure!(cols % 64 == 0, "{prefix}: NVFP4 cols {cols} must be a multiple of 64");
            expect_shape(w_hdr, &wname, &[experts, rows_per, cols / 2])?;
            expect_shape(
                headers.require(&format!("{prefix}.weight_scale"))?,
                &format!("{prefix}.weight_scale"),
                &[experts, rows_per, cols / 16],
            )?;
            resolve_nvfp4_parts(st, headers, prefix, false)?
        }
        Dtype::F8E4M3 => {
            expect_shape(w_hdr, &wname, &[experts, rows_per, cols])?;
            let scale = read_fp8_scale(st, headers, prefix, rows, cols)?;
            SingleKind::Fp8 { weight: w_hdr.raw.clone(), scale }
        }
        d @ (Dtype::Bf16 | Dtype::F16 | Dtype::F32) => {
            expect_shape(w_hdr, &wname, &[experts, rows_per, cols])?;
            SingleKind::Dense { weight: w_hdr.raw.clone(), dtype: d }
        }
        other => bail!("{wname}: unsupported linear dtype {other:?}"),
    };
    Ok(SingleSource { rows, kind })
}

#[derive(Debug)]
struct PreparedMatrix {
    out_name: String,
    dims: Vec<u64>, // GGUF dims `[cols, rows_per, (experts)]`
    sources: Vec<SingleSource>,
    row_map: Vec<(usize, usize)>,
    col_head_map: Option<Vec<usize>>,
    canonical: Canonical,
    nvfp4_scale: Option<Vec<f32>>,
}

impl PreparedMatrix {
    fn new(
        out_name: String,
        dims: Vec<u64>,
        experts: usize,
        sources: Vec<SingleSource>,
        row_map: Vec<(usize, usize)>,
        col_head_map: Option<Vec<usize>>,
        dense_q8: bool,
    ) -> Result<Self> {
        ensure!(!sources.is_empty() && !row_map.is_empty(), "{out_name}: empty matrix plan");
        let cols = dims[0] as usize;
        for &(si, sr) in &row_map {
            ensure!(si < sources.len(), "{out_name}: row_map source {si} out of range");
            ensure!(sr < sources[si].rows, "{out_name}: row_map row {sr} >= {}", sources[si].rows);
        }
        let all_nvfp4 = sources.iter().all(|s| matches!(s.kind, SingleKind::Nvfp4 { .. }));
        let all_fp8 = sources.iter().all(|s| matches!(s.kind, SingleKind::Fp8 { .. }));
        let all_dense = sources.iter().all(|s| matches!(s.kind, SingleKind::Dense { .. }));
        let (canonical, nvfp4_scale) = if all_nvfp4 {
            ensure!(cols % 64 == 0, "{out_name}: NVFP4 cols {cols} must be a multiple of 64");
            let scale = if sources.len() == 1 {
                let SingleKind::Nvfp4 { gs, .. } = &sources[0].kind else { unreachable!() };
                ensure!(
                    gs.len() == 1 || gs.len() == experts,
                    "{out_name}: NVFP4 global scale len {} must be 1 or {experts}",
                    gs.len()
                );
                gs.clone()
            } else {
                ensure!(sources.len() == experts, "{out_name}: {} per-expert sources != {experts}", sources.len());
                let mut out = Vec::with_capacity(experts);
                for s in &sources {
                    let SingleKind::Nvfp4 { gs, .. } = &s.kind else { unreachable!() };
                    ensure!(gs.len() == 1, "{out_name}: per-expert NVFP4 source must have scalar global scale (got {})", gs.len());
                    out.push(gs[0]);
                }
                out
            };
            (Canonical::Nvfp4, Some(scale))
        } else if all_fp8 {
            (if cols % 32 == 0 { Canonical::Q8 } else { Canonical::Bf16 }, None)
        } else if all_dense {
            (if dense_q8 && cols % 32 == 0 { Canonical::Q8 } else { Canonical::Bf16 }, None)
        } else {
            bail!("{out_name}: mixed HF quantization families across sources");
        };
        if col_head_map.is_some() {
            ensure!(cols % 128 == 0, "{out_name}: permuted cols {cols} must be a multiple of 128");
            ensure!(
                col_head_map.as_ref().is_some_and(|m| m.len() == cols / 128),
                "{out_name}: col_head_map length mismatch"
            );
        }
        Ok(Self { out_name, dims, sources, row_map, col_head_map, canonical, nvfp4_scale })
    }
}

#[derive(Debug)]
struct ConvertedMatrix {
    codes: Vec<u8>,
    params: Vec<u8>,
}

fn convert_prepared_matrix(st: &Safetensors, p: &PreparedMatrix) -> Result<ConvertedMatrix> {
    let cols = p.dims[0] as usize;
    let rows = p.row_map.len();
    let be = p.canonical.block_elems() as usize;
    ensure!(cols % be == 0, "{}: cols {cols} % {be} != 0", p.out_name);
    let blocks_per_row = cols / be;
    let n_blocks = rows * blocks_per_row;
    match p.canonical {
        Canonical::Nvfp4 => {
            let mut codes = vec![0u8; n_blocks * 32];
            let mut params = vec![0u8; n_blocks * 4];
            let blocks_per_row = cols / 64;
            for (r, &(si, sr)) in p.row_map.iter().enumerate() {
                let SingleKind::Nvfp4 { weight, scale, .. } = &p.sources[si].kind else {
                    bail!("{}: expected NVFP4 source", p.out_name)
                };
                let (_, w_raw) = st.raw(weight).with_context(|| format!("read HF tensor {weight}"))?;
                let (_, s_raw) = st.raw(scale).with_context(|| format!("read HF tensor {scale}"))?;
                let w_row_len = cols / 2;
                let s_row_len = cols / 16;
                ensure!(w_raw.len() >= (sr + 1) * w_row_len, "{weight}: truncated row {sr}");
                ensure!(s_raw.len() >= (sr + 1) * s_row_len, "{scale}: truncated row {sr}");
                let w_row = &w_raw[sr * w_row_len..(sr + 1) * w_row_len];
                let s_row = &s_raw[sr * s_row_len..(sr + 1) * s_row_len];
                for g_out in 0..cols / 16 {
                    let g_src = match &p.col_head_map {
                        Some(m) => m[g_out / 8] * 8 + (g_out % 8),
                        None => g_out,
                    };
                    let b = r * blocks_per_row + g_out / 4;
                    let gg = g_out % 4;
                    params[b * 4 + gg] = s_row[g_src] & 0x7F;
                    let pg = &w_row[g_src * 8..g_src * 8 + 8];
                    let dst = &mut codes[b * 32 + gg * 8..b * 32 + gg * 8 + 8];
                    for j in 0..8 {
                        let sh = (j & 1) * 4;
                        let e_lo = (pg[j / 2] >> sh) & 0x0F;
                        let e_hi = (pg[4 + j / 2] >> sh) & 0x0F;
                        dst[j] = e_lo | (e_hi << 4);
                    }
                }
            }
            Ok(ConvertedMatrix { codes, params })
        }
        Canonical::Q8 | Canonical::Bf16 => {
            let q8 = p.canonical == Canonical::Q8;
            let mut codes = Vec::new();
            let mut params = Vec::new();
            let mut row_f = vec![0.0f32; cols];
            let mut row_perm = if p.col_head_map.is_some() { vec![0.0f32; cols] } else { Vec::new() };
            let mut qbuf = if q8 { vec![0u8; (cols / 32) * 34] } else { Vec::new() };
            if q8 {
                codes.reserve(rows * cols);
                params.reserve(rows * (cols / 32) * 2);
            } else {
                codes.reserve(rows * cols * 2);
            }
            for (r, &(si, sr)) in p.row_map.iter().enumerate() {
                let _ = r;
                let src = &p.sources[si];
                decode_row_any(st, src, sr, cols, &mut row_f)?;
                let vals: &[f32] = if let Some(m) = &p.col_head_map {
                    for c in 0..cols {
                        row_perm[c] = row_f[m[c / 128] * 128 + (c % 128)];
                    }
                    &row_perm
                } else {
                    &row_f
                };
                if q8 {
                    pack_f32_to_q8_0_row(vals, &mut qbuf);
                    for blk in qbuf.chunks_exact(34) {
                        params.extend_from_slice(&blk[0..2]);
                        codes.extend_from_slice(&blk[2..34]);
                    }
                } else {
                    for &v in vals {
                        codes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                    }
                }
            }
            Ok(ConvertedMatrix { codes, params })
        }
        other => bail!("{}: unsupported sidecar canonical {}", p.out_name, other.name()),
    }
}

/// Decode one HF row for any source family (`FP8` scalar/per-channel/block, dense, etc.).
fn decode_row_any(st: &Safetensors, src: &SingleSource, row: usize, cols: usize, out: &mut [f32]) -> Result<()> {
    match &src.kind {
        SingleKind::Fp8 { weight, scale } => {
            let (_, raw) = st.raw(weight).with_context(|| format!("read HF tensor {weight}"))?;
            let bytes = &raw[row * cols..(row + 1) * cols];
            match scale {
                None => {
                    for (o, &b) in out.iter_mut().zip(bytes) {
                        *o = fp8_e4m3_to_f32(b);
                    }
                }
                Some(Fp8Scales::Scalar(s)) => {
                    for (o, &b) in out.iter_mut().zip(bytes) {
                        *o = fp8_e4m3_to_f32(b) * s;
                    }
                }
                Some(Fp8Scales::PerChannel(vals)) => {
                    let s = vals[row];
                    for (o, &b) in out.iter_mut().zip(bytes) {
                        *o = fp8_e4m3_to_f32(b) * s;
                    }
                }
                Some(Fp8Scales::Block { n_col_blocks, vals }) => {
                    let rb = row / 128;
                    for (c, &b) in bytes.iter().enumerate() {
                        let s = vals[rb * n_col_blocks + c / 128];
                        out[c] = fp8_e4m3_to_f32(b) * s;
                    }
                }
            }
            Ok(())
        }
        SingleKind::Dense { weight, dtype } => {
            let (_, raw) = st.raw(weight).with_context(|| format!("read HF tensor {weight}"))?;
            let esize = dtype.size_bytes();
            let bytes = &raw[row * cols * esize..(row + 1) * cols * esize];
            match dtype {
                Dtype::Bf16 => {
                    for (c, ch) in bytes.chunks_exact(2).enumerate() {
                        out[c] = bf16::from_le_bytes([ch[0], ch[1]]).to_f32();
                    }
                }
                Dtype::F16 => {
                    for (c, ch) in bytes.chunks_exact(2).enumerate() {
                        out[c] = f16::from_le_bytes([ch[0], ch[1]]).to_f32();
                    }
                }
                Dtype::F32 => {
                    for (c, ch) in bytes.chunks_exact(4).enumerate() {
                        out[c] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    }
                }
                other => bail!("{weight}: unsupported dense dtype {other:?}"),
            }
            Ok(())
        }
        SingleKind::Nvfp4 { .. } => bail!("internal error: NVFP4 source passed to decode_row_any"),
    }
}

// ---------------------------------------------------------------------------------------------
// GGUF metadata + plan
// ---------------------------------------------------------------------------------------------

struct KvBuf {
    buf: Vec<u8>,
    n: u64,
}

impl KvBuf {
    fn new() -> Self {
        Self { buf: Vec::new(), n: 0 }
    }
    fn put_str_raw(&mut self, s: &str) {
        self.buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn str(&mut self, k: &str, v: &str) {
        self.put_str_raw(k);
        self.buf.extend_from_slice(&8u32.to_le_bytes());
        self.put_str_raw(v);
        self.n += 1;
    }
    fn u32(&mut self, k: &str, v: u32) {
        self.put_str_raw(k);
        self.buf.extend_from_slice(&4u32.to_le_bytes());
        self.buf.extend_from_slice(&v.to_le_bytes());
        self.n += 1;
    }
    fn f32(&mut self, k: &str, v: f32) {
        self.put_str_raw(k);
        self.buf.extend_from_slice(&6u32.to_le_bytes());
        self.buf.extend_from_slice(&v.to_le_bytes());
        self.n += 1;
    }
    fn bool_array(&mut self, k: &str, vals: &[bool]) {
        self.put_str_raw(k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&7u32.to_le_bytes());
        self.buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            self.buf.push(u8::from(b));
        }
        self.n += 1;
    }
}

fn gguf_ty_id(t: GgufType) -> u32 {
    match t {
        GgufType::F32 => 0,
        GgufType::Q8_0 => 8,
        GgufType::Bf16 => 30,
        GgufType::Nvfp4 => 40,
        other => panic!("unsupported cache GGUF tensor type {}", other.name()),
    }
}

struct GgufPlan {
    name: String,
    dims: Vec<u64>,
    ty: GgufType,
    payload_len: Option<usize>,
    offset: u64,
}

enum Op {
    GgufF32 { name: String, vals: Vec<f32> },
    Embed { raw: String, rows: usize, cols: usize, dtype: Dtype },
    Matrix(PreparedMatrix),
}

struct Plan {
    kv: KvBuf,
    gguf_plans: Vec<GgufPlan>,
    sidecar: Vec<(String, Canonical, Vec<u64>)>,
    ops: Vec<Op>,
}

struct Planner<'a> {
    st: &'a Safetensors,
    h: &'a HfHeaders,
    cfg: &'a HfConfig,
    bf16_mtp: bool,
    fp_hex: &'a str,
}

impl<'a> Planner<'a> {
    fn add_gguf_f32(&mut self, plan: &mut Plan, name: &str, dims: Vec<u64>, vals: Vec<f32>) {
        plan.gguf_plans.push(GgufPlan {
            name: name.to_string(),
            dims,
            ty: GgufType::F32,
            payload_len: Some(vals.len() * 4),
            offset: 0,
        });
        plan.ops.push(Op::GgufF32 { name: name.to_string(), vals });
    }

    fn add_norm(&mut self, plan: &mut Plan, gguf_name: &str, hf_norm: &str, fold_one: bool, dim: usize) -> Result<()> {
        let hdr = self.h.require(hf_norm)?;
        expect_shape(hdr, hf_norm, &[dim])?;
        let raw = self.st.read_f32(&hdr.raw).with_context(|| format!("read HF tensor {}", hdr.raw))?;
        ensure!(raw.len() == dim, "{hf_norm}: expected {dim} elements, got {}", raw.len());
        let vals: Vec<f32> = if fold_one {
            raw.into_iter().map(|w| (1.0f64 + w as f64) as f32).collect()
        } else {
            raw
        };
        self.add_gguf_f32(plan, gguf_name, vec![dim as u64], vals);
        Ok(())
    }

    fn add_gguf_only_descriptor(&self, plan: &mut Plan, name: &str, dims: Vec<u64>, ty: GgufType) {
        plan.gguf_plans.push(GgufPlan {
            name: name.to_string(),
            dims,
            ty,
            payload_len: None,
            offset: 0,
        });
    }

    fn add_matrix(
        &mut self,
        plan: &mut Plan,
        out_name: &str,
        dims: Vec<u64>,
        experts: usize,
        sources: Vec<SingleSource>,
        row_map: Vec<(usize, usize)>,
        col_head_map: Option<Vec<usize>>,
        dense_q8: bool,
    ) -> Result<()> {
        let prepared = PreparedMatrix::new(
            out_name.to_string(),
            dims.clone(),
            experts,
            sources,
            row_map,
            col_head_map,
            dense_q8,
        )?;
        let gguf_ty = match prepared.canonical {
            Canonical::Nvfp4 => GgufType::Nvfp4,
            Canonical::Q8 => GgufType::Q8_0,
            Canonical::Bf16 => GgufType::Bf16,
            other => bail!("{out_name}: unsupported canonical {}", other.name()),
        };
        self.add_gguf_only_descriptor(plan, out_name, dims.clone(), gguf_ty);
        plan.sidecar.push((out_name.to_string(), prepared.canonical, dims));
        if let Some(scale) = &prepared.nvfp4_scale {
            let stem = out_name.strip_suffix(".weight").unwrap_or(out_name);
            let scale_name = format!("{stem}.scale");
            self.add_gguf_f32(plan, &scale_name, vec![scale.len() as u64], scale.clone());
        }
        plan.ops.push(Op::Matrix(prepared));
        Ok(())
    }

    fn add_embed(&mut self, plan: &mut Plan, raw: &str, rows: usize, cols: usize, dtype: Dtype) -> Result<()> {
        plan.gguf_plans.push(GgufPlan {
            name: "token_embd.weight".to_string(),
            dims: vec![cols as u64, rows as u64],
            ty: GgufType::Bf16,
            payload_len: Some(rows * cols * 2),
            offset: 0,
        });
        plan.ops.push(Op::Embed { raw: raw.to_string(), rows, cols, dtype });
        Ok(())
    }

    fn plan_linear_block(&mut self, plan: &mut Plan, hf_prefix: &str, gguf_name: &str, rows: usize, cols: usize, dense_q8: bool) -> Result<()> {
        let src = resolve_linear_source(self.st, self.h, hf_prefix, rows, cols)?;
        self.add_matrix(plan, gguf_name, vec![cols as u64, rows as u64], 1, vec![src], identity_rows(rows), None, dense_q8)
    }

    fn plan_dense_mlp(&mut self, plan: &mut Plan, hf_mlp: &str, gguf_pfx: &str, dense_q8: bool) -> Result<()> {
        let h = self.cfg.hidden;
        let nff = self.cfg.n_ff_dense;
        self.plan_linear_block(plan, &format!("{hf_mlp}.gate_proj"), &format!("{gguf_pfx}.ffn_gate.weight"), nff, h, dense_q8)?;
        self.plan_linear_block(plan, &format!("{hf_mlp}.up_proj"), &format!("{gguf_pfx}.ffn_up.weight"), nff, h, dense_q8)?;
        self.plan_linear_block(plan, &format!("{hf_mlp}.down_proj"), &format!("{gguf_pfx}.ffn_down.weight"), h, nff, dense_q8)?;
        Ok(())
    }

    fn add_routed_experts(
        &mut self,
        plan: &mut Plan,
        hf_experts: &str,
        gguf_pfx: &str,
        dense_q8: bool,
    ) -> Result<()> {
        let (ne, inter, h) = (self.cfg.n_experts, self.cfg.n_ff_exp, self.cfg.hidden);
        let probe = format!("{hf_experts}.0.gate_proj.weight");
        let (gate_sources, up_sources, down_sources, gate_map, up_map, down_map) = if self.h.has(&probe)
            || self.h.has(&format!("{hf_experts}.0.gate_proj.weight_packed"))
        {
            let mut gs = Vec::with_capacity(ne);
            let mut us = Vec::with_capacity(ne);
            let mut ds = Vec::with_capacity(ne);
            for e in 0..ne {
                gs.push(resolve_linear_source(self.st, self.h, &format!("{hf_experts}.{e}.gate_proj"), inter, h)?);
                us.push(resolve_linear_source(self.st, self.h, &format!("{hf_experts}.{e}.up_proj"), inter, h)?);
                ds.push(resolve_linear_source(self.st, self.h, &format!("{hf_experts}.{e}.down_proj"), h, inter)?);
            }
            let mut gmap = Vec::with_capacity(ne * inter);
            let mut umap = Vec::with_capacity(ne * inter);
            let mut dmap = Vec::with_capacity(ne * h);
            for e in 0..ne {
                for r in 0..inter {
                    gmap.push((e, r));
                    umap.push((e, r));
                }
                for r in 0..h {
                    dmap.push((e, r));
                }
            }
            (gs, us, ds, gmap, umap, dmap)
        } else if self.h.has(&format!("{hf_experts}.gate_up_proj.weight"))
            || self.h.has(&format!("{hf_experts}.gate_up_proj.weight_packed"))
            || self.h.has(&format!("{hf_experts}.gate_up_proj"))
        {
            let gu = resolve_stacked_source(self.st, self.h, &format!("{hf_experts}.gate_up_proj"), ne, 2 * inter, h)?;
            let dn = resolve_stacked_source(self.st, self.h, &format!("{hf_experts}.down_proj"), ne, h, inter)?;
            let mut gmap = Vec::with_capacity(ne * inter);
            let mut umap = Vec::with_capacity(ne * inter);
            for e in 0..ne {
                for r in 0..inter {
                    gmap.push((0, e * 2 * inter + r));
                    umap.push((0, e * 2 * inter + inter + r));
                }
            }
            let dmap = identity_rows(ne * h);
            (vec![gu.clone()], vec![gu], vec![dn], gmap, umap, dmap)
        } else {
            bail!("missing MoE expert tensors under {hf_experts}");
        };
        self.add_matrix(
            plan,
            &format!("{gguf_pfx}.ffn_gate_exps.weight"),
            vec![h as u64, inter as u64, ne as u64],
            ne,
            gate_sources,
            gate_map,
            None,
            dense_q8,
        )?;
        self.add_matrix(
            plan,
            &format!("{gguf_pfx}.ffn_up_exps.weight"),
            vec![h as u64, inter as u64, ne as u64],
            ne,
            up_sources,
            up_map,
            None,
            dense_q8,
        )?;
        self.add_matrix(
            plan,
            &format!("{gguf_pfx}.ffn_down_exps.weight"),
            vec![inter as u64, h as u64, ne as u64],
            ne,
            down_sources,
            down_map,
            None,
            dense_q8,
        )?;
        Ok(())
    }

    fn plan_moe_mlp(&mut self, plan: &mut Plan, hf_mlp: &str, gguf_pfx: &str, dense_q8: bool) -> Result<()> {
        let (ne, sh, h) = (self.cfg.n_experts, self.cfg.n_ff_shexp, self.cfg.hidden);
        // Router + shared-expert gate.
        let router = resolve_linear_source(self.st, self.h, &format!("{hf_mlp}.gate"), ne, h)?;
        self.add_matrix(
            plan,
            &format!("{gguf_pfx}.ffn_gate_inp.weight"),
            vec![h as u64, ne as u64],
            1,
            vec![router],
            identity_rows(ne),
            None,
            false,
        )?;
        let sg_name = format!("{hf_mlp}.shared_expert_gate");
        let sg_hdr = self.h.require(&format!("{sg_name}.weight"))?;
        expect_shape(sg_hdr, &format!("{sg_name}.weight"), &[1, h])?;
        let sg = self.st.read_f32(&sg_hdr.raw).with_context(|| format!("read HF tensor {}", sg_hdr.raw))?;
        ensure!(sg.len() == h, "{sg_name}: expected {h} elements, got {}", sg.len());
        self.add_gguf_f32(plan, &format!("{gguf_pfx}.ffn_gate_inp_shexp.weight"), vec![h as u64], sg);
        // Shared expert.
        self.plan_linear_block(plan, &format!("{hf_mlp}.shared_expert.gate_proj"), &format!("{gguf_pfx}.ffn_gate_shexp.weight"), sh, h, dense_q8)?;
        self.plan_linear_block(plan, &format!("{hf_mlp}.shared_expert.up_proj"), &format!("{gguf_pfx}.ffn_up_shexp.weight"), sh, h, dense_q8)?;
        self.plan_linear_block(plan, &format!("{hf_mlp}.shared_expert.down_proj"), &format!("{gguf_pfx}.ffn_down_shexp.weight"), h, sh, dense_q8)?;
        // Routed experts.
        self.add_routed_experts(plan, &format!("{hf_mlp}.experts"), gguf_pfx, dense_q8)
    }

    fn plan_trunk_layer(&mut self, plan: &mut Plan, i: usize) -> Result<()> {
        let cfg = self.cfg;
        let h = cfg.hidden;
        let hf = |s: &str| format!("model.layers.{i}.{s}");
        let gg = |s: &str| format!("blk.{i}.{s}");
        self.add_norm(plan, &gg("attn_norm.weight"), &hf("input_layernorm.weight"), true, h)?;
        if cfg.is_recr[i] {
            let (nk, nv, ds) = (cfg.n_group, cfg.n_head_v, cfg.d_state);
            let vd = cfg.val_dim();
            let cd = cfg.conv_dim();
            let qkv = resolve_linear_source(self.st, self.h, &hf("linear_attn.in_proj_qkv"), cd, h)?;
            self.add_matrix(
                plan,
                &gg("attn_qkv.weight"),
                vec![h as u64, cd as u64],
                1,
                vec![qkv],
                gdn_qkv_row_map(nk, nv, ds),
                None,
                false,
            )?;
            let z = resolve_linear_source(self.st, self.h, &hf("linear_attn.in_proj_z"), vd, h)?;
            self.add_matrix(
                plan,
                &gg("attn_gate.weight"),
                vec![h as u64, vd as u64],
                1,
                vec![z],
                gdn_z_row_map(nk, nv, ds),
                None,
                false,
            )?;
            for (hf_part, gg_part) in [("in_proj_b", "ssm_beta"), ("in_proj_a", "ssm_alpha")] {
                let src = resolve_linear_source(self.st, self.h, &hf(&format!("linear_attn.{hf_part}")), nv, h)?;
                self.add_matrix(
                    plan,
                    &gg(&format!("{gg_part}.weight")),
                    vec![h as u64, nv as u64],
                    1,
                    vec![src],
                    gdn_head_row_map(nk, nv),
                    None,
                    false,
                )?;
            }
            let conv_hdr = self.h.require(&hf("linear_attn.conv1d.weight"))?;
            let ck = cfg.conv_kernel;
            ensure!(
                conv_hdr.shape == vec![cd, 1, ck] || conv_hdr.shape == vec![cd, ck],
                "{}: unexpected conv1d shape {:?} (expected [{cd}, 1, {ck}])",
                conv_hdr.raw,
                conv_hdr.shape
            );
            let conv_vals = self.st.read_f32(&conv_hdr.raw).with_context(|| format!("read HF tensor {}", conv_hdr.raw))?;
            ensure!(conv_vals.len() == cd * ck, "{}: expected {} elements", conv_hdr.raw, cd * ck);
            let chan_map = gdn_conv_channel_map(nk, nv, ds);
            let mut conv_out = Vec::with_capacity(cd * ck);
            for c_out in 0..cd {
                let c_src = chan_map[c_out];
                conv_out.extend_from_slice(&conv_vals[c_src * ck..(c_src + 1) * ck]);
            }
            self.add_gguf_f32(plan, &gg("ssm_conv1d.weight"), vec![ck as u64, cd as u64], conv_out);
            let dt_hdr = self.h.require(&hf("linear_attn.dt_bias"))?;
            expect_shape(dt_hdr, &dt_hdr.raw, &[nv])?;
            let dt = self.st.read_f32(&dt_hdr.raw).with_context(|| format!("read HF tensor {}", dt_hdr.raw))?;
            let dt_out: Vec<f32> = (0..nv).map(|hv| dt[gdn_hf_from_gguf(hv, nk, nv)]).collect();
            self.add_gguf_f32(plan, &gg("ssm_dt.bias"), vec![nv as u64], dt_out);
            let alog_hdr = self.h.require(&hf("linear_attn.A_log"))?;
            expect_shape(alog_hdr, &alog_hdr.raw, &[nv])?;
            let alog = self.st.read_f32(&alog_hdr.raw).with_context(|| format!("read HF tensor {}", alog_hdr.raw))?;
            let a_out: Vec<f32> = (0..nv)
                .map(|hv| (-(alog[gdn_hf_from_gguf(hv, nk, nv)] as f64).exp()) as f32)
                .collect();
            self.add_gguf_f32(plan, &gg("ssm_a"), vec![nv as u64], a_out);
            self.add_norm(plan, &gg("ssm_norm.weight"), &hf("linear_attn.norm.weight"), false, ds)?;
            let out_proj = resolve_linear_source(self.st, self.h, &hf("linear_attn.out_proj"), h, vd)?;
            self.add_matrix(
                plan,
                &gg("ssm_out.weight"),
                vec![vd as u64, h as u64],
                1,
                vec![out_proj],
                identity_rows(h),
                Some(gdn_out_col_map(nk, nv)),
                false,
            )?;
        } else {
            let (nh, nkv, hd) = (cfg.head_count, cfg.head_count_kv, cfg.head_dim);
            self.plan_linear_block(plan, &hf("self_attn.q_proj"), &gg("attn_q.weight"), 2 * nh * hd, h, false)?;
            self.plan_linear_block(plan, &hf("self_attn.k_proj"), &gg("attn_k.weight"), nkv * hd, h, false)?;
            self.plan_linear_block(plan, &hf("self_attn.v_proj"), &gg("attn_v.weight"), nkv * hd, h, false)?;
            self.plan_linear_block(plan, &hf("self_attn.o_proj"), &gg("attn_output.weight"), h, nh * hd, false)?;
            self.add_norm(plan, &gg("attn_q_norm.weight"), &hf("self_attn.q_norm.weight"), true, hd)?;
            self.add_norm(plan, &gg("attn_k_norm.weight"), &hf("self_attn.k_norm.weight"), true, hd)?;
        }
        self.add_norm(plan, &gg("post_attention_norm.weight"), &hf("post_attention_layernorm.weight"), true, h)?;
        if cfg.is_moe {
            self.plan_moe_mlp(plan, &hf("mlp"), &format!("blk.{i}"), false)?;
        } else {
            self.plan_dense_mlp(plan, &hf("mlp"), &format!("blk.{i}"), false)?;
        }
        Ok(())
    }

    fn plan_mtp(&mut self, plan: &mut Plan, mi: usize) -> Result<()> {
        let cfg = self.cfg;
        let h = cfg.hidden;
        let (nh, nkv, hd) = (cfg.head_count, cfg.head_count_kv, cfg.head_dim);
        let mtp = self.bf16_mtp;
        self.add_norm(plan, &format!("blk.{mi}.nextn.enorm.weight"), "mtp.pre_fc_norm_embedding.weight", true, h)?;
        self.add_norm(plan, &format!("blk.{mi}.nextn.hnorm.weight"), "mtp.pre_fc_norm_hidden.weight", true, h)?;
        // `mtp.fc` HF `[h, 2h]` -> GGUF `nextn.eh_proj.weight` `[2h, h]`.
        self.plan_linear_block(plan, "mtp.fc", &format!("blk.{mi}.nextn.eh_proj.weight"), h, 2 * h, !mtp)?;
        self.add_norm(plan, &format!("blk.{mi}.nextn.shared_head_norm.weight"), "mtp.norm.weight", true, h)?;
        self.add_norm(plan, &format!("blk.{mi}.attn_norm.weight"), "mtp.layers.0.input_layernorm.weight", true, h)?;
        self.plan_linear_block(plan, "mtp.layers.0.self_attn.q_proj", &format!("blk.{mi}.attn_q.weight"), 2 * nh * hd, h, !mtp)?;
        self.plan_linear_block(plan, "mtp.layers.0.self_attn.k_proj", &format!("blk.{mi}.attn_k.weight"), nkv * hd, h, !mtp)?;
        self.plan_linear_block(plan, "mtp.layers.0.self_attn.v_proj", &format!("blk.{mi}.attn_v.weight"), nkv * hd, h, !mtp)?;
        self.plan_linear_block(plan, "mtp.layers.0.self_attn.o_proj", &format!("blk.{mi}.attn_output.weight"), h, nh * hd, !mtp)?;
        self.add_norm(plan, &format!("blk.{mi}.attn_q_norm.weight"), "mtp.layers.0.self_attn.q_norm.weight", true, hd)?;
        self.add_norm(plan, &format!("blk.{mi}.attn_k_norm.weight"), "mtp.layers.0.self_attn.k_norm.weight", true, hd)?;
        self.add_norm(plan, &format!("blk.{mi}.post_attention_norm.weight"), "mtp.layers.0.post_attention_layernorm.weight", true, h)?;
        let mlp = "mtp.layers.0.mlp";
        if self.h.has(&format!("{mlp}.gate_proj.weight")) || self.h.has(&format!("{mlp}.gate_proj.weight_packed")) {
            self.plan_dense_mlp(plan, mlp, &format!("blk.{mi}"), !mtp)?;
        } else {
            self.plan_moe_mlp(plan, mlp, &format!("blk.{mi}"), !mtp)?;
        }
        Ok(())
    }

    fn build_plan(&mut self) -> Result<Plan> {
        let cfg = self.cfg;
        let mut plan = Plan {
            kv: KvBuf::new(),
            gguf_plans: Vec::new(),
            sidecar: Vec::new(),
            ops: Vec::new(),
        };
        let arch = cfg.arch;
        let have_mtp = cfg.mtp_layers > 0 || self.h.has_mtp();
        ensure!(cfg.mtp_layers <= 1, "Qwen35 supports at most 1 embedded MTP layer (got {})", cfg.mtp_layers);
        let nextn = usize::from(have_mtp);
        let block_count = cfg.n_layers + nextn;
        let mut is_recr = cfg.is_recr.clone();
        is_recr.resize(block_count, false);

        plan.kv.str("general.architecture", arch);
        plan.kv.str("general.name", "LunaticQwen35HF");
        plan.kv.u32(&format!("{arch}.block_count"), block_count as u32);
        plan.kv.u32(&format!("{arch}.nextn_predict_layers"), nextn as u32);
        plan.kv.u32(&format!("{arch}.embedding_length"), cfg.hidden as u32);
        plan.kv.u32(&format!("{arch}.attention.head_count"), cfg.head_count as u32);
        plan.kv.u32(&format!("{arch}.attention.head_count_kv"), cfg.head_count_kv as u32);
        plan.kv.u32(&format!("{arch}.attention.key_length"), cfg.head_dim as u32);
        plan.kv.u32(&format!("{arch}.attention.value_length"), cfg.head_dim as u32);
        plan.kv.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), cfg.rms_eps);
        plan.kv.bool_array(&format!("{arch}.attention.recurrent_layers"), &is_recr);
        plan.kv.u32(&format!("{arch}.full_attention_interval"), cfg.full_attn_interval as u32);
        plan.kv.u32(&format!("{arch}.rope.dimension_count"), cfg.rope_dims as u32);
        plan.kv.f32(&format!("{arch}.rope.freq_base"), cfg.rope_theta);
        plan.kv.u32(&format!("{arch}.ssm.inner_size"), cfg.val_dim() as u32);
        plan.kv.u32(&format!("{arch}.ssm.state_size"), cfg.d_state as u32);
        plan.kv.u32(&format!("{arch}.ssm.conv_kernel"), cfg.conv_kernel as u32);
        plan.kv.u32(&format!("{arch}.ssm.group_count"), cfg.n_group as u32);
        plan.kv.u32(&format!("{arch}.ssm.time_step_rank"), cfg.n_head_v as u32);
        plan.kv.u32(&format!("{arch}.context_length"), cfg.ctx_len as u32);
        plan.kv.str("lunatic.hf_fingerprint", self.fp_hex);
        if cfg.is_moe {
            plan.kv.u32(&format!("{arch}.expert_count"), cfg.n_experts as u32);
            plan.kv.u32(&format!("{arch}.expert_used_count"), cfg.n_expert_used as u32);
            plan.kv.u32(&format!("{arch}.expert_feed_forward_length"), cfg.n_ff_exp as u32);
            plan.kv.u32(&format!("{arch}.expert_shared_feed_forward_length"), cfg.n_ff_shexp as u32);
            plan.kv.f32(&format!("{arch}.expert_weights_scale"), 1.0);
        } else {
            plan.kv.u32(&format!("{arch}.feed_forward_length"), cfg.n_ff_dense as u32);
        }

        let emb = self.h.require("model.embed_tokens.weight")?;
        expect_shape(emb, &emb.raw, &[cfg.vocab, cfg.hidden])?;
        ensure!(
            matches!(emb.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32),
            "{}: unsupported embed_tokens dtype {:?}",
            emb.raw,
            emb.dtype
        );
        self.add_embed(&mut plan, &emb.raw, cfg.vocab, cfg.hidden, emb.dtype)?;
        self.add_norm(&mut plan, "output_norm.weight", "model.norm.weight", true, cfg.hidden)?;
        for i in 0..cfg.n_layers {
            self.plan_trunk_layer(&mut plan, i)?;
        }
        if self.h.has("lm_head.weight") || self.h.has("lm_head.weight_packed") {
            self.plan_linear_block(&mut plan, "lm_head", "output.weight", cfg.vocab, cfg.hidden, !self.bf16_mtp)?;
        } else {
            // Tied embeddings: synthesize an untied `output.weight` from `embed_tokens` so `Qwen35Cuda`
            // always reads its head from the sidecar.
            let src = SingleSource { rows: cfg.vocab, kind: SingleKind::Dense { weight: emb.raw.clone(), dtype: emb.dtype } };
            self.add_matrix(
                &mut plan,
                "output.weight",
                vec![cfg.hidden as u64, cfg.vocab as u64],
                1,
                vec![src],
                identity_rows(cfg.vocab),
                None,
                !self.bf16_mtp,
            )?;
        }
        if have_mtp {
            self.plan_mtp(&mut plan, cfg.n_layers)?;
        }
        Ok(plan)
    }
}

fn gguf_header_body(kv: &KvBuf, plans: &[GgufPlan], file_len: u64) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&(plans.len() as u64).to_le_bytes());
    h.extend_from_slice(&kv.n.to_le_bytes());
    h.extend_from_slice(&kv.buf);
    for p in plans {
        h.extend_from_slice(&(p.name.len() as u64).to_le_bytes());
        h.extend_from_slice(p.name.as_bytes());
        h.extend_from_slice(&(p.dims.len() as u32).to_le_bytes());
        for &d in &p.dims {
            h.extend_from_slice(&d.to_le_bytes());
        }
        h.extend_from_slice(&gguf_ty_id(p.ty).to_le_bytes());
        // Descriptor-only `.qsc` tensors get an offset past EOF so an accidental `tensor_bytes`
        // errors cleanly instead of reading payload bytes.
        let off = if p.payload_len.is_some() { p.offset } else { file_len };
        h.extend_from_slice(&off.to_le_bytes());
    }
    h
}

fn write_embed_bf16(
    st: &Safetensors,
    f: &File,
    raw_name: &str,
    rows: usize,
    cols: usize,
    dtype: Dtype,
    dst_off: u64,
) -> Result<()> {
    let (_, raw) = st.raw(raw_name).with_context(|| format!("read HF tensor {raw_name}"))?;
    let esize = dtype.size_bytes();
    let chunk_rows = 1024usize;
    let mut buf: Vec<u8> = Vec::new();
    for r0 in (0..rows).step_by(chunk_rows) {
        let rc = (rows - r0).min(chunk_rows);
        buf.clear();
        let bytes = &raw[r0 * cols * esize..(r0 + rc) * cols * esize];
        match dtype {
            Dtype::Bf16 => buf.extend_from_slice(bytes),
            Dtype::F16 => {
                buf.reserve(bytes.len());
                for ch in bytes.chunks_exact(2) {
                    let v = f16::from_le_bytes([ch[0], ch[1]]).to_f32();
                    buf.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            Dtype::F32 => {
                buf.reserve(rc * cols * 2);
                for ch in bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    buf.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            other => bail!("{raw_name}: unsupported embed dtype {other:?}"),
        }
        f.write_all_at(&buf, dst_off + (r0 * cols * 2) as u64)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_hf_cache(
    dir: &Path,
    cfg: &HfConfig,
    headers: &HfHeaders,
    bf16_mtp: bool,
    fingerprint: &[u8; 32],
    fp_hex: &str,
    gguf_path: &Path,
    qsc_path: &Path,
) -> Result<()> {
    let st = Safetensors::open_dir(dir)?;
    let mut planner = Planner { st: &st, h: headers, cfg, bf16_mtp, fp_hex };
    let plan = planner.build_plan()?;

    // ---- sidecar layout
    let mut hdr = SidecarHeader {
        magic: MAGIC,
        version: VERSION,
        align: SIDECAR_ALIGN,
        data_start: 0,
        src_size: 0,
        src_mtime_ns: 0,
        src_inode: 0,
        src_sha256: *fingerprint,
        hparams_fp: *fingerprint,
        tensors: plan
            .sidecar
            .iter()
            .map(|(name, canonical, dims)| Entry::new(name.clone(), *canonical, dims.clone()))
            .collect(),
        bundles: Vec::new(),
    };
    let sc_data_start = align_up(hdr.to_bytes().len() as u64, SIDECAR_ALIGN);
    hdr.data_start = sc_data_start;
    let mut codes_at = sc_data_start;
    for e in hdr.tensors.iter_mut() {
        codes_at = align_up(codes_at, SIDECAR_ALIGN);
        e.codes_off = codes_at;
        codes_at += e.codes_len;
    }
    let mut params_at = align_up(codes_at, SIDECAR_ALIGN);
    for e in hdr.tensors.iter_mut() {
        if e.params_len > 0 {
            params_at = align_up(params_at, SIDECAR_ALIGN);
            e.params_off = params_at;
            params_at += e.params_len;
        } else {
            e.params_off = params_at;
        }
    }
    let qsc_total = align_up(codes_at.max(params_at), SIDECAR_ALIGN);

    // ---- GGUF layout
    let mut gguf_plans = plan.gguf_plans;
    // Header length is independent of the offset values, so zero offsets give the exact size.
    let probe_hdr_len = gguf_header_body(&plan.kv, &gguf_plans, 0).len() as u64;
    let gg_data_start = align_up(probe_hdr_len, GGUF_ALIGN);
    let mut cursor = 0u64;
    for p in gguf_plans.iter_mut() {
        if let Some(len) = p.payload_len {
            cursor = align_up(cursor, GGUF_ALIGN);
            p.offset = cursor;
            cursor += len as u64;
        }
    }
    let gguf_file_len = gg_data_start + align_up(cursor, GGUF_ALIGN);
    let mut gguf_header = gguf_header_body(&plan.kv, &gguf_plans, gguf_file_len);
    gguf_header.resize(gg_data_start as usize, 0);

    let qsc_tmp = tmp_sibling(qsc_path);
    let gguf_tmp = tmp_sibling(gguf_path);
    if let Some(p) = qsc_tmp.parent() {
        std::fs::create_dir_all(p).with_context(|| format!("create {}", p.display()))?;
    }
    if let Some(p) = gguf_tmp.parent() {
        std::fs::create_dir_all(p).with_context(|| format!("create {}", p.display()))?;
    }
    let res = (|| -> Result<()> {
        let fq = File::create(&qsc_tmp).with_context(|| format!("create {}", qsc_tmp.display()))?;
        fq.set_len(qsc_total)?;
        fq.write_all_at(&hdr.to_bytes(), 0)?;
        let fg = File::create(&gguf_tmp).with_context(|| format!("create {}", gguf_tmp.display()))?;
        fg.set_len(gguf_file_len)?;
        fg.write_all_at(&gguf_header, 0)?;

        let sc_offsets: HashMap<&str, (u64, u64)> = hdr
            .tensors
            .iter()
            .map(|e| (e.name.as_str(), (e.codes_off, e.params_off)))
            .collect();
        let gg_offsets: HashMap<&str, u64> = gguf_plans
            .iter()
            .map(|p| (p.name.as_str(), gg_data_start + p.offset))
            .collect();
        for op in &plan.ops {
            match op {
                Op::GgufF32 { name, vals } => {
                    let off = gg_offsets
                        .get(name.as_str())
                        .with_context(|| format!("missing GGUF plan for {name}"))?;
                    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                    fg.write_all_at(&bytes, *off)?;
                }
                Op::Embed { raw, rows, cols, dtype } => {
                    let off = gg_offsets
                        .get("token_embd.weight")
                        .copied()
                        .context("missing token_embd GGUF plan")?;
                    write_embed_bf16(&st, &fg, raw, *rows, *cols, *dtype, off)?;
                }
                Op::Matrix(pm) => {
                    let converted = convert_prepared_matrix(&st, pm)?;
                    let &(codes_off, params_off) = sc_offsets
                        .get(pm.out_name.as_str())
                        .with_context(|| format!("missing sidecar entry for {}", pm.out_name))?;
                    let entry = hdr
                        .tensors
                        .iter()
                        .find(|e| e.name == pm.out_name)
                        .with_context(|| format!("missing sidecar entry for {}", pm.out_name))?;
                    ensure!(
                        converted.codes.len() as u64 == entry.codes_len
                            && converted.params.len() as u64 == entry.params_len,
                        "{}: converted stream length mismatch (codes {} vs {}, params {} vs {})",
                        pm.out_name,
                        converted.codes.len(),
                        entry.codes_len,
                        converted.params.len(),
                        entry.params_len
                    );
                    if !converted.codes.is_empty() {
                        fq.write_all_at(&converted.codes, codes_off)?;
                    }
                    if !converted.params.is_empty() {
                        fq.write_all_at(&converted.params, params_off)?;
                    }
                }
            }
        }
        fq.sync_all()?;
        fg.sync_all()?;
        Ok(())
    })();
    match res {
        Ok(()) => {
            std::fs::rename(&qsc_tmp, qsc_path).with_context(|| format!("rename {}", qsc_path.display()))?;
            std::fs::rename(&gguf_tmp, gguf_path).with_context(|| format!("rename {}", gguf_path.display()))?;
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&qsc_tmp);
            let _ = std::fs::remove_file(&gguf_tmp);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{dir_writable, hf_arena_bytes};
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn hf_arena_bytes_counts_the_c1_arena_and_batched_slots() {
        const KV: usize = 4096;
        const STATE: usize = 1024;
        // `--slots 1` (or 0): only the c=1 arena — 1 KV slot, 5 GDN state banks.
        assert_eq!(hf_arena_bytes(KV, STATE, 5, 1, 1), (KV, 5 * STATE));
        assert_eq!(hf_arena_bytes(KV, STATE, 5, 1, 0), (KV, 5 * STATE));
        // `--slots 8` at `TP = 1`: c=1 arena + 8 batched slots (9 KV slots, 5 FP32 c=1 state banks
        // + 8 FP16 batched banks, each doubled by its per-slot prefix snapshot copy).
        assert_eq!(hf_arena_bytes(KV, STATE, 5, 1, 8), (9 * KV, 5 * STATE + 8 * (STATE / 2) * 2));
        // `LUNATIC_SLOTS` clamps at `MAX_BATCH_ROWS` (64).
        assert_eq!(hf_arena_bytes(KV, STATE, 5, 1, 999), (65 * KV, 5 * STATE + 64 * (STATE / 2) * 2));
        // `TP = 2` ignores `LUNATIC_SLOTS`: c=1 arena only.
        assert_eq!(hf_arena_bytes(KV, STATE, 5, 2, 8), (KV, 5 * STATE));
        assert_eq!(hf_arena_bytes(KV, STATE, 1, 2, 8), (KV, STATE));
    }

    #[test]
    fn dir_writable_rejects_mode_0555_even_for_root() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(dir_writable(tmp.path()));
        let orig = std::fs::metadata(tmp.path()).unwrap().permissions();
        let mut ro = orig.clone();
        ro.set_mode(0o555);
        std::fs::set_permissions(tmp.path(), ro).unwrap();
        assert!(!dir_writable(tmp.path()));
        std::fs::set_permissions(tmp.path(), orig).unwrap();
    }
}
