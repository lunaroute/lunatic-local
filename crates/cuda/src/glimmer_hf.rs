//! Direct HuggingFace `MuseGlimmerForConditionalGeneration` (`muse_glimmer` / `muse_glimmer_text`)
//! and `DFlash2DraftModel` (`DFlash-2` assistant) safetensors directory importer for `GlimmerCuda`
//! and `GlimmerDFlash2Cuda`.
//!
//! Stream-converts an official ModelOpt `NVFP4` (or `compressed-tensors` `NVFP4` / `FP8` / `BF16`)
//! checkpoint directory once into a checkpoint-local (or fallback cache-dir)
//! `.lunatic-glimmer-v1[-bf16].{qsc,gguf}` or `.lunatic-glimmer-dflash2-v1[-bf16].{qsc,gguf}`
//! cache keyed by a SHA-256 fingerprint over `config.json`, `tokenizer.json`, and every
//! `*.safetensors` `(name, len, mtime_ns)`.

use crate::glimmer_dflash2::GlimmerDFlash2Config;
use crate::safetensors::{Dtype, Safetensors};
use anyhow::{bail, ensure, Context as _, Result};
use gguf::{Gguf, GgufType};
use half::{bf16, f16};
use quant::{dequant_row, fp8_e4m3_to_f32, pack_f32_to_q8_0_row, Canonical};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use sidecar::{Entry, Sidecar, SidecarHeader, MAGIC, VERSION};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

const TARGET_CACHE_TAG: &str = "lunatic-glimmer-v1";
const TARGET_CACHE_STEM: &str = ".lunatic-glimmer-v1";
const DFLASH2_CACHE_TAG: &str = "lunatic-glimmer-dflash2-v1";
const DFLASH2_CACHE_STEM: &str = ".lunatic-glimmer-dflash2-v1";
const SIDECAR_ALIGN: u64 = 4096;
const GGUF_ALIGN: u64 = 32;

/// Header-only memory footprint estimate for a Muse Glimmer HF checkpoint directory (`< 5 ms`, zero weight reads).
#[derive(Debug, Clone)]
pub struct GlimmerHfBudget {
    pub arch: &'static str,
    pub n_blocks: usize,
    pub n_swa: usize,
    pub n_global: usize,
    pub n_swa_win: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub is_nvfp4: bool,
    pub kv_q8: bool,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub fixed_bytes: u64,
}

fn config_json(dir: &Path) -> Option<Value> {
    let raw = std::fs::read_to_string(dir.join("config.json")).ok()?;
    serde_json::from_str(&raw).ok()
}

/// True when `dir/config.json` is a `MuseGlimmerForConditionalGeneration` / `muse_glimmer` checkpoint.
pub fn is_glimmer_hf_dir(dir: &Path) -> bool {
    let Some(v) = config_json(dir) else { return false };
    let matches_mt = |s: &str| matches!(s, "muse_glimmer" | "muse_glimmer_text");
    if v.get("model_type").and_then(Value::as_str).is_some_and(matches_mt) {
        return true;
    }
    if v.get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(Value::as_str)
        .is_some_and(matches_mt)
    {
        return true;
    }
    v.get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("MuseGlimmerForConditionalGeneration")))
}

/// True when `dir/config.json` is a `DFlash2DraftModel` (`DFlash-2` assistant with `dflash_config.selector_rank`).
pub fn is_glimmer_dflash2_hf_dir(dir: &Path) -> bool {
    let Some(v) = config_json(dir) else { return false };
    let has_arch = v
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("DFlash2DraftModel")));
    let has_rank = v
        .get("dflash_config")
        .and_then(|df| df.get("selector_rank"))
        .and_then(Value::as_u64)
        .is_some();
    has_arch && has_rank
}

#[derive(Debug, Clone)]
struct GlimmerTargetHfConfig {
    hidden: usize,
    n_layers: usize,
    n_ff: usize,
    vocab: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    rms_eps: f32,
    qk_scale_factor: f32,
    logit_scale: f32,
    final_logit_softcapping: f32,
    rope_theta: f32,
    sliding_window: usize,
    ctx_len: usize,
    tie_word_embeddings: bool,
    is_swa: Vec<bool>,
}

impl GlimmerTargetHfConfig {
    fn load(dir: &Path) -> Result<Self> {
        let root = config_json(dir).with_context(|| format!("parse {}/config.json", dir.display()))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let get = |k: &str| tc.get(k).or_else(|| root.get(k));
        let get_u = |k: &str| get(k).and_then(Value::as_u64).map(|v| v as usize);
        let req_u = |k: &str| get_u(k).with_context(|| format!("config.json: missing {k}"));
        let get_f = |k: &str| get(k).and_then(Value::as_f64).map(|v| v as f32);

        let hidden = req_u("hidden_size")?;
        let n_layers = req_u("num_hidden_layers")?;
        let n_ff = req_u("intermediate_size")?;
        let vocab = req_u("vocab_size")?;
        let head_count = req_u("num_attention_heads")?;
        let head_count_kv = get_u("num_key_value_heads").unwrap_or(head_count);
        let head_dim = get_u("head_dim").unwrap_or(hidden / head_count.max(1));
        ensure!(
            head_dim > 0 && head_dim.is_multiple_of(2) && head_count > 0 && head_count_kv > 0 && head_count.is_multiple_of(head_count_kv),
            "unsupported Muse Glimmer attention geometry: heads={head_count}, kv_heads={head_count_kv}, head_dim={head_dim}"
        );
        let rms_eps = get_f("rms_norm_eps").unwrap_or(1e-5);
        let qk_scale_factor = get_f("qk_scale_factor").unwrap_or(3.87);
        let logit_scale = get_f("output_multiplier")
            .or_else(|| get_f("logit_scale"))
            .unwrap_or(0.196_116_135);
        let final_logit_softcapping = get_f("final_logit_softcapping").unwrap_or(20.0);
        let rp = tc.get("rope_parameters").or_else(|| root.get("rope_parameters"));
        let rope_theta = rp
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| {
                get("layer_rope_theta")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.iter().filter_map(Value::as_f64).find(|&x| x > 0.0))
            })
            .unwrap_or(500_000.0) as f32;
        let sliding_window = get_u("sliding_window").unwrap_or(2048);
        let ctx_len = get_u("max_position_embeddings").unwrap_or(1_048_576);
        let tie_word_embeddings = get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false);

        let is_swa: Vec<bool> = if let Some(arr) = get("layer_types").and_then(Value::as_array).filter(|a| a.len() == n_layers) {
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("sliding_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    other => bail!("unsupported Muse Glimmer layer_types entry {other:?}"),
                })
                .collect::<Result<Vec<bool>>>()?
        } else if let Some(arr) = get("layer_rope_theta").and_then(Value::as_array).filter(|a| a.len() == n_layers) {
            arr.iter().map(|v| v.as_f64().unwrap_or(0.0) > 0.0).collect()
        } else {
            (0..n_layers).map(|i| (i + 1) % 4 != 0).collect()
        };

        Ok(Self {
            hidden,
            n_layers,
            n_ff,
            vocab,
            head_count,
            head_count_kv,
            head_dim,
            rms_eps,
            qk_scale_factor,
            logit_scale,
            final_logit_softcapping,
            rope_theta,
            sliding_window,
            ctx_len,
            tie_word_embeddings,
            is_swa,
        })
    }
}

#[derive(Debug, Clone)]
struct GlimmerDFlash2HfConfig {
    hidden: usize,
    n_layers: usize,
    n_ff: usize,
    vocab: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    sliding_window: usize,
    ctx_len: usize,
    causal: bool,
    block_size: usize,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
    mask_token_id: u32,
    target_layers_1based: Vec<u32>,
    logit_scale: Option<f32>,
    final_logit_softcapping: Option<f32>,
}

impl GlimmerDFlash2HfConfig {
    fn dyn_dim(&self) -> usize {
        2 * self.conv_kernel_size * (self.hidden / self.conv_group_size)
    }

    fn load(dir: &Path) -> Result<Self> {
        let root = config_json(dir).with_context(|| format!("parse {}/config.json", dir.display()))?;
        let df = root
            .get("dflash_config")
            .with_context(|| format!("{}/config.json: missing dflash_config", dir.display()))?;
        let get_u = |k: &str| root.get(k).and_then(Value::as_u64).map(|v| v as usize);
        let req_u = |k: &str| get_u(k).with_context(|| format!("config.json: missing {k}"));
        let df_u = |k: &str| df.get(k).and_then(Value::as_u64).map(|v| v as usize);
        let get_f = |k: &str| root.get(k).and_then(Value::as_f64).map(|v| v as f32);

        let hidden = req_u("hidden_size")?;
        let n_layers = req_u("num_hidden_layers")?;
        let n_ff = req_u("intermediate_size")?;
        let vocab = req_u("vocab_size")?;
        let head_count = req_u("num_attention_heads")?;
        let head_count_kv = get_u("num_key_value_heads").unwrap_or(head_count);
        let head_dim = get_u("head_dim").unwrap_or(128);
        let rms_eps = get_f("rms_norm_eps").unwrap_or(1e-5);
        let rope_theta = root
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| root.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(500_000.0) as f32;
        let sliding_window = get_u("sliding_window").unwrap_or(2048);
        let ctx_len = get_u("max_position_embeddings").unwrap_or(1_048_576);
        let causal = root.get("is_causal").and_then(Value::as_bool).unwrap_or(false);
        let block_size = df_u("block_size").unwrap_or(16);
        let conv_kernel_size = df_u("conv_kernel_size").unwrap_or(2);
        let conv_group_size = df_u("conv_group_size").unwrap_or(16);
        let selector_rank = df_u("selector_rank").context("dflash_config: missing selector_rank")?;
        let selector_top_k = df_u("selector_top_k").unwrap_or(16);
        let mask_token_id = df_u("mask_token_id").unwrap_or(201_818) as u32;
        ensure!(
            conv_kernel_size == 2 && conv_group_size > 0 && hidden.is_multiple_of(conv_group_size) && selector_rank == 256,
            "unsupported DFlash-2 HF config: hidden={hidden}, conv_kernel={conv_kernel_size}, conv_group={conv_group_size}, selector_rank={selector_rank}"
        );
        let ids_arr = df
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .context("dflash_config: missing target_layer_ids")?;
        ensure!(!ids_arr.is_empty(), "dflash_config: empty target_layer_ids");
        let target_layers_1based: Vec<u32> = ids_arr
            .iter()
            .map(|v| {
                let id = v.as_u64().context("dflash_config.target_layer_ids: non-u64 entry")?;
                Ok((id as u32).saturating_add(1))
            })
            .collect::<Result<_>>()?;
        let logit_scale = df
            .get("output_multiplier")
            .or_else(|| df.get("logit_scale"))
            .or_else(|| root.get("output_multiplier"))
            .or_else(|| root.get("logit_scale"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let final_logit_softcapping = df
            .get("final_logit_softcapping")
            .or_else(|| root.get("final_logit_softcapping"))
            .and_then(Value::as_f64)
            .map(|v| v as f32);

        Ok(Self {
            hidden,
            n_layers,
            n_ff,
            vocab,
            head_count,
            head_count_kv,
            head_dim,
            rms_eps,
            rope_theta,
            sliding_window,
            ctx_len,
            causal,
            block_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            mask_token_id,
            target_layers_1based,
            logit_scale,
            final_logit_softcapping,
        })
    }
}

fn is_ignored_vision_tensor(raw: &str) -> bool {
    raw.starts_with("model.vision_tower.")
        || raw.starts_with("model.vision_adapter.")
        || raw.starts_with("model.vision_projection.")
        || raw.starts_with("vision_tower.")
        || raw.starts_with("vision_adapter.")
        || raw.starts_with("vision_projection.")
}

fn normalize_target_hf_name(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else if let Some(rest) = raw.strip_prefix("model.lm_head.") {
        format!("lm_head.{rest}")
    } else {
        raw.to_string()
    }
}

fn normalize_dflash2_hf_name(raw: &str) -> String {
    raw.strip_prefix("model.").unwrap_or(raw).to_string()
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
}

fn expect_shape(hdr: &HfHeader, name: &str, expected: &[usize]) -> Result<()> {
    ensure!(
        hdr.shape.as_slice() == expected,
        "{name}: HF shape {:?} != expected {expected:?}",
        hdr.shape
    );
    Ok(())
}

/// Read-only header scan over every `*.safetensors` shard in `dir` (zero tensor payload reads).
fn scan_hf_headers(dir: &Path, is_dflash2: bool) -> Result<HfHeaders> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read model dir {}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    ensure!(!files.is_empty(), "{}: no *.safetensors files found", dir.display());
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
            if raw == "__metadata__" || is_ignored_vision_tensor(&raw) {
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
            let norm = if is_dflash2 {
                normalize_dflash2_hf_name(&raw)
            } else {
                normalize_target_hf_name(&raw)
            };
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

fn effective_bf16_flag(bf16: bool) -> bool {
    bf16 || std::env::var("LUNATIC_HF_BF16").ok().as_deref() == Some("1")
}

fn cache_fingerprint(dir: &Path, format_tag: &str, eff_bf16: bool) -> Result<[u8; 32]> {
    let mut entries: Vec<(String, u64, u128)> = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read model dir {}", dir.display()))? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name != "config.json" && name != "tokenizer.json" && !name.ends_with(".safetensors") {
            continue;
        }
        let meta = entry.metadata()?;
        let mtime_ns = (meta.mtime() as u128) * 1_000_000_000 + (meta.mtime_nsec() as u128).clamp(0, 999_999_999);
        entries.push((name, meta.len(), mtime_ns));
    }
    ensure!(!entries.is_empty(), "{}: no config.json or *.safetensors", dir.display());
    entries.sort();
    let mut h = Sha256::new();
    h.update(format_tag.as_bytes());
    h.update([u8::from(eff_bf16)]);
    for (name, len, mtime) in entries {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(len.to_le_bytes());
        h.update(mtime.to_le_bytes());
    }
    Ok(h.finalize().into())
}

fn cache_paths(cache_dir: &Path, stem_base: &str, eff_bf16: bool) -> (PathBuf, PathBuf) {
    let stem = if eff_bf16 { format!("{stem_base}-bf16") } else { stem_base.to_string() };
    (cache_dir.join(format!("{stem}.gguf")), cache_dir.join(format!("{stem}.qsc")))
}

/// Reads per-layer calibrated `model.layers.{il}.mlp.down_proj.input_scale` (`amax / (448 * 6)`)
/// from a ModelOpt / compressed-tensors `NVFP4` Muse Glimmer HF directory, returning `Some(scales)`
/// when all `n_layer` layers carry finite positive scales.
pub fn read_glimmer_hf_ffn_down_input_scales(dir: &Path, n_layer: usize) -> Option<Vec<f32>> {
    if !dir.is_dir() || n_layer == 0 {
        return None;
    }
    let cfg_v = config_json(dir)?;
    let compressed_tensors = cfg_v
        .get("quantization_config")
        .and_then(|q| q.get("quant_method"))
        .and_then(Value::as_str)
        == Some("compressed-tensors");
    let headers = scan_hf_headers(dir, false).ok()?;
    let st = Safetensors::open_dir(dir).ok()?;
    let mut out = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let global_name = format!("model.layers.{il}.mlp.down_proj.input_global_scale");
        let scale_name = format!("model.layers.{il}.mlp.down_proj.input_scale");
        let (hdr, invert) = if compressed_tensors {
            if let Some(h) = headers.get(&global_name) {
                (h, true)
            } else {
                (headers.get(&scale_name)?, false)
            }
        } else {
            (headers.get(&scale_name)?, false)
        };
        let raw = st.read_f32(&hdr.raw).ok()?;
        let &v = raw.first()?;
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        out.push(if invert { 1.0 / v } else { v });
    }
    Some(out)
}

/// Header-only memory budget estimate for a Muse Glimmer HF checkpoint directory.
pub fn glimmer_hf_budget(
    dir: &Path,
    ctx: u32,
    slots: u32,
    kv_q8_override: bool,
    bf16: bool,
) -> Result<GlimmerHfBudget> {
    ensure!(
        (1..=64).contains(&slots) && (1..=1_048_576).contains(&ctx),
        "Glimmer CUDA supports 1..=64 slots and 1..=1048576 context tokens"
    );
    let eff_bf16 = effective_bf16_flag(bf16);
    let cfg = GlimmerTargetHfConfig::load(dir)?;
    let headers = scan_hf_headers(dir, false)?;
    let mut is_nvfp4 = false;
    let mut weights_bytes = (cfg.vocab * cfg.hidden * 2) as u64; // `token_embd.weight` uploaded as BF16
    for (name, hdr) in &headers.map {
        if name.starts_with("model.embed_tokens.")
            || name.ends_with(".weight_scale")
            || name.ends_with(".weight_scale_2")
            || name.ends_with(".weight_global_scale")
            || name.ends_with(".input_scale")
            || name.ends_with(".activation_scale")
        {
            continue;
        }
        let elems: u64 = hdr.shape.iter().map(|&d| d as u64).product();
        if hdr.dtype == Dtype::U8 && (name.ends_with(".weight") || name.ends_with(".weight_packed")) {
            is_nvfp4 = true;
            // `elems` is `rows * (cols / 2)`; full logical elements = `2 * elems`, `36 B` per `64` logical elements.
            weights_bytes += (2 * elems) / 64 * 36;
        } else if hdr.shape.len() >= 2 && matches!(hdr.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32 | Dtype::F8E4M3) {
            let cols = *hdr.shape.last().unwrap_or(&0) as u64;
            if !eff_bf16 && cols.is_multiple_of(32) && elems.is_multiple_of(32) {
                weights_bytes += elems / 32 * 34;
            } else {
                weights_bytes += elems * 2;
            }
        } else {
            weights_bytes += elems * 4;
        }
    }
    if !headers.has("lm_head.weight") && !headers.has("lm_head.weight_packed") && cfg.tie_word_embeddings {
        let emb_elems = (cfg.vocab * cfg.hidden) as u64;
        weights_bytes += if is_nvfp4 {
            emb_elems / 64 * 36
        } else if !eff_bf16 {
            emb_elems / 32 * 34
        } else {
            emb_elems * 2
        };
    }

    let n_swa = cfg.is_swa.iter().filter(|&&b| b).count();
    let n_global = cfg.n_layers - n_swa;
    let swa_ring = cfg.sliding_window.saturating_add(64).next_multiple_of(32);
    let swa_kv = (n_swa * swa_ring * 2 * cfg.head_count_kv * cfg.head_dim * 2) as u64;
    let glob_fp16 = (n_global * (ctx as usize) * 2 * cfg.head_count_kv * cfg.head_dim * 2) as u64;
    let force_q8 = kv_q8_override
        || std::env::var("LUNATIC_GLIMMER_KV_Q8")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let glob_kv = if force_q8 { (glob_fp16 * 272) / 512 } else { glob_fp16 };
    let kv_bytes = if slots == 1 {
        swa_kv + glob_kv
    } else {
        let slot_swa_extra = if cfg.sliding_window >= 1024 { 512 } else { 64 };
        let slot_swa_ring = cfg.sliding_window.saturating_add(slot_swa_extra).next_multiple_of(32);
        let slot_swa_kv = (n_swa * slot_swa_ring * 2 * cfg.head_count_kv * cfg.head_dim * 2) as u64;
        let paged_ctx = (ctx as u64).div_ceil(256) * 256;
        let paged_glob_fp16 = n_global as u64
            * paged_ctx
            * 2
            * cfg.head_count_kv as u64
            * cfg.head_dim as u64
            * 2;
        let paged_glob_per_slot = if force_q8 {
            (paged_glob_fp16 * 272) / 512
        } else {
            paged_glob_fp16
        };
        let paged_pool = (paged_glob_per_slot.saturating_mul(slots as u64)).min(52u64 << 30);
        (swa_kv + glob_kv)
            .saturating_add(slot_swa_kv.saturating_mul(slots as u64))
            .saturating_add(paged_pool)
    };
    let fixed_bytes = 890u64 << 20; // scratch + split-K + prefix banks

    Ok(GlimmerHfBudget {
        arch: "muse-glimmer",
        n_blocks: cfg.n_layers,
        n_swa,
        n_global,
        n_swa_win: cfg.sliding_window,
        hidden: cfg.hidden,
        vocab: cfg.vocab,
        is_nvfp4,
        kv_q8: force_q8,
        weights_bytes,
        kv_bytes,
        state_bytes: 0,
        fixed_bytes,
    })
}

/// Open an up-to-date Muse Glimmer target HF cache pair, or stream-convert `dir` into
/// `.lunatic-glimmer-v1[-bf16].{gguf,qsc}`.
pub fn open_or_build_glimmer_hf_cache(dir: &Path, bf16: bool) -> Result<(Gguf, Sidecar)> {
    let eff_bf16 = effective_bf16_flag(bf16);
    let fingerprint = cache_fingerprint(dir, TARGET_CACHE_TAG, eff_bf16)?;
    let fp_hex = sha256_hex(&fingerprint);
    let cache_dir = resolve_cache_dir(dir)?;
    let (gguf_path, qsc_path) = cache_paths(&cache_dir, TARGET_CACHE_STEM, eff_bf16);

    if let Ok(g) = Gguf::open(&gguf_path) {
        if g.meta.get_str("lunatic.hf_fingerprint") == Some(fp_hex.as_str()) {
            if let Ok(sc) = Sidecar::open(&qsc_path) {
                return Ok((g, sc));
            }
        }
    }

    let cfg = GlimmerTargetHfConfig::load(dir)?;
    let headers = scan_hf_headers(dir, false)?;
    let st = Safetensors::open_dir(dir)?;
    let plan = build_target_plan(dir, &st, &headers, &cfg, eff_bf16, &fp_hex)?;
    write_cache_files(&st, plan, &fingerprint, &gguf_path, &qsc_path)?;
    let g = Gguf::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
    let sc = Sidecar::open(&qsc_path).with_context(|| format!("open {}", qsc_path.display()))?;
    Ok((g, sc))
}

/// Open an up-to-date `DFlash2DraftModel` HF cache pair, or stream-convert `dir` into
/// `.lunatic-glimmer-dflash2-v1[-bf16].{gguf,qsc}`.
pub fn open_or_build_dflash2_hf_cache(dir: &Path, bf16: bool) -> Result<(Gguf, Sidecar)> {
    let eff_bf16 = effective_bf16_flag(bf16);
    let fingerprint = cache_fingerprint(dir, DFLASH2_CACHE_TAG, eff_bf16)?;
    let fp_hex = sha256_hex(&fingerprint);
    let cache_dir = resolve_cache_dir(dir)?;
    let (gguf_path, qsc_path) = cache_paths(&cache_dir, DFLASH2_CACHE_STEM, eff_bf16);

    if let Ok(g) = Gguf::open(&gguf_path) {
        if g.meta.get_str("lunatic.hf_fingerprint") == Some(fp_hex.as_str()) {
            if let Ok(sc) = Sidecar::open(&qsc_path) {
                return Ok((g, sc));
            }
        }
    }

    let cfg = GlimmerDFlash2HfConfig::load(dir)?;
    let headers = scan_hf_headers(dir, true)?;
    let st = Safetensors::open_dir(dir)?;
    let plan = build_dflash2_plan(dir, &st, &headers, &cfg, eff_bf16, &fp_hex)?;
    write_cache_files(&st, plan, &fingerprint, &gguf_path, &qsc_path)?;
    let g = Gguf::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
    let sc = Sidecar::open(&qsc_path).with_context(|| format!("open {}", qsc_path.display()))?;
    Ok((g, sc))
}

/// Open either a `DFlash-2` `.gguf` file (building/reusing its `.qsc` sidecar) or an HF
/// `DFlash2DraftModel` directory (building/reusing `.lunatic-glimmer-dflash2-v1[-bf16].{gguf,qsc}`).
pub fn open_glimmer_drafter_any(draft_path: &Path, bf16: bool) -> Result<(Gguf, Sidecar)> {
    if draft_path.is_dir() {
        return open_or_build_dflash2_hf_cache(draft_path, bf16);
    }
    let dg = Gguf::open(draft_path).with_context(|| format!("open {}", draft_path.display()))?;
    let parent = draft_path.parent().unwrap_or_else(|| Path::new("."));
    let dsc_path = if std::env::var("LUNATIC_QSC_CACHE_DIR")
        .ok()
        .is_some_and(|s| !s.trim().is_empty())
        || !dir_writable(parent)
    {
        let cdir = resolve_cache_dir(parent)?;
        let fname = draft_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dflash2");
        cdir.join(format!("{fname}.qsc"))
    } else {
        draft_path.with_extension("qsc")
    };
    let dsc = match Sidecar::open(&dsc_path) {
        Ok(s) if !s.needs_rebuild(&dg) && s.header().align >= SIDECAR_ALIGN => s,
        _ => {
            sidecar::build(&dg, &dsc_path, SIDECAR_ALIGN)?;
            Sidecar::open(&dsc_path)?
        }
    };
    Ok((dg, dsc))
}

fn target_info_for_discovery(model_path: &Path) -> (Option<usize>, bool) {
    let name_nvfp4 = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("nvfp4"));
    if model_path.is_dir() {
        let Some(v) = config_json(model_path) else { return (None, name_nvfp4) };
        let tc = v.get("text_config").unwrap_or(&v);
        let h = tc
            .get("hidden_size")
            .or_else(|| v.get("hidden_size"))
            .and_then(Value::as_u64)
            .map(|x| x as usize);
        let q_nvfp4 = name_nvfp4
            || v.get("quantization_config")
                .is_some_and(|qc| qc.to_string().to_ascii_uppercase().contains("NVFP4"));
        (h, q_nvfp4)
    } else if let Ok(g) = Gguf::open(model_path) {
        let h = g.meta.get_u32("muse-glimmer.embedding_length").map(|x| x as usize);
        let q_nvfp4 = name_nvfp4
            || g.tensors
                .iter()
                .any(|t| t.name == "blk.0.attn_q.weight" && t.ty == Some(GgufType::Nvfp4));
        (h, q_nvfp4)
    } else {
        (None, name_nvfp4)
    }
}

fn valid_dflash2_hf_cand(p: &Path, target_hidden: Option<usize>) -> Option<bool> {
    if !p.is_dir() || !is_glimmer_dflash2_hf_dir(p) {
        return None;
    }
    let v = config_json(p)?;
    if let Some(th) = target_hidden {
        let dh = v.get("hidden_size").and_then(Value::as_u64)? as usize;
        if dh != th {
            return None;
        }
    }
    let is_nvfp4 = p
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("nvfp4"))
        || v.get("quantization_config")
            .is_some_and(|qc| qc.to_string().to_ascii_uppercase().contains("NVFP4"));
    Some(is_nvfp4)
}

fn valid_dflash2_gguf_cand(p: &Path, target_hidden: Option<usize>) -> Option<bool> {
    if !p.is_file() || p.extension().and_then(|s| s.to_str()) != Some("gguf") {
        return None;
    }
    if p.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.starts_with(".lunatic-"))
    {
        return None;
    }
    let dg = Gguf::open(p).ok()?;
    if !GlimmerDFlash2Config::is_dflash2_gguf(&dg) {
        return None;
    }
    if let Some(th) = target_hidden {
        if dg.meta.get_u32("dflash.embedding_length").map(|x| x as usize) != Some(th) {
            return None;
        }
    }
    let is_nvfp4 = p
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("nvfp4"))
        || dg
            .tensors
            .iter()
            .any(|t| t.name == "blk.0.attn_q.weight" && t.ty == Some(GgufType::Nvfp4));
    Some(is_nvfp4)
}

/// Auto-discover either an HF `DFlash2DraftModel` directory or a `DFlash-2` `.gguf` file for `model_path`.
pub fn discover_glimmer_drafter_any(model_path: &Path, explicit_draft: Option<&Path>) -> Option<PathBuf> {
    let (target_hidden, target_nvfp4) = target_info_for_discovery(model_path);
    if let Some(p) = explicit_draft {
        if valid_dflash2_hf_cand(p, target_hidden).is_some() || valid_dflash2_gguf_cand(p, target_hidden).is_some() {
            return Some(p.to_path_buf());
        }
        return None;
    }
    if let Ok(ov) = std::env::var("LUNATIC_GLIMMER_DFLASH").or_else(|_| std::env::var("LUNATIC_QWEN4_DFLASH")) {
        if !ov.trim().is_empty() {
            let p = PathBuf::from(ov);
            if valid_dflash2_hf_cand(&p, target_hidden).is_some()
                || valid_dflash2_gguf_cand(&p, target_hidden).is_some()
            {
                return Some(p);
            }
        }
    }

    let model_is_dir = model_path.is_dir();
    let base_dir = if model_is_dir {
        model_path.to_path_buf()
    } else {
        model_path.parent()?.to_path_buf()
    };
    // Direct `<model_dir>-assistant` / `<model_dir>-NVFP4-assistant` sibling fast path
    if model_is_dir {
        if let (Some(parent), Some(stem)) = (model_path.parent(), model_path.file_name().and_then(|s| s.to_str())) {
            for suffix in ["-assistant", "-NVFP4-assistant", "-DFlash2"] {
                let direct = parent.join(format!("{stem}{suffix}"));
                if valid_dflash2_hf_cand(&direct, target_hidden).is_some() {
                    return Some(direct);
                }
            }
        }
    }

    let mut search_dirs = vec![
        base_dir.clone(),
        base_dir.join("dflash"),
        base_dir.join("MTP"),
    ];
    if let Some(parent) = base_dir.parent() {
        search_dirs.push(parent.to_path_buf());
        search_dirs.push(parent.join("dflash"));
        search_dirs.push(parent.join("MTP"));
    }

    let mut hf_cands: Vec<(i32, PathBuf)> = Vec::new();
    let mut gguf_cands: Vec<(i32, PathBuf)> = Vec::new();
    for (dir_idx, d) in search_dirs.iter().enumerate() {
        let Ok(rd) = std::fs::read_dir(d) else { continue };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p == model_path {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else { continue };
            if name.starts_with('.') {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            let name_matches = lower.contains("dflash") || lower.contains("assistant");
            if !name_matches {
                continue;
            }
            if let Some(cand_nvfp4) = valid_dflash2_hf_cand(&p, target_hidden) {
                let mut prio = (dir_idx as i32) * 10;
                if cand_nvfp4 != target_nvfp4 {
                    prio += 5;
                }
                if !hf_cands.iter().any(|(_, q)| q == &p) {
                    hf_cands.push((prio, p));
                }
            } else if let Some(cand_nvfp4) = valid_dflash2_gguf_cand(&p, target_hidden) {
                let mut prio = (dir_idx as i32) * 10;
                if cand_nvfp4 != target_nvfp4 {
                    prio += 5;
                }
                if !gguf_cands.iter().any(|(_, q)| q == &p) {
                    gguf_cands.push((prio, p));
                }
            }
        }
    }
    hf_cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    gguf_cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    if model_is_dir {
        hf_cands
            .into_iter()
            .next()
            .or_else(|| gguf_cands.into_iter().next())
            .map(|(_, p)| p)
    } else {
        gguf_cands
            .into_iter()
            .next()
            .or_else(|| hf_cands.into_iter().next())
            .map(|(_, p)| p)
    }
}

// ---------------------------------------------------------------------------------------------
// HF tensor sources -> GGUF / `.qsc` conversion
// ---------------------------------------------------------------------------------------------

fn identity_rows(rows: usize) -> Vec<(usize, usize)> {
    (0..rows).map(|r| (0, r)).collect()
}

/// Target `q_proj` and `k_proj` row permutation across all 52 layers:
/// HF NeoX `[0..64, 64..128]` -> GGUF interleaved `[0, 64, 1, 65, ..., 63, 127]`.
fn glimmer_qk_row_map(n_heads: usize, head_dim: usize) -> Vec<(usize, usize)> {
    let half = head_dim / 2;
    let mut out = Vec::with_capacity(n_heads * head_dim);
    for h in 0..n_heads {
        let base = h * head_dim;
        for r in 0..head_dim {
            let src_in_head = if r.is_multiple_of(2) { r / 2 } else { half + r / 2 };
            out.push((0, base + src_in_head));
        }
    }
    out
}

#[derive(Debug, Clone)]
enum Fp8Scales {
    Scalar(f32),
    PerChannel(Vec<f32>),
    Block { n_col_blocks: usize, vals: Vec<f32> },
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
        ensure!(
            x.is_finite() && x > 0.0,
            "invalid {label} {x} for {prefix} (must be finite and > 0)"
        );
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

fn resolve_linear_source(
    st: &Safetensors,
    headers: &HfHeaders,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<SingleSource> {
    let packed = format!("{prefix}.weight_packed");
    if headers.has(&packed) {
        ensure!(cols.is_multiple_of(64), "{prefix}: NVFP4 cols {cols} must be a multiple of 64");
        expect_shape(headers.require(&packed)?, &packed, &[rows, cols / 2])?;
        expect_shape(
            headers.require(&format!("{prefix}.weight_scale"))?,
            &format!("{prefix}.weight_scale"),
            &[rows, cols / 16],
        )?;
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
            ensure!(cols.is_multiple_of(64), "{prefix}: NVFP4 cols {cols} must be a multiple of 64");
            expect_shape(w_hdr, &wname, &[rows, cols / 2])?;
            expect_shape(
                headers.require(&format!("{prefix}.weight_scale"))?,
                &format!("{prefix}.weight_scale"),
                &[rows, cols / 16],
            )?;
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

#[derive(Debug)]
struct PreparedMatrix {
    out_name: String,
    dims: Vec<u64>, // GGUF dims `[cols, rows]`
    source: SingleSource,
    row_map: Vec<(usize, usize)>,
    canonical: Canonical,
    nvfp4_scale: Option<Vec<f32>>,
}

impl PreparedMatrix {
    fn new(
        out_name: String,
        dims: Vec<u64>,
        source: SingleSource,
        row_map: Vec<(usize, usize)>,
        dense_q8: bool,
    ) -> Result<Self> {
        ensure!(!row_map.is_empty(), "{out_name}: empty row_map");
        let cols = dims[0] as usize;
        for &(si, sr) in &row_map {
            ensure!(si == 0 && sr < source.rows, "{out_name}: row_map ({si}, {sr}) out of range {}", source.rows);
        }
        let (canonical, nvfp4_scale) = match &source.kind {
            SingleKind::Nvfp4 { gs, .. } => {
                ensure!(cols.is_multiple_of(64), "{out_name}: NVFP4 cols {cols} must be a multiple of 64");
                ensure!(gs.len() == 1, "{out_name}: expected scalar NVFP4 global scale, got len {}", gs.len());
                (Canonical::Nvfp4, Some(gs.clone()))
            }
            SingleKind::Fp8 { .. } | SingleKind::Dense { .. } => {
                let canon = if dense_q8 && cols.is_multiple_of(32) {
                    Canonical::Q8
                } else {
                    Canonical::Bf16
                };
                (canon, None)
            }
        };
        Ok(Self {
            out_name,
            dims,
            source,
            row_map,
            canonical,
            nvfp4_scale,
        })
    }
}

#[derive(Debug)]
struct ConvertedMatrix {
    codes: Vec<u8>,
    params: Vec<u8>,
}

#[inline]
fn pack_modelopt_nvfp4_row_streams(
    w_row: &[u8],
    s_row: &[u8],
    cols: usize,
    dst_codes: &mut [u8],
    dst_params: &mut [u8],
) {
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

fn convert_prepared_matrix(st: &Safetensors, p: &PreparedMatrix) -> Result<ConvertedMatrix> {
    let cols = p.dims[0] as usize;
    let rows = p.row_map.len();
    let be = p.canonical.block_elems() as usize;
    ensure!(cols.is_multiple_of(be), "{}: cols {cols} % {be} != 0", p.out_name);
    let blocks_per_row = cols / be;
    let n_blocks = rows * blocks_per_row;
    match p.canonical {
        Canonical::Nvfp4 => {
            let SingleKind::Nvfp4 { weight, scale, .. } = &p.source.kind else {
                bail!("{}: expected NVFP4 source", p.out_name)
            };
            let (_, w_raw) = st.raw(weight).with_context(|| format!("read HF tensor {weight}"))?;
            let (_, s_raw) = st.raw(scale).with_context(|| format!("read HF tensor {scale}"))?;
            let w_row_len = cols / 2;
            let s_row_len = cols / 16;
            ensure!(w_raw.len() >= p.source.rows * w_row_len, "{weight}: truncated NVFP4 codes");
            ensure!(s_raw.len() >= p.source.rows * s_row_len, "{scale}: truncated NVFP4 scales");
            let codes_row_len = blocks_per_row * 32;
            let params_row_len = blocks_per_row * 4;
            let mut codes = vec![0u8; n_blocks * 32];
            let mut params = vec![0u8; n_blocks * 4];

            let n_threads = if rows >= 512 {
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16)
            } else {
                1
            };
            if n_threads <= 1 {
                for (r, &(_, sr)) in p.row_map.iter().enumerate() {
                    let w_row = &w_raw[sr * w_row_len..(sr + 1) * w_row_len];
                    let s_row = &s_raw[sr * s_row_len..(sr + 1) * s_row_len];
                    pack_modelopt_nvfp4_row_streams(
                        w_row,
                        s_row,
                        cols,
                        &mut codes[r * codes_row_len..(r + 1) * codes_row_len],
                        &mut params[r * params_row_len..(r + 1) * params_row_len],
                    );
                }
            } else {
                let rows_per = rows.div_ceil(n_threads).max(1);
                std::thread::scope(|s| {
                    for ((ti, c_ch), p_ch) in codes
                        .chunks_mut(rows_per * codes_row_len)
                        .enumerate()
                        .zip(params.chunks_mut(rows_per * params_row_len))
                    {
                        let r0 = ti * rows_per;
                        let n_r = c_ch.len() / codes_row_len;
                        let rmap = &p.row_map[r0..r0 + n_r];
                        s.spawn(move || {
                            for (lr, &(_, sr)) in rmap.iter().enumerate() {
                                let w_row = &w_raw[sr * w_row_len..(sr + 1) * w_row_len];
                                let s_row = &s_raw[sr * s_row_len..(sr + 1) * s_row_len];
                                pack_modelopt_nvfp4_row_streams(
                                    w_row,
                                    s_row,
                                    cols,
                                    &mut c_ch[lr * codes_row_len..(lr + 1) * codes_row_len],
                                    &mut p_ch[lr * params_row_len..(lr + 1) * params_row_len],
                                );
                            }
                        });
                    }
                });
            }
            Ok(ConvertedMatrix { codes, params })
        }
        Canonical::Q8 | Canonical::Bf16 => {
            let q8 = p.canonical == Canonical::Q8;
            if !q8 {
                if let SingleKind::Dense { weight, dtype: Dtype::Bf16 } = &p.source.kind {
                    let (_, raw) = st.raw(weight).with_context(|| format!("read HF tensor {weight}"))?;
                    let row_b = cols * 2;
                    ensure!(raw.len() >= p.source.rows * row_b, "{weight}: truncated BF16 matrix");
                    let mut codes = vec![0u8; rows * row_b];
                    for (r, &(_, sr)) in p.row_map.iter().enumerate() {
                        codes[r * row_b..(r + 1) * row_b].copy_from_slice(&raw[sr * row_b..(sr + 1) * row_b]);
                    }
                    return Ok(ConvertedMatrix { codes, params: Vec::new() });
                }
            }
            let mut codes = Vec::new();
            let mut params = Vec::new();
            let mut row_f = vec![0.0f32; cols];
            let mut qbuf = if q8 { vec![0u8; (cols / 32) * 34] } else { Vec::new() };
            if q8 {
                codes.reserve(rows * cols);
                params.reserve(rows * (cols / 32) * 2);
            } else {
                codes.reserve(rows * cols * 2);
            }
            for &(_, sr) in &p.row_map {
                decode_row_any(st, &p.source, sr, cols, &mut row_f)?;
                if q8 {
                    pack_f32_to_q8_0_row(&row_f, &mut qbuf);
                    for blk in qbuf.chunks_exact(34) {
                        params.extend_from_slice(&blk[0..2]);
                        codes.extend_from_slice(&blk[2..34]);
                    }
                } else {
                    for &v in &row_f {
                        codes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                    }
                }
            }
            Ok(ConvertedMatrix { codes, params })
        }
        other => bail!("{}: unsupported sidecar canonical {}", p.out_name, other.name()),
    }
}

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
// GGUF metadata + cache write plan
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
    fn bool_val(&mut self, k: &str, v: bool) {
        self.put_str_raw(k);
        self.buf.extend_from_slice(&7u32.to_le_bytes());
        self.buf.push(u8::from(v));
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
    fn u32_array(&mut self, k: &str, vals: &[u32]) {
        self.put_str_raw(k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&4u32.to_le_bytes());
        self.buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &x in vals {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
        self.n += 1;
    }
    fn str_array(&mut self, k: &str, vals: &[String]) {
        self.put_str_raw(k);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&8u32.to_le_bytes());
        self.buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            self.put_str_raw(s);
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
    GgufBf16FromLinear { name: String, src: SingleSource, cols: usize },
    Matrix(PreparedMatrix),
}

struct Plan {
    kv: KvBuf,
    gguf_plans: Vec<GgufPlan>,
    sidecar: Vec<(String, Canonical, Vec<u64>)>,
    ops: Vec<Op>,
}

impl Plan {
    fn new() -> Self {
        Self {
            kv: KvBuf::new(),
            gguf_plans: Vec::new(),
            sidecar: Vec::new(),
            ops: Vec::new(),
        }
    }

    fn add_gguf_f32(&mut self, name: &str, dims: Vec<u64>, vals: Vec<f32>) {
        self.gguf_plans.push(GgufPlan {
            name: name.to_string(),
            dims,
            ty: GgufType::F32,
            payload_len: Some(vals.len() * 4),
            offset: 0,
        });
        self.ops.push(Op::GgufF32 { name: name.to_string(), vals });
    }

    fn add_norm(&mut self, st: &Safetensors, h: &HfHeaders, gguf_name: &str, hf_norm: &str, fold_one: bool, dim: usize) -> Result<()> {
        let hdr = h.require(hf_norm)?;
        expect_shape(hdr, hf_norm, &[dim])?;
        let raw = st.read_f32(&hdr.raw).with_context(|| format!("read HF tensor {}", hdr.raw))?;
        ensure!(raw.len() == dim, "{hf_norm}: expected {dim} elements, got {}", raw.len());
        let vals: Vec<f32> = if fold_one {
            raw.into_iter().map(|w| (1.0f64 + w as f64) as f32).collect()
        } else {
            raw
        };
        self.add_gguf_f32(gguf_name, vec![dim as u64], vals);
        Ok(())
    }

    fn add_gguf_bf16_2d(&mut self, name: &str, src: SingleSource, cols: usize) {
        let rows = src.rows;
        self.gguf_plans.push(GgufPlan {
            name: name.to_string(),
            dims: vec![cols as u64, rows as u64],
            ty: GgufType::Bf16,
            payload_len: Some(rows * cols * 2),
            offset: 0,
        });
        self.ops.push(Op::GgufBf16FromLinear {
            name: name.to_string(),
            src,
            cols,
        });
    }

    fn add_matrix(
        &mut self,
        out_name: &str,
        dims: Vec<u64>,
        source: SingleSource,
        row_map: Vec<(usize, usize)>,
        dense_q8: bool,
    ) -> Result<()> {
        let prepared = PreparedMatrix::new(out_name.to_string(), dims.clone(), source, row_map, dense_q8)?;
        let gguf_ty = match prepared.canonical {
            Canonical::Nvfp4 => GgufType::Nvfp4,
            Canonical::Q8 => GgufType::Q8_0,
            Canonical::Bf16 => GgufType::Bf16,
            other => bail!("{out_name}: unsupported canonical {}", other.name()),
        };
        self.gguf_plans.push(GgufPlan {
            name: out_name.to_string(),
            dims: dims.clone(),
            ty: gguf_ty,
            payload_len: None,
            offset: 0,
        });
        self.sidecar.push((out_name.to_string(), prepared.canonical, dims));
        if let Some(scale) = &prepared.nvfp4_scale {
            let stem = out_name.strip_suffix(".weight").unwrap_or(out_name);
            self.add_gguf_f32(&format!("{stem}.scale"), vec![scale.len() as u64], scale.clone());
        }
        self.ops.push(Op::Matrix(prepared));
        Ok(())
    }
}

fn read_optional_tokenizer_tokens(dir: &Path, vocab_size: usize) -> Option<Vec<String>> {
    let tj_path = if dir.join("tokenizer.json").is_file() {
        dir.join("tokenizer.json")
    } else if dir.join("tokenizer-compat/tokenizer.json").is_file() {
        dir.join("tokenizer-compat/tokenizer.json")
    } else {
        return None;
    };
    let raw = std::fs::read_to_string(&tj_path).ok()?;
    let root: Value = serde_json::from_str(&raw).ok()?;
    let vocab_obj = root.get("model")?.get("vocab")?.as_object()?;
    let mut tokens = vec![String::new(); vocab_size];
    for (tok, val) in vocab_obj {
        if let Some(id) = val.as_u64() {
            let idx = id as usize;
            if idx < vocab_size {
                tokens[idx] = tok.clone();
            }
        }
    }
    if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(Value::as_u64),
                item.get("content").and_then(Value::as_str),
            ) {
                let idx = id as usize;
                if idx < vocab_size {
                    tokens[idx] = content.to_string();
                }
            }
        }
    }
    Some(tokens)
}

fn build_target_plan(
    dir: &Path,
    st: &Safetensors,
    h: &HfHeaders,
    cfg: &GlimmerTargetHfConfig,
    eff_bf16: bool,
    fp_hex: &str,
) -> Result<Plan> {
    let mut plan = Plan::new();
    let dense_q8 = !eff_bf16;
    let model_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Muse-Glimmer-1.5-30B");

    plan.kv.str("general.architecture", "muse-glimmer");
    plan.kv.str("general.name", model_name);
    plan.kv.u32("muse-glimmer.block_count", cfg.n_layers as u32);
    plan.kv.u32("muse-glimmer.context_length", cfg.ctx_len as u32);
    plan.kv.u32("muse-glimmer.embedding_length", cfg.hidden as u32);
    plan.kv.u32("muse-glimmer.feed_forward_length", cfg.n_ff as u32);
    plan.kv.u32("muse-glimmer.attention.head_count", cfg.head_count as u32);
    plan.kv.u32("muse-glimmer.attention.head_count_kv", cfg.head_count_kv as u32);
    plan.kv.u32("muse-glimmer.attention.key_length", cfg.head_dim as u32);
    plan.kv.u32("muse-glimmer.attention.value_length", cfg.head_dim as u32);
    plan.kv.f32("muse-glimmer.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    plan.kv.f32("muse-glimmer.rope.freq_base", cfg.rope_theta);
    plan.kv.u32("muse-glimmer.attention.sliding_window", cfg.sliding_window as u32);
    plan.kv.bool_array("muse-glimmer.attention.sliding_window_pattern", &cfg.is_swa);
    plan.kv.f32("muse-glimmer.logit_scale", cfg.logit_scale);
    plan.kv.f32("muse-glimmer.final_logit_softcapping", cfg.final_logit_softcapping);
    plan.kv.str("lunatic.hf_fingerprint", fp_hex);
    if let Some(toks) = read_optional_tokenizer_tokens(dir, cfg.vocab) {
        plan.kv.str_array("tokenizer.ggml.tokens", &toks);
    }

    // `embed_tokens` (`NVFP4`, `FP8`, or `BF16`/`F16`/`F32`) -> dequantized `BF16` `token_embd.weight` in `.gguf`
    let emb_src = resolve_linear_source(st, h, "model.embed_tokens", cfg.vocab, cfg.hidden)?;
    plan.add_gguf_bf16_2d("token_embd.weight", emb_src.clone(), cfg.hidden);

    // Final norm (`1.0 + w` folded in F64 -> F32!)
    plan.add_norm(st, h, "output_norm.weight", "model.norm.weight", true, cfg.hidden)?;

    // `lm_head` -> `output.weight` (or tied `embed_tokens` when `tie_word_embeddings` is enabled)
    let out_src = if h.has("lm_head.weight") || h.has("lm_head.weight_packed") {
        resolve_linear_source(st, h, "lm_head", cfg.vocab, cfg.hidden)?
    } else if cfg.tie_word_embeddings {
        emb_src
    } else {
        bail!("missing HF tensor lm_head.weight (and tie_word_embeddings is false)");
    };
    plan.add_matrix(
        "output.weight",
        vec![cfg.hidden as u64, cfg.vocab as u64],
        out_src,
        identity_rows(cfg.vocab),
        dense_q8,
    )?;

    let q_dim = cfg.head_count * cfg.head_dim;
    let kv_dim = cfg.head_count_kv * cfg.head_dim;
    let q_perm = glimmer_qk_row_map(cfg.head_count, cfg.head_dim);
    let k_perm = glimmer_qk_row_map(cfg.head_count_kv, cfg.head_dim);

    for l in 0..cfg.n_layers {
        let hf = |s: &str| format!("model.layers.{l}.{s}");
        let gg = |s: &str| format!("blk.{l}.{s}");

        // All 4 layer RMSNorms on Muse Glimmer target use `1.0 + w` (`fold_one = true`)!
        plan.add_norm(st, h, &gg("attn_norm.weight"), &hf("input_layernorm.weight"), true, cfg.hidden)?;
        plan.add_norm(st, h, &gg("post_attention_norm.weight"), &hf("post_attention_layernorm.weight"), true, cfg.hidden)?;
        plan.add_norm(st, h, &gg("ffn_norm.weight"), &hf("pre_feedforward_layernorm.weight"), true, cfg.hidden)?;
        plan.add_norm(st, h, &gg("post_ffw_norm.weight"), &hf("post_feedforward_layernorm.weight"), true, cfg.hidden)?;

        if h.has(&hf("self_attn.q_norm.weight")) {
            plan.add_norm(st, h, &gg("attn_q_norm.weight"), &hf("self_attn.q_norm.weight"), true, cfg.head_dim)?;
        } else {
            plan.add_gguf_f32(&gg("attn_q_norm.weight"), vec![cfg.head_dim as u64], vec![cfg.qk_scale_factor; cfg.head_dim]);
        }
        if h.has(&hf("self_attn.k_norm.weight")) {
            plan.add_norm(st, h, &gg("attn_k_norm.weight"), &hf("self_attn.k_norm.weight"), true, cfg.head_dim)?;
        } else {
            plan.add_gguf_f32(&gg("attn_k_norm.weight"), vec![cfg.head_dim as u64], vec![1.0f32; cfg.head_dim]);
        }

        // Target `q_proj` and `k_proj` rows are permuted NeoX -> interleaved across ALL layers!
        let q_src = resolve_linear_source(st, h, &hf("self_attn.q_proj"), q_dim, cfg.hidden)?;
        plan.add_matrix(&gg("attn_q.weight"), vec![cfg.hidden as u64, q_dim as u64], q_src, q_perm.clone(), dense_q8)?;
        let k_src = resolve_linear_source(st, h, &hf("self_attn.k_proj"), kv_dim, cfg.hidden)?;
        plan.add_matrix(&gg("attn_k.weight"), vec![cfg.hidden as u64, kv_dim as u64], k_src, k_perm.clone(), dense_q8)?;

        let v_src = resolve_linear_source(st, h, &hf("self_attn.v_proj"), kv_dim, cfg.hidden)?;
        plan.add_matrix(&gg("attn_v.weight"), vec![cfg.hidden as u64, kv_dim as u64], v_src, identity_rows(kv_dim), dense_q8)?;
        let gate_src = resolve_linear_source(st, h, &hf("self_attn.gate_proj"), q_dim, cfg.hidden)?;
        plan.add_matrix(&gg("attn_gate.weight"), vec![cfg.hidden as u64, q_dim as u64], gate_src, identity_rows(q_dim), dense_q8)?;
        let o_src = resolve_linear_source(st, h, &hf("self_attn.o_proj"), cfg.hidden, q_dim)?;
        plan.add_matrix(&gg("attn_output.weight"), vec![q_dim as u64, cfg.hidden as u64], o_src, identity_rows(cfg.hidden), dense_q8)?;

        let fg_src = resolve_linear_source(st, h, &hf("mlp.gate_proj"), cfg.n_ff, cfg.hidden)?;
        plan.add_matrix(&gg("ffn_gate.weight"), vec![cfg.hidden as u64, cfg.n_ff as u64], fg_src, identity_rows(cfg.n_ff), dense_q8)?;
        let fu_src = resolve_linear_source(st, h, &hf("mlp.up_proj"), cfg.n_ff, cfg.hidden)?;
        plan.add_matrix(&gg("ffn_up.weight"), vec![cfg.hidden as u64, cfg.n_ff as u64], fu_src, identity_rows(cfg.n_ff), dense_q8)?;
        let fd_src = resolve_linear_source(st, h, &hf("mlp.down_proj"), cfg.hidden, cfg.n_ff)?;
        plan.add_matrix(&gg("ffn_down.weight"), vec![cfg.n_ff as u64, cfg.hidden as u64], fd_src, identity_rows(cfg.hidden), dense_q8)?;
    }

    Ok(plan)
}

fn build_dflash2_plan(
    dir: &Path,
    st: &Safetensors,
    h: &HfHeaders,
    cfg: &GlimmerDFlash2HfConfig,
    eff_bf16: bool,
    fp_hex: &str,
) -> Result<Plan> {
    let mut plan = Plan::new();
    let dense_q8 = !eff_bf16;
    let model_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Muse-Glimmer-1.5-30B-assistant");

    plan.kv.str("general.architecture", "dflash");
    plan.kv.str("general.name", model_name);
    plan.kv.u32("dflash.block_count", cfg.n_layers as u32);
    plan.kv.u32("dflash.context_length", cfg.ctx_len as u32);
    plan.kv.u32("dflash.embedding_length", cfg.hidden as u32);
    plan.kv.u32("dflash.feed_forward_length", cfg.n_ff as u32);
    plan.kv.u32("dflash.attention.head_count", cfg.head_count as u32);
    plan.kv.u32("dflash.attention.head_count_kv", cfg.head_count_kv as u32);
    plan.kv.u32("dflash.attention.key_length", cfg.head_dim as u32);
    plan.kv.u32("dflash.attention.value_length", cfg.head_dim as u32);
    plan.kv.bool_val("dflash.attention.causal", cfg.causal);
    plan.kv.f32("dflash.rope.freq_base", cfg.rope_theta);
    plan.kv.f32("dflash.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    plan.kv.u32("dflash.block_size", cfg.block_size as u32);
    plan.kv.u32("dflash.conv_kernel_size", cfg.conv_kernel_size as u32);
    plan.kv.u32("dflash.conv_group_size", cfg.conv_group_size as u32);
    plan.kv.u32("dflash.selector_rank", cfg.selector_rank as u32);
    plan.kv.u32("dflash.selector_top_k", cfg.selector_top_k as u32);
    plan.kv.u32("dflash.attention.sliding_window", cfg.sliding_window as u32);
    plan.kv.u32_array("dflash.target_layers", &cfg.target_layers_1based);
    plan.kv.u32("tokenizer.ggml.mask_token_id", cfg.mask_token_id);
    if let Some(ls) = cfg.logit_scale {
        plan.kv.f32("dflash.logit_scale", ls);
    }
    if let Some(sc) = cfg.final_logit_softcapping {
        plan.kv.f32("dflash.final_logit_softcapping", sc);
    }
    plan.kv.str("lunatic.hf_fingerprint", fp_hex);

    let n_taps = cfg.target_layers_1based.len();
    let dyn_dim = cfg.dyn_dim();
    let q_dim = cfg.head_count * cfg.head_dim;
    let kv_dim = cfg.head_count_kv * cfg.head_dim;

    // Candidate selector (`hidden_projection` in `Canonical::Bf16` `.qsc`; codebooks in `GgufType::Bf16` `.gguf`)
    let sel_h_src = resolve_linear_source(st, h, "candidate_selector.hidden_projection", cfg.selector_rank, cfg.hidden)?;
    plan.add_matrix(
        "selector_hidden.weight",
        vec![cfg.hidden as u64, cfg.selector_rank as u64],
        sel_h_src,
        identity_rows(cfg.selector_rank),
        false,
    )?;
    for (hf_cb, gg_cb) in [
        ("candidate_selector.predecessor_codebook", "selector_predecessor.weight"),
        ("candidate_selector.successor_codebook", "selector_successor.weight"),
    ] {
        let cb_hdr = h.require(hf_cb)?;
        expect_shape(cb_hdr, hf_cb, &[cfg.vocab, cfg.selector_rank])?;
        ensure!(
            matches!(cb_hdr.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32),
            "{hf_cb}: unsupported codebook dtype {:?}",
            cb_hdr.dtype
        );
        plan.add_gguf_bf16_2d(
            gg_cb,
            SingleSource {
                rows: cfg.vocab,
                kind: SingleKind::Dense {
                    weight: cb_hdr.raw.clone(),
                    dtype: cb_hdr.dtype,
                },
            },
            cfg.selector_rank,
        );
    }

    // Feature fusion `fc` + UNSHIFTED (`fold_one = false`) norms!
    let fc_src = resolve_linear_source(st, h, "fc", cfg.hidden, n_taps * cfg.hidden)?;
    plan.add_matrix(
        "fc.weight",
        vec![(n_taps * cfg.hidden) as u64, cfg.hidden as u64],
        fc_src,
        identity_rows(cfg.hidden),
        dense_q8,
    )?;
    plan.add_norm(st, h, "enc.output_norm.weight", "hidden_norm.weight", false, cfg.hidden)?;
    plan.add_norm(st, h, "output_norm.weight", "norm.weight", false, cfg.hidden)?;

    for l in 0..cfg.n_layers {
        let hf = |s: &str| format!("layers.{l}.{s}");
        let gg = |s: &str| format!("blk.{l}.{s}");

        // `DFlash2DraftModel` (`model_type = "qwen3"`) uses UNSHIFTED `w` norms (NO `1.0 + w`!)
        plan.add_norm(st, h, &gg("attn_norm.weight"), &hf("input_layernorm.weight"), false, cfg.hidden)?;
        plan.add_norm(st, h, &gg("ffn_norm.weight"), &hf("post_attention_layernorm.weight"), false, cfg.hidden)?;
        plan.add_norm(st, h, &gg("attn_q_norm.weight"), &hf("self_attn.q_norm.weight"), false, cfg.head_dim)?;
        plan.add_norm(st, h, &gg("attn_k_norm.weight"), &hf("self_attn.k_norm.weight"), false, cfg.head_dim)?;

        for (hf_conv, gg_base, gg_proj) in [
            ("attention_conv", "attn_conv_base", "attn_conv_proj.weight"),
            ("mlp_conv", "ffn_conv_base", "ffn_conv_proj.weight"),
        ] {
            let bk_name = hf(&format!("{hf_conv}.base_kernel"));
            let bk_hdr = h.require(&bk_name)?;
            expect_shape(bk_hdr, &bk_name, &[2, 2, cfg.hidden])?;
            let bk_vals = st
                .read_f32(&bk_hdr.raw)
                .with_context(|| format!("read HF tensor {}", bk_hdr.raw))?;
            ensure!(bk_vals.len() == 4 * cfg.hidden, "{bk_name}: expected {} elements", 4 * cfg.hidden);
            plan.add_gguf_f32(&gg(gg_base), vec![cfg.hidden as u64, 2, 2], bk_vals);

            let kp_src = resolve_linear_source(st, h, &hf(&format!("{hf_conv}.kernel_projection")), dyn_dim, cfg.hidden)?;
            plan.add_matrix(
                &gg(gg_proj),
                vec![cfg.hidden as u64, dyn_dim as u64],
                kp_src,
                identity_rows(dyn_dim),
                false,
            )?;
        }

        // `DFlash-2` `q_proj` and `k_proj` are NOT permuted (`gl_df2_q_prep`/`gl_df2_kv_commit` use NeoX `half_d = 64` RoPE)!
        let q_src = resolve_linear_source(st, h, &hf("self_attn.q_proj"), q_dim, cfg.hidden)?;
        plan.add_matrix(&gg("attn_q.weight"), vec![cfg.hidden as u64, q_dim as u64], q_src, identity_rows(q_dim), dense_q8)?;
        let k_src = resolve_linear_source(st, h, &hf("self_attn.k_proj"), kv_dim, cfg.hidden)?;
        plan.add_matrix(&gg("attn_k.weight"), vec![cfg.hidden as u64, kv_dim as u64], k_src, identity_rows(kv_dim), dense_q8)?;
        let v_src = resolve_linear_source(st, h, &hf("self_attn.v_proj"), kv_dim, cfg.hidden)?;
        plan.add_matrix(&gg("attn_v.weight"), vec![cfg.hidden as u64, kv_dim as u64], v_src, identity_rows(kv_dim), dense_q8)?;
        let o_src = resolve_linear_source(st, h, &hf("self_attn.o_proj"), cfg.hidden, q_dim)?;
        plan.add_matrix(&gg("attn_output.weight"), vec![q_dim as u64, cfg.hidden as u64], o_src, identity_rows(cfg.hidden), dense_q8)?;

        let fg_src = resolve_linear_source(st, h, &hf("mlp.gate_proj"), cfg.n_ff, cfg.hidden)?;
        plan.add_matrix(&gg("ffn_gate.weight"), vec![cfg.hidden as u64, cfg.n_ff as u64], fg_src, identity_rows(cfg.n_ff), dense_q8)?;
        let fu_src = resolve_linear_source(st, h, &hf("mlp.up_proj"), cfg.n_ff, cfg.hidden)?;
        plan.add_matrix(&gg("ffn_up.weight"), vec![cfg.hidden as u64, cfg.n_ff as u64], fu_src, identity_rows(cfg.n_ff), dense_q8)?;
        let fd_src = resolve_linear_source(st, h, &hf("mlp.down_proj"), cfg.hidden, cfg.n_ff)?;
        plan.add_matrix(&gg("ffn_down.weight"), vec![cfg.n_ff as u64, cfg.hidden as u64], fd_src, identity_rows(cfg.hidden), dense_q8)?;
    }

    Ok(plan)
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
        let off = if p.payload_len.is_some() { p.offset } else { file_len };
        h.extend_from_slice(&off.to_le_bytes());
    }
    h
}

fn write_linear_as_bf16_at(
    st: &Safetensors,
    f: &File,
    src: &SingleSource,
    cols: usize,
    dst_off: u64,
) -> Result<()> {
    let rows = src.rows;
    match &src.kind {
        SingleKind::Dense { weight, dtype: Dtype::Bf16 } => {
            let (_, raw) = st.raw(weight).with_context(|| format!("read HF tensor {weight}"))?;
            ensure!(raw.len() >= rows * cols * 2, "{weight}: truncated BF16 payload");
            let chunk_rows = 2048usize;
            for r0 in (0..rows).step_by(chunk_rows) {
                let rc = (rows - r0).min(chunk_rows);
                let slice = &raw[r0 * cols * 2..(r0 + rc) * cols * 2];
                f.write_all_at(slice, dst_off + (r0 * cols * 2) as u64)?;
            }
            Ok(())
        }
        SingleKind::Nvfp4 { weight, scale, gs } => {
            let (_, w_raw) = st.raw(weight).with_context(|| format!("read HF tensor {weight}"))?;
            let (_, s_raw) = st.raw(scale).with_context(|| format!("read HF tensor {scale}"))?;
            let w_row_len = cols / 2;
            let s_row_len = cols / 16;
            let n_blocks_row = cols / 64;
            ensure!(w_raw.len() >= rows * w_row_len, "{weight}: truncated NVFP4 codes");
            ensure!(s_raw.len() >= rows * s_row_len, "{scale}: truncated NVFP4 scales");
            let gscale = gs[0];

            let chunk_rows = 2048usize;
            let n_threads = if rows >= 2048 {
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 16)
            } else {
                1
            };
            for r0 in (0..rows).step_by(chunk_rows * n_threads) {
                let batch_rc = (rows - r0).min(chunk_rows * n_threads);
                let mut out = vec![0u8; batch_rc * cols * 2];
                let rows_per = batch_rc.div_ceil(n_threads).max(1);
                std::thread::scope(|s| {
                    for (ti, dst_ch) in out.chunks_mut(rows_per * cols * 2).enumerate() {
                        let br0 = r0 + ti * rows_per;
                        let n_r = dst_ch.len() / (cols * 2);
                        s.spawn(move || {
                            let mut gg_blk_row = vec![0u8; n_blocks_row * 36];
                            let mut frow = vec![0.0f32; cols];
                            for lr in 0..n_r {
                                let sr = br0 + lr;
                                let w_row = &w_raw[sr * w_row_len..(sr + 1) * w_row_len];
                                let s_row = &s_raw[sr * s_row_len..(sr + 1) * s_row_len];
                                for b in 0..n_blocks_row {
                                    let blk = &mut gg_blk_row[b * 36..(b + 1) * 36];
                                    for sub in 0..4 {
                                        let g = b * 4 + sub;
                                        blk[sub] = s_row[g] & 0x7F;
                                        let pg = &w_row[g * 8..g * 8 + 8];
                                        let qb = &mut blk[4 + sub * 8..4 + (sub + 1) * 8];
                                        for j in 0..8 {
                                            let sh = (j & 1) * 4;
                                            let e_lo = (pg[j / 2] >> sh) & 0x0F;
                                            let e_hi = (pg[4 + j / 2] >> sh) & 0x0F;
                                            qb[j] = e_lo | (e_hi << 4);
                                        }
                                    }
                                }
                                dequant_row(Canonical::Nvfp4, &gg_blk_row, &mut frow);
                                let dst_r = &mut dst_ch[lr * cols * 2..(lr + 1) * cols * 2];
                                for (c, &v) in frow.iter().enumerate() {
                                    let b = bf16::from_f32(v * gscale).to_bits().to_le_bytes();
                                    dst_r[c * 2] = b[0];
                                    dst_r[c * 2 + 1] = b[1];
                                }
                            }
                        });
                    }
                });
                f.write_all_at(&out, dst_off + (r0 * cols * 2) as u64)?;
            }
            Ok(())
        }
        SingleKind::Fp8 { .. } | SingleKind::Dense { .. } => {
            let chunk_rows = 1024usize;
            let mut row_f = vec![0.0f32; cols];
            let mut buf = Vec::with_capacity(chunk_rows * cols * 2);
            for r0 in (0..rows).step_by(chunk_rows) {
                let rc = (rows - r0).min(chunk_rows);
                buf.clear();
                for sr in r0..r0 + rc {
                    decode_row_any(st, src, sr, cols, &mut row_f)?;
                    for &v in &row_f {
                        buf.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                    }
                }
                f.write_all_at(&buf, dst_off + (r0 * cols * 2) as u64)?;
            }
            Ok(())
        }
    }
}

fn write_cache_files(
    st: &Safetensors,
    plan: Plan,
    fingerprint: &[u8; 32],
    gguf_path: &Path,
    qsc_path: &Path,
) -> Result<()> {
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

    let mut gguf_plans = plan.gguf_plans;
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
                Op::GgufBf16FromLinear { name, src, cols } => {
                    let off = gg_offsets
                        .get(name.as_str())
                        .copied()
                        .with_context(|| format!("missing GGUF BF16 plan for {name}"))?;
                    write_linear_as_bf16_at(st, &fg, src, *cols, off)?;
                }
                Op::Matrix(pm) => {
                    let converted = convert_prepared_matrix(st, pm)?;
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
