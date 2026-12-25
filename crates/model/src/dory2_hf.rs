//! NVIDIA `Dory2.0-4B-NVFP4` HF checkpoint importer: directory detection,
//! header-only scan, the synthetic GGUF metadata the Dory 2 engine reads, and
//! the two GGUF + `.qsc` cache pairs (native: canonical NVFP4 / MXFP8 → Q8_0 /
//! BF16; `--bf16`: everything BF16).

use crate::dory2::{self, Dory2Config, Dory2LayerKind};
use crate::nemochonk_config::{e4m3_to_f32, mxfp4_e2m1_to_f32, ue8m0_to_f32};
use crate::safetensors::{Dtype, Safetensors};
use anyhow::{bail, ensure, Context, Result};
use gguf::{Gguf, GgufType};
use half::bf16;
use quant::Canonical;
use serde_json::Value;
use sha2::{Digest, Sha256};
use sidecar::{Entry, Sidecar, SidecarHeader, MAGIC, VERSION};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

/// `config.json` with `model_type == "dory2"` or a `Dory2ForCausalLM` architecture entry.
pub fn is_dory2_hf_dir(dir: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    if root.get("model_type").and_then(Value::as_str) == Some("dory2") {
        return true;
    }
    root.get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("Dory2ForCausalLM")))
}

#[derive(Debug, Clone)]
pub(crate) struct HfHeader {
    pub raw: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

#[derive(Debug, Default)]
pub(crate) struct HfHeaders {
    pub map: BTreeMap<String, HfHeader>,
}

impl HfHeaders {
    pub(crate) fn get(&self, name: &str) -> Option<&HfHeader> {
        self.map.get(name)
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub(crate) fn require(&self, name: &str) -> Result<&HfHeader> {
        self.map
            .get(name)
            .with_context(|| format!("missing HF tensor {name}"))
    }
}

/// Read-only header scan over every `*.safetensors` shard in `dir`; keys are the raw HF names.
pub(crate) fn scan_hf_headers(dir: &Path) -> Result<HfHeaders> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("read model dir {}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("{}: no *.safetensors files found", dir.display());
    }
    let mut headers = HfHeaders::default();
    for path in files {
        let mut f = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let file_len = f.metadata()?.len();
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .with_context(|| format!("{}: truncated safetensors header length", path.display()))?;
        let hlen = u64::from_le_bytes(len_buf);
        if hlen == 0 || hlen > 64 << 20 || 8 + hlen > file_len {
            bail!("{}: invalid safetensors header length {hlen}", path.display());
        }
        let mut hdr_buf = vec![0u8; hlen as usize];
        f.read_exact(&mut hdr_buf)
            .with_context(|| format!("{}: truncated safetensors header", path.display()))?;
        let map: serde_json::Map<String, Value> = serde_json::from_slice(&hdr_buf)
            .with_context(|| format!("{}: invalid safetensors JSON", path.display()))?;
        for (raw, val) in map {
            if raw == "__metadata__" {
                continue;
            }
            let obj = val
                .as_object()
                .with_context(|| format!("{raw}: header entry not an object"))?;
            let dtype_s = obj
                .get("dtype")
                .and_then(Value::as_str)
                .with_context(|| format!("{raw}: missing dtype"))?;
            let dtype = Dtype::from_header(dtype_s)
                .with_context(|| format!("{raw}: unsupported dtype {dtype_s}"))?;
            let shape_arr = obj
                .get("shape")
                .and_then(Value::as_array)
                .with_context(|| format!("{raw}: missing shape"))?;
            let shape: Vec<usize> = shape_arr
                .iter()
                .map(|d| {
                    d.as_u64()
                        .map(|v| v as usize)
                        .with_context(|| format!("{raw}: invalid shape dim"))
                })
                .collect::<Result<_>>()?;
            if headers
                .map
                .insert(
                    raw.clone(),
                    HfHeader {
                        raw: raw.clone(),
                        shape,
                        dtype,
                    },
                )
                .is_some()
            {
                bail!("duplicate HF tensor {raw}");
            }
        }
    }
    Ok(headers)
}

/// A GGUF metadata value produced from the HF directory.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kv {
    Str(String),
    U32(u32),
    F32(f32),
    Bool(bool),
    StrArr(Vec<String>),
}

fn cfg_u32(root: &Value, key: &str) -> Result<u32> {
    root.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .with_context(|| format!("config.json: missing or non-integer {key}"))
}

fn cfg_f32(root: &Value, key: &str) -> Result<f32> {
    root.get(key)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .with_context(|| format!("config.json: missing or non-numeric {key}"))
}

fn cfg_bool(root: &Value, key: &str) -> Result<bool> {
    root.get(key)
        .and_then(Value::as_bool)
        .with_context(|| format!("config.json: missing or non-boolean {key}"))
}

fn cfg_str(root: &Value, key: &str) -> Result<String> {
    root.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .with_context(|| format!("config.json: missing or non-string {key}"))
}

/// The `Dory2Config` for a HF checkpoint directory, read from `config.json` and
/// the shard headers alone (the same config `Dory2Config::from_gguf` builds
/// from the cache GGUF).
pub fn hf_config(dir: &Path) -> Result<Dory2Config> {
    let headers = scan_hf_headers(dir)?;
    config_from_headers(dir, &headers)
}

fn config_from_headers(dir: &Path, headers: &HfHeaders) -> Result<Dory2Config> {
    let root = read_config_json(dir)?;
    let tokens = read_tokenizer_tokens(dir)?;
    config_from_parts(&root, headers, &tokens)
}

fn read_config_json(dir: &Path) -> Result<Value> {
    let cfg_path = dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("{}: invalid config.json", cfg_path.display()))
}

fn config_from_parts(root: &Value, headers: &HfHeaders, tokens: &[String]) -> Result<Dory2Config> {
    let n_layers = cfg_u32(root, "num_hidden_layers")? as usize;
    let layers = derive_layer_pattern(headers, n_layers)?
        .chars()
        .map(|c| match c {
            'M' => Ok(Dory2LayerKind::Gdp),
            '*' => Ok(Dory2LayerKind::Attn),
            '-' => Ok(Dory2LayerKind::Mlp),
            other => bail!("dory2.layer_pattern has unknown layer character {other:?}"),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut eos_ids: Vec<u32> = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| *t == "</s>" || *t == "<|im_end|>")
        .map(|(i, _)| i as u32)
        .collect();
    if let Some(e) = eos_token_id(root) {
        eos_ids.push(e);
    }
    eos_ids.sort_unstable();
    eos_ids.dedup();
    Ok(Dory2Config {
        n_embd: cfg_u32(root, "hidden_size")? as usize,
        n_vocab: tokens.len(),
        n_ctx_train: cfg_u32(root, "max_position_embeddings")? as usize,
        n_ff: cfg_u32(root, "intermediate_size")? as usize,
        n_head: cfg_u32(root, "num_attention_heads")? as usize,
        n_head_kv: cfg_u32(root, "num_key_value_heads")? as usize,
        head_dim: cfg_u32(root, "head_dim")? as usize,
        rms_eps: cfg_f32(root, "rms_norm_eps")?,
        layers,
        n_input: cfg_u32(root, "n_input_layers")? as usize,
        n_recurrent: cfg_u32(root, "n_recurrent_layers")? as usize,
        n_output: cfg_u32(root, "n_output_layers")? as usize,
        max_loops: cfg_u32(root, "n_recurrent_loops")? as usize,
        cond_dim: cfg_u32(root, "loop_conditioning_hidden_size")? as usize,
        cond_max_loops: cfg_u32(root, "loop_conditioning_max_loops")? as usize,
        adapter_rank: cfg_u32(root, "loop_adapter_rank")? as usize,
        input_mixing: cfg_bool(root, "loop_input_mixing")?,
        gdp_householder: cfg_u32(root, "linear_num_householder")? as usize,
        gdp_key_heads: cfg_u32(root, "linear_num_key_heads")? as usize,
        gdp_key_dim: cfg_u32(root, "linear_key_head_dim")? as usize,
        gdp_val_heads: cfg_u32(root, "linear_num_value_heads")? as usize,
        gdp_val_dim: cfg_u32(root, "linear_value_head_dim")? as usize,
        gdp_conv_kernel: cfg_u32(root, "linear_conv_kernel_dim")? as usize,
        eos_ids,
    })
}

/// The GGUF metadata keys the Dory 2 engine reads, all from `config.json`
/// plus the `layer_pattern` derived from the shard headers.
pub(crate) fn hf_metadata(dir: &Path, headers: &HfHeaders) -> Result<Vec<(String, Kv)>> {
    let root = read_config_json(dir)?;
    let tokens = read_tokenizer_tokens(dir)?;
    let cfg = config_from_parts(&root, headers, &tokens)?;
    let name = root
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| {
            dir.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("dory2")
                .to_string()
        });
    let pattern: String = cfg
        .layers
        .iter()
        .map(|k| match k {
            Dory2LayerKind::Gdp => 'M',
            Dory2LayerKind::Attn => '*',
            Dory2LayerKind::Mlp => '-',
        })
        .collect();

    let mut kv: Vec<(String, Kv)> = Vec::new();
    let mut push = |k: &str, v: Kv| kv.push((k.to_string(), v));
    push("general.architecture", Kv::Str("dory2".into()));
    push("general.name", Kv::Str(name));
    push("dory2.block_count", Kv::U32(cfg.layers.len() as u32));
    push("dory2.context_length", Kv::U32(cfg.n_ctx_train as u32));
    push("dory2.embedding_length", Kv::U32(cfg.n_embd as u32));
    push("dory2.feed_forward_length", Kv::U32(cfg.n_ff as u32));
    push("dory2.attention.head_count", Kv::U32(cfg.n_head as u32));
    push("dory2.attention.head_count_kv", Kv::U32(cfg.n_head_kv as u32));
    push("dory2.attention.key_length", Kv::U32(cfg.head_dim as u32));
    push("dory2.attention.value_length", Kv::U32(cfg.head_dim as u32));
    push("dory2.attention.layer_norm_rms_epsilon", Kv::F32(cfg.rms_eps));
    push("dory2.input_layer_count", Kv::U32(cfg.n_input as u32));
    push("dory2.recurrent_layer_count", Kv::U32(cfg.n_recurrent as u32));
    push("dory2.output_layer_count", Kv::U32(cfg.n_output as u32));
    push("dory2.num_loops", Kv::U32(cfg.max_loops as u32));
    push("dory2.layer_pattern", Kv::Str(pattern));
    push("dory2.recurrent_kv_cache_mode", Kv::Str(cfg_str(&root, "recurrent_kv_cache_mode")?));
    push("dory2.loop_conditioning.hidden_size", Kv::U32(cfg.cond_dim as u32));
    push("dory2.loop_conditioning.max_loops", Kv::U32(cfg.cond_max_loops as u32));
    push("dory2.loop_adapter_rank", Kv::U32(cfg.adapter_rank as u32));
    push("dory2.loop_input_mixing", Kv::Bool(cfg.input_mixing));
    push("dory2.ssm.conv_kernel", Kv::U32(cfg.gdp_conv_kernel as u32));
    push("dory2.ssm.inner_size", Kv::U32((cfg.gdp_val_heads * cfg.gdp_val_dim) as u32));
    push("dory2.ssm.state_size", Kv::U32(cfg.gdp_key_dim as u32));
    push("dory2.ssm.time_step_rank", Kv::U32(cfg.gdp_val_heads as u32));
    push("dory2.ssm.group_count", Kv::U32(cfg.gdp_key_heads as u32));
    push("dory2.ssm.householder_count", Kv::U32(cfg.gdp_householder as u32));
    push("tokenizer.ggml.tokens", Kv::StrArr(tokens));
    if let Some(eos) = eos_token_id(&root) {
        push("tokenizer.ggml.eos_token_id", Kv::U32(eos));
    }
    Ok(kv)
}

/// One character per layer from the layer's `mixer.*` tensor names: `M` GDP,
/// `*` attention, `-` MLP. `config.json` does not carry the pattern.
fn derive_layer_pattern(headers: &HfHeaders, n_layers: usize) -> Result<String> {
    let mut pattern = String::with_capacity(n_layers);
    for p in 0..n_layers {
        let prefix = format!("model.layers.{p}.mixer.");
        let mut kind: Option<char> = None;
        for name in headers.map.keys() {
            let Some(rest) = name.strip_prefix(&prefix) else {
                continue;
            };
            let k = if rest.starts_with("a_proj") || rest == "A_log" {
                'M'
            } else if rest.starts_with("o_proj") {
                '*'
            } else if rest.starts_with("up_proj") {
                '-'
            } else {
                continue;
            };
            match kind {
                None => kind = Some(k),
                Some(prev) if prev == k => {}
                Some(prev) => bail!("layer {p}: mixer tensors name both {prev:?} and {k:?}"),
            }
        }
        match kind {
            Some(k) => pattern.push(k),
            None => bail!(
                "layer {p}: no mixer.a_proj/A_log, mixer.o_proj or mixer.up_proj tensor names its kind"
            ),
        }
    }
    Ok(pattern)
}

fn put_token(tokens: &mut Vec<String>, id: usize, tok: &str) {
    if tokens.len() <= id {
        tokens.resize(id + 1, String::new());
    }
    tokens[id] = tok.to_string();
}

/// The dense vocabulary `tokenizer.json` actually produces: `model.vocab`
/// followed by `added_tokens`, sized by the highest id (`config.json`'s
/// `vocab_size` is not used; it can disagree with the tokenizer file).
fn read_tokenizer_tokens(dir: &Path) -> Result<Vec<String>> {
    let path = dir.join("tokenizer.json");
    let raw = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    let root: Value = serde_json::from_str(&raw)
        .with_context(|| format!("{}: invalid tokenizer.json", path.display()))?;
    let vocab = root
        .pointer("/model/vocab")
        .and_then(Value::as_object)
        .with_context(|| format!("{}: missing model.vocab", path.display()))?;
    let mut tokens: Vec<String> = Vec::new();
    for (tok, id) in vocab {
        let id = id
            .as_u64()
            .with_context(|| format!("{}: model.vocab[{tok}] id is not an integer", path.display()))?;
        put_token(&mut tokens, id as usize, tok);
    }
    if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
        for item in added {
            let id = item
                .get("id")
                .and_then(Value::as_u64)
                .with_context(|| format!("{}: added_tokens entry without an integer id", path.display()))?;
            let content = item
                .get("content")
                .and_then(Value::as_str)
                .with_context(|| format!("{}: added_tokens entry without content", path.display()))?;
            put_token(&mut tokens, id as usize, content);
        }
    }
    Ok(tokens)
}

/// `config.json`'s `eos_token_id`; a list uses its first entry.
fn eos_token_id(root: &Value) -> Option<u32> {
    let v = root.get("eos_token_id")?;
    let id = v.as_u64().or_else(|| v.as_array()?.first()?.as_u64())?;
    u32::try_from(id).ok()
}

// ---------------------------------------------------------------------------
// Header-only memory budget
// ---------------------------------------------------------------------------

/// Footprint of a HF checkpoint directory, priced from the shard headers alone
/// (no conversion): `weights_bytes` counts the formats the chosen cache keeps,
/// the other fields are the non-weight part of `dory2::dory2_memory_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dory2HfBudget {
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub fixed_bytes: u64,
    /// The chosen cache holds at least one NVFP4 matrix.
    pub nvfp4: bool,
}

pub fn estimate_dory2_hf_budget(dir: &Path, ctx: usize, bf16: bool) -> Result<Dory2HfBudget> {
    let headers = scan_hf_headers(dir)?;
    let cfg = config_from_headers(dir, &headers)?;
    let eff_bf16 = effective_bf16_flag(bf16);
    let planned = plan_tensors(&headers, false)?;
    let mut weights_bytes = 0u64;
    let mut nvfp4 = false;
    if eff_bf16 {
        // Every tensor becomes one BF16 copy of its logical elements.
        for p in &planned {
            weights_bytes += p.dims.iter().product::<u64>() * 2;
        }
    } else {
        // The shards' own bytes: NVFP4 codes + scales + global scale, MXFP8
        // codes + UE8M0 scales, BF16, F32 vectors.
        for hdr in headers.map.values() {
            weights_bytes += (hdr.shape.iter().product::<usize>() * hdr.dtype.size_bytes()) as u64;
        }
        nvfp4 = planned.iter().any(|p| headers.get(&p.hf).is_some_and(|h| h.dtype == Dtype::U8));
    }
    let loops = cfg.max_loops;
    let rest = dory2::dory2_memory_bytes(&cfg, ctx, loops).saturating_sub(dory2::dory2_weight_bytes(&cfg));
    let kv_bytes = (cfg.attn_caches(loops) * ctx * 2 * cfg.n_head_kv * cfg.head_dim * 2) as u64;
    let state_elems =
        cfg.gdp_val_heads * cfg.gdp_val_dim * cfg.gdp_key_dim + cfg.gdp_conv_kernel.saturating_sub(1) * cfg.conv_dim();
    let state_bytes = (cfg.gdp_instances(loops) * state_elems * 4) as u64;
    Ok(Dory2HfBudget {
        weights_bytes,
        kv_bytes,
        state_bytes,
        fixed_bytes: rest.saturating_sub(kv_bytes).saturating_sub(state_bytes),
        nvfp4,
    })
}

// ---------------------------------------------------------------------------
// Cache pairs
// ---------------------------------------------------------------------------

const CACHE_TAG_BF16: &str = "bf16";
const CACHE_TAG_NATIVE: &str = "native";
const CACHE_STEM: &str = ".lunatic-dory2-v2";
const SIDECAR_ALIGN: u64 = 4096;
const GGUF_ALIGN: u64 = 32;

/// Cache paths the `bf16` flag selects for `dir` (the files are an implementation detail).
pub fn dory2_hf_cache_paths(dir: &Path, bf16: bool) -> Result<(PathBuf, PathBuf)> {
    let cache_dir = resolve_cache_dir(dir)?;
    let eff_bf16 = effective_bf16_flag(bf16);
    let stem = if eff_bf16 { format!("{CACHE_STEM}-bf16") } else { CACHE_STEM.to_string() };
    Ok((cache_dir.join(format!("{stem}.gguf")), cache_dir.join(format!("{stem}.qsc"))))
}

/// Open an up-to-date Dory 2 HF cache pair, or build it from `dir`.
pub fn open_or_build_dory2_hf_cache(dir: &Path, bf16: bool) -> Result<(Gguf, Sidecar)> {
    let eff_bf16 = effective_bf16_flag(bf16);
    let tag = if eff_bf16 { CACHE_TAG_BF16 } else { CACHE_TAG_NATIVE };
    let fingerprint = cache_fingerprint(dir, tag, eff_bf16)?;
    let fp_hex = sha256_hex(&fingerprint);
    let (gguf_path, qsc_path) = dory2_hf_cache_paths(dir, eff_bf16)?;

    if let Ok(g) = Gguf::open(&gguf_path) {
        if g.meta.get_str("lunatic.hf_fingerprint") == Some(fp_hex.as_str()) {
            if let Ok(sc) = Sidecar::open(&qsc_path) {
                return Ok((g, sc));
            }
        }
    }

    let headers = scan_hf_headers(dir)?;
    let st = Safetensors::open_dir(dir)?;
    let plan = plan_cache(dir, &headers, &fp_hex, !eff_bf16)?;
    write_cache_files(&st, &plan, &fingerprint, &gguf_path, &qsc_path)?;
    let g = Gguf::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
    let sc = Sidecar::open(&qsc_path).with_context(|| format!("open {}", qsc_path.display()))?;
    Ok((g, sc))
}

fn sha256_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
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
    sha256_hex(&h.finalize()[..8])
}

/// `$LUNATIC_QSC_CACHE_DIR` when set, else the checkpoint dir when writable, else XDG / `/tmp` (as `glimmer_hf`).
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

/// SHA-256 over `config.json`, `tokenizer.json` and every `*.safetensors` `(name, len, mtime_ns)`,
/// plus the format tag and the bf16 bit (same inputs as `glimmer_hf::cache_fingerprint`).
fn cache_fingerprint(dir: &Path, format_tag: &str, eff_bf16: bool) -> Result<[u8; 32]> {
    let mut entries: Vec<(String, u64, u128)> = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read model dir {}", dir.display()))? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name != "config.json" && name != "tokenizer.json" && !name.ends_with(".safetensors") {
            continue;
        }
        let meta = entry.metadata()?;
        let mtime_ns =
            (meta.mtime() as u128) * 1_000_000_000 + (meta.mtime_nsec() as u128).clamp(0, 999_999_999);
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

/// Appendix A: HF tensor name → GGUF tensor name.
fn gguf_tensor_name(hf: &str) -> Option<String> {
    const GLOBAL: &[(&str, &str)] = &[
        ("model.embed_tokens.weight", "token_embd.weight"),
        ("lm_head.weight", "output.weight"),
        ("model.norm_f.weight", "output_norm.weight"),
        ("model.loop_conditioner.mlp.0.weight", "loop_cond_up.weight"),
        ("model.loop_conditioner.mlp.0.bias", "loop_cond_up.bias"),
        ("model.loop_conditioner.mlp.2.weight", "loop_cond_down.weight"),
        ("model.loop_conditioner.mlp.2.bias", "loop_cond_down.bias"),
        ("model.loop_seam.entry_norm.weight", "loop_entry_norm.weight"),
        ("model.loop_seam.entry_gamma.weight", "loop_entry_gamma.weight"),
        ("model.loop_seam.entry_gamma.bias", "loop_entry_gamma.bias"),
        ("model.loop_seam.entry_beta.weight", "loop_entry_beta.weight"),
        ("model.loop_seam.entry_beta.bias", "loop_entry_beta.bias"),
        ("model.loop_seam.exit_gate.weight", "loop_exit_gate.weight"),
        ("model.loop_seam.exit_gate.bias", "loop_exit_gate.bias"),
        ("model.loop_seam.input_mix.weight", "loop_input_mix.weight"),
        ("model.loop_seam.input_mix.bias", "loop_input_mix.bias"),
        ("model.state_update.proj.weight", "state_update.weight"),
        ("model.state_update.proj.bias", "state_update.bias"),
        ("model.state_update.base_alpha_raw", "state_alpha.weight"),
    ];
    const LAYER_TAILS: &[(&str, &str)] = &[
        ("norm.weight", "attn_norm.weight"),
        ("mixer.q_proj.weight", "attn_q.weight"),
        ("mixer.k_proj.weight", "attn_k.weight"),
        ("mixer.v_proj.weight", "attn_v.weight"),
        ("mixer.o_proj.weight", "attn_output.weight"),
        ("mixer.z_proj.weight", "attn_gate.weight"),
        ("mixer.up_proj.weight", "ffn_up.weight"),
        ("mixer.down_proj.weight", "ffn_down.weight"),
        ("mixer.out_proj.weight", "ssm_out.weight"),
        ("mixer.a_proj.weight", "ssm_alpha.weight"),
        ("mixer.b_proj.weight", "ssm_beta.weight"),
        ("mixer.A_log", "ssm_a"),
        ("mixer.dt_bias", "ssm_dt.bias"),
        ("mixer.conv1d.weight", "ssm_conv1d.weight"),
        ("mixer.norm.weight", "ssm_norm.weight"),
        ("loop_conditioning.gamma_head.weight", "loop_gamma.weight"),
        ("loop_conditioning.gamma_head.bias", "loop_gamma.bias"),
        ("loop_conditioning.beta_head.weight", "loop_beta.weight"),
        ("loop_conditioning.beta_head.bias", "loop_beta.bias"),
        ("loop_conditioning.gate_head.weight", "loop_gate.weight"),
        ("loop_conditioning.gate_head.bias", "loop_gate.bias"),
        ("loop_conditioning.adapter_gate.weight", "loop_adapter_gate.weight"),
        ("loop_conditioning.adapter_gate.bias", "loop_adapter_gate.bias"),
        ("loop_conditioning.down_proj.weight", "loop_adapter_down.weight"),
        ("loop_conditioning.up_proj.weight", "loop_adapter_up.weight"),
    ];
    if let Some(&(_, g)) = GLOBAL.iter().find(|(h, _)| *h == hf) {
        return Some(g.to_string());
    }
    let rest = hf.strip_prefix("model.layers.")?;
    let (p, tail) = rest.split_once('.')?;
    if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let &(_, g) = LAYER_TAILS.iter().find(|(h, _)| *h == tail)?;
    Some(format!("blk.{p}.{g}"))
}

/// Matrices `MatW::upload` reads: they live in the `.qsc` sidecar. Everything else the
/// engine reads through `tensor_f32` or the host mapping is a GGUF payload.
fn is_sidecar_matrix(gguf: &str) -> bool {
    if matches!(gguf, "output.weight" | "state_update.weight") {
        return true;
    }
    let Some(rest) = gguf.strip_prefix("blk.") else {
        return false;
    };
    let Some((_, tail)) = rest.split_once('.') else {
        return false;
    };
    matches!(
        tail,
        "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_output.weight"
            | "attn_gate.weight"
            | "ssm_out.weight"
            | "ssm_alpha.weight"
            | "ssm_beta.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
            | "loop_adapter_down.weight"
            | "loop_adapter_up.weight"
    )
}

fn encode_kv(kvs: &[(String, Kv)]) -> (Vec<u8>, u64) {
    fn put_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    let mut buf = Vec::new();
    for (key, val) in kvs {
        put_str(&mut buf, key);
        match val {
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
    (buf, kvs.len() as u64)
}

struct GgufPlan {
    name: String,
    dims: Vec<u64>,
    ty: GgufType,
    payload_len: Option<usize>,
    offset: u64,
}

fn gguf_header_body(kv: &[u8], kv_n: u64, plans: &[GgufPlan], file_len: u64) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&(plans.len() as u64).to_le_bytes());
    h.extend_from_slice(&kv_n.to_le_bytes());
    h.extend_from_slice(kv);
    for p in plans {
        h.extend_from_slice(&(p.name.len() as u64).to_le_bytes());
        h.extend_from_slice(p.name.as_bytes());
        h.extend_from_slice(&(p.dims.len() as u32).to_le_bytes());
        for &d in &p.dims {
            h.extend_from_slice(&d.to_le_bytes());
        }
        let ty_id = match p.ty {
            GgufType::F32 => 0u32,
            GgufType::Q8_0 => 8,
            GgufType::Bf16 => 30,
            GgufType::Nvfp4 => 40,
            other => panic!("unsupported cache GGUF tensor type {}", other.name()),
        };
        h.extend_from_slice(&ty_id.to_le_bytes());
        let off = if p.payload_len.is_some() { p.offset } else { file_len };
        h.extend_from_slice(&off.to_le_bytes());
    }
    h
}

/// What the cache stores for one planned tensor.
#[derive(Clone, Copy)]
enum PlannedKind {
    /// Sidecar matrix in this canonical format; header-only in the GGUF.
    Sidecar(Canonical),
    /// Real BF16 GGUF payload (non-matrix tensor, or a quantized tensor the
    /// engine reads through `tensor_f32`).
    GgufBf16,
    /// F32 `<stem>.scale` holding an NVFP4 `weight_scale_2`.
    Nvfp4Scale,
}

struct Planned {
    hf: String,
    gguf: String,
    /// GGUF dims (`[cols, rows]` for a matrix).
    dims: Vec<u64>,
    kind: PlannedKind,
}

struct CachePlan {
    kv: Vec<u8>,
    kv_n: u64,
    planned: Vec<Planned>,
}

fn plan_cache(dir: &Path, headers: &HfHeaders, fp_hex: &str, native: bool) -> Result<CachePlan> {
    let mut kvs = hf_metadata(dir, headers)?;
    kvs.push(("lunatic.hf_fingerprint".to_string(), Kv::Str(fp_hex.to_string())));
    let (kv, kv_n) = encode_kv(&kvs);
    Ok(CachePlan { kv, kv_n, planned: plan_tensors(headers, native)? })
}

/// Every HF tensor the cache holds (the `weight_scale` / `weight_scale_2`
/// companions are folded into their matrix, or become a `<stem>.scale` entry)
/// with its GGUF dims. `native` keeps the checkpoint's own formats (NVFP4,
/// MXFP8 → Q8_0, BF16); otherwise every sidecar matrix is BF16.
fn plan_tensors(headers: &HfHeaders, native: bool) -> Result<Vec<Planned>> {
    let mut planned: Vec<Planned> = Vec::new();
    for (hf, hdr) in &headers.map {
        if hf.ends_with(".weight_scale") || hf.ends_with(".weight_scale_2") {
            continue;
        }
        let gguf = gguf_tensor_name(hf).with_context(|| format!("{hf}: unrecognised HF tensor"))?;
        if !matches!(hdr.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32 | Dtype::U8 | Dtype::F8E4M3) {
            bail!("{hf}: unsupported tensor dtype {:?}", hdr.dtype);
        }
        let sidecar = is_sidecar_matrix(&gguf);
        let conv1d = hf.ends_with(".mixer.conv1d.weight");
        let (dims, cols) = if conv1d {
            ensure!(
                hdr.shape.len() == 3 && hdr.shape[1] == 1,
                "{hf}: conv1d weight has shape {:?}, expected [cd, 1, K]",
                hdr.shape
            );
            (vec![hdr.shape[2] as u64, hdr.shape[0] as u64], None)
        } else if hdr.dtype == Dtype::U8 {
            // NVFP4 stores two weights per byte.
            ensure!(hdr.shape.len() == 2, "{hf}: NVFP4 weight has shape {:?}, not a matrix", hdr.shape);
            let cols = hdr.shape[1] * 2;
            (vec![cols as u64, hdr.shape[0] as u64], Some(cols))
        } else {
            ensure!(
                (1..=2).contains(&hdr.shape.len()),
                "{hf}: unexpected tensor shape {:?}",
                hdr.shape
            );
            let dims = hdr.shape.iter().rev().map(|&d| d as u64).collect();
            let cols = if hdr.shape.len() == 2 { Some(hdr.shape[1]) } else { None };
            (dims, cols)
        };
        let kind = if sidecar {
            let cols = cols.with_context(|| format!("{hf}: sidecar tensor is not a matrix"))?;
            match hdr.dtype {
                Dtype::U8 if native => {
                    ensure!(cols % 64 == 0, "{hf}: NVFP4 matrix width {cols} is not a multiple of 64");
                    PlannedKind::Sidecar(Canonical::Nvfp4)
                }
                Dtype::F8E4M3 if native => {
                    ensure!(cols % 32 == 0, "{hf}: matrix width {cols} is not a multiple of 32");
                    PlannedKind::Sidecar(Canonical::Q8)
                }
                _ => {
                    ensure!(cols % 32 == 0, "{hf}: matrix width {cols} is not a multiple of 32");
                    PlannedKind::Sidecar(Canonical::Bf16)
                }
            }
        } else {
            PlannedKind::GgufBf16
        };
        let nvfp4_scale = native && matches!(kind, PlannedKind::Sidecar(Canonical::Nvfp4));
        planned.push(Planned { hf: hf.clone(), gguf: gguf.clone(), dims, kind });
        if nvfp4_scale {
            let stem = gguf.strip_suffix(".weight").unwrap_or(&gguf);
            planned.push(Planned {
                hf: hf.clone(),
                gguf: format!("{stem}.scale"),
                dims: vec![1],
                kind: PlannedKind::Nvfp4Scale,
            });
        }
    }
    Ok(planned)
}

/// ModelOpt NVFP4 codes/scales of one matrix: `(rows, cols, codes, scales)`.
fn nvfp4_streams<'a>(st: &'a Safetensors, hf: &str, shape: &[usize]) -> Result<(usize, usize, &'a [u8], &'a [u8])> {
    ensure!(shape.len() == 2, "{hf}: NVFP4 weight is not a matrix");
    let (rows, cols) = (shape[0], shape[1] * 2);
    ensure!(cols % 16 == 0, "{hf}: NVFP4 width {cols} is not a multiple of 16");
    let base = hf.strip_suffix(".weight").unwrap_or(hf);
    let (v, codes) = st.raw(hf)?;
    ensure!(v.dtype == Dtype::U8, "{hf}: NVFP4 weight is {:?}, not U8", v.dtype);
    let (sv, scales) = st
        .raw(&format!("{base}.weight_scale"))
        .with_context(|| format!("{hf}: missing NVFP4 weight_scale"))?;
    ensure!(sv.dtype == Dtype::F8E4M3, "{base}.weight_scale is {:?}, not F8_E4M3", sv.dtype);
    ensure!(
        sv.shape == [rows, cols / 16],
        "{base}.weight_scale has shape {:?}, expected [{rows}, {}]",
        sv.shape,
        cols / 16
    );
    ensure!(codes.len() >= rows * (cols / 2), "{hf}: truncated NVFP4 codes");
    Ok((rows, cols, codes, scales))
}

/// The scalar global NVFP4 scale `weight_scale_2` of the matrix named `hf`.
fn read_nvfp4_scale_2(st: &Safetensors, hf: &str) -> Result<f32> {
    let base = hf.strip_suffix(".weight").unwrap_or(hf);
    let (s2v, s2_raw) = st
        .raw(&format!("{base}.weight_scale_2"))
        .with_context(|| format!("{hf}: missing NVFP4 weight_scale_2"))?;
    ensure!(s2v.dtype == Dtype::F32, "{base}.weight_scale_2 is {:?}, not F32", s2v.dtype);
    ensure!(
        s2v.shape.is_empty() || s2v.shape == [1],
        "{base}.weight_scale_2 has shape {:?}, expected a scalar",
        s2v.shape
    );
    ensure!(s2_raw.len() >= 4, "{base}.weight_scale_2 is truncated");
    Ok(f32::from_le_bytes(s2_raw[..4].try_into().unwrap()))
}

/// ModelOpt NVFP4 (`e2m1[code] * e4m3(scale_byte) * weight_scale_2`) row-major f32 values.
fn dequant_nvfp4(st: &Safetensors, hf: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let (rows, cols, codes, scales) = nvfp4_streams(st, hf, shape)?;
    let s2 = read_nvfp4_scale_2(st, hf)?;
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        for g in 0..cols / 16 {
            let sc = e4m3_to_f32(scales[r * (cols / 16) + g]) * s2;
            let pg = &codes[r * (cols / 2) + g * 8..][..8];
            for k in 0..4 {
                out[r * cols + g * 16 + 2 * k] = mxfp4_e2m1_to_f32(pg[k] & 0xF) * sc;
                out[r * cols + g * 16 + 2 * k + 1] = mxfp4_e2m1_to_f32(pg[k] >> 4) * sc;
                out[r * cols + g * 16 + 8 + 2 * k] = mxfp4_e2m1_to_f32(pg[4 + k] & 0xF) * sc;
                out[r * cols + g * 16 + 9 + 2 * k] = mxfp4_e2m1_to_f32(pg[4 + k] >> 4) * sc;
            }
        }
    }
    Ok(out)
}

/// MXFP8 (`e4m3[code] * 2^(ue8m0 - 127)`) row-major f32 values.
fn dequant_mxfp8(st: &Safetensors, hf: &str, shape: &[usize]) -> Result<Vec<f32>> {
    ensure!(shape.len() == 2, "{hf}: MXFP8 weight is not a matrix");
    let (rows, cols) = (shape[0], shape[1]);
    ensure!(cols % 32 == 0, "{hf}: MXFP8 width {cols} is not a multiple of 32");
    let base = hf.strip_suffix(".weight").unwrap_or(hf);
    let (v, codes) = st.raw(hf)?;
    ensure!(v.dtype == Dtype::F8E4M3, "{hf}: MXFP8 weight is {:?}, not F8_E4M3", v.dtype);
    let (sv, scales) = st
        .raw(&format!("{base}.weight_scale"))
        .with_context(|| format!("{hf}: missing MXFP8 weight_scale"))?;
    ensure!(sv.dtype == Dtype::U8, "{base}.weight_scale is {:?}, not U8", sv.dtype);
    ensure!(
        sv.shape == [rows, cols / 32],
        "{base}.weight_scale has shape {:?}, expected [{rows}, {}]",
        sv.shape,
        cols / 32
    );
    Ok(codes
        .iter()
        .enumerate()
        .map(|(i, &b)| e4m3_to_f32(b) * ue8m0_to_f32(scales[i / 32]))
        .collect())
}

/// ModelOpt NVFP4 row → canonical 64-weight blocks: per 16-weight group one
/// F8 scale byte (sign bit masked) and 8 code bytes (`lo` = weight `j`, `hi` =
/// weight `j + 8` of the group). Copied from `glimmer_hf::pack_modelopt_nvfp4_row_streams`.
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

/// Canonical `Canonical::Nvfp4` codes/params of one ModelOpt NVFP4 matrix.
/// The global `weight_scale_2` stays out of the blocks; it becomes `<stem>.scale`.
fn pack_nvfp4(st: &Safetensors, hf: &str) -> Result<(Vec<u8>, Vec<u8>)> {
    let (v, _) = st.raw(hf)?;
    let shape = v.shape.clone();
    let (rows, cols, w_raw, s_raw) = nvfp4_streams(st, hf, &shape)?;
    ensure!(cols % 64 == 0, "{hf}: NVFP4 matrix width {cols} is not a multiple of 64");
    let bpr = cols / 64;
    let mut codes = vec![0u8; rows * bpr * 32];
    let mut params = vec![0u8; rows * bpr * 4];
    for r in 0..rows {
        let w_row = &w_raw[r * (cols / 2)..][..cols / 2];
        let s_row = &s_raw[r * (cols / 16)..][..cols / 16];
        pack_modelopt_nvfp4_row_streams(
            w_row,
            s_row,
            cols,
            &mut codes[r * bpr * 32..][..bpr * 32],
            &mut params[r * bpr * 4..][..bpr * 4],
        );
    }
    Ok((codes, params))
}

/// Canonical `Canonical::Q8` codes/params of one MXFP8 matrix: decode to f32,
/// then per-32 Q8_0 with f16 scale `amax * (1 / 127)` and round-to-nearest-even
/// (the rounding of `dory2_gpu::quantize_bf16_bytes`).
fn pack_mxfp8_q8(st: &Safetensors, hf: &str) -> Result<(Vec<u8>, Vec<u8>)> {
    let (v, _) = st.raw(hf)?;
    let shape = v.shape.clone();
    ensure!(shape.len() == 2, "{hf}: MXFP8 weight is not a matrix");
    let (rows, cols) = (shape[0], shape[1]);
    ensure!(cols % 32 == 0, "{hf}: matrix width {cols} is not a multiple of 32");
    let vals = dequant_mxfp8(st, hf, &shape)?;
    let nb = cols / 32;
    let mut codes = vec![0u8; rows * cols];
    let mut params = vec![0u8; rows * nb * 2];
    for r in 0..rows {
        for b in 0..nb {
            let blk = &vals[r * cols + b * 32..][..32];
            let amax = blk.iter().fold(0f32, |m, &x| m.max(x.abs()));
            let d_h = half::f16::from_f32(amax * (1.0 / 127.0));
            params[(r * nb + b) * 2..][..2].copy_from_slice(&d_h.to_bits().to_le_bytes());
            let d = d_h.to_f32();
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let cb = &mut codes[r * cols + b * 32..][..32];
            for j in 0..32 {
                cb[j] = (blk[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
    }
    Ok((codes, params))
}

fn sidecar_gguf_type(c: Canonical) -> GgufType {
    match c {
        Canonical::Bf16 => GgufType::Bf16,
        Canonical::Q8 => GgufType::Q8_0,
        Canonical::Nvfp4 => GgufType::Nvfp4,
        other => panic!("unsupported sidecar canonical {}", other.name()),
    }
}

/// GGUF-layout BF16 bytes of one planned tensor.
fn load_bf16_bytes(st: &Safetensors, p: &Planned) -> Result<Vec<u8>> {
    let (v, _) = st.raw(&p.hf).with_context(|| format!("read HF tensor {}", p.hf))?;
    let vals = match v.dtype {
        Dtype::Bf16 | Dtype::F16 | Dtype::F32 => st.read_f32(&p.hf)?,
        Dtype::U8 => dequant_nvfp4(st, &p.hf, &v.shape)?,
        Dtype::F8E4M3 => dequant_mxfp8(st, &p.hf, &v.shape)?,
        other => bail!("{}: unsupported tensor dtype {other:?}", p.hf),
    };
    let vals: Vec<f32> = if p.hf.ends_with(".mixer.A_log") {
        // The GGUF stores `ssm_a = -exp(A_log)`; the HF checkpoint `A_log`.
        vals.into_iter().map(|v| -v.exp()).collect()
    } else {
        // `mixer.conv1d.weight` is `[cd, 1, K]` in HF and `[K, cd]` in the GGUF, but the
        // official GGUF keeps the HF flat order (channel-major, `c * K + k`), so the bytes
        // are copied verbatim.
        vals
    };
    ensure!(
        vals.len() as u64 == p.dims.iter().product::<u64>(),
        "{}: {} values for dims {:?}",
        p.hf,
        vals.len(),
        p.dims
    );
    Ok(vals.iter().flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes()).collect())
}

fn write_cache_files(
    st: &Safetensors,
    plan: &CachePlan,
    fingerprint: &[u8; 32],
    gguf_path: &Path,
    qsc_path: &Path,
) -> Result<()> {
    let mut gguf_plans: Vec<GgufPlan> = Vec::with_capacity(plan.planned.len());
    for p in &plan.planned {
        let elems: u64 = p.dims.iter().product();
        let (ty, payload_len) = match p.kind {
            PlannedKind::Sidecar(c) => (sidecar_gguf_type(c), None),
            PlannedKind::GgufBf16 => (GgufType::Bf16, Some(elems as usize * 2)),
            PlannedKind::Nvfp4Scale => (GgufType::F32, Some(4)),
        };
        gguf_plans.push(GgufPlan {
            name: p.gguf.clone(),
            dims: p.dims.clone(),
            ty,
            payload_len,
            offset: 0,
        });
    }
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
            .planned
            .iter()
            .filter_map(|p| match p.kind {
                PlannedKind::Sidecar(c) => Some(Entry::new(p.gguf.clone(), c, p.dims.clone())),
                _ => None,
            })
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

    let probe_hdr_len = gguf_header_body(&plan.kv, plan.kv_n, &gguf_plans, 0).len() as u64;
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
    let mut gguf_header = gguf_header_body(&plan.kv, plan.kv_n, &gguf_plans, gguf_file_len);
    gguf_header.resize(gg_data_start as usize, 0);

    let qsc_tmp = tmp_sibling(qsc_path);
    let gguf_tmp = tmp_sibling(gguf_path);
    let res = (|| -> Result<()> {
        let fq = File::create(&qsc_tmp).with_context(|| format!("create {}", qsc_tmp.display()))?;
        fq.set_len(qsc_total)?;
        fq.write_all_at(&hdr.to_bytes(), 0)?;
        let fg = File::create(&gguf_tmp).with_context(|| format!("create {}", gguf_tmp.display()))?;
        fg.set_len(gguf_file_len)?;
        fg.write_all_at(&gguf_header, 0)?;

        let mut sc_i = 0usize;
        for (p, gp) in plan.planned.iter().zip(&gguf_plans) {
            match p.kind {
                PlannedKind::GgufBf16 => {
                    let bytes = load_bf16_bytes(st, p)?;
                    fg.write_all_at(&bytes, gg_data_start + gp.offset)?;
                }
                PlannedKind::Nvfp4Scale => {
                    let s2 = read_nvfp4_scale_2(st, &p.hf)?;
                    fg.write_all_at(&s2.to_le_bytes(), gg_data_start + gp.offset)?;
                }
                PlannedKind::Sidecar(canon) => {
                    let (codes, params) = match canon {
                        Canonical::Bf16 => (load_bf16_bytes(st, p)?, Vec::new()),
                        Canonical::Q8 => pack_mxfp8_q8(st, &p.hf)?,
                        Canonical::Nvfp4 => pack_nvfp4(st, &p.hf)?,
                        other => bail!("{}: unsupported sidecar canonical {}", p.hf, other.name()),
                    };
                    let e = &hdr.tensors[sc_i];
                    ensure!(
                        codes.len() as u64 == e.codes_len && params.len() as u64 == e.params_len,
                        "{}: {} code / {} param bytes for sidecar entry {} (expected {}, {})",
                        p.hf,
                        codes.len(),
                        params.len(),
                        e.name,
                        e.codes_len,
                        e.params_len
                    );
                    fq.write_all_at(&codes, e.codes_off)?;
                    if !params.is_empty() {
                        fq.write_all_at(&params, e.params_off)?;
                    }
                    sc_i += 1;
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
    use super::*;
    use tempfile::tempdir;

    fn toy_headers(kinds: &str) -> HfHeaders {
        let mut map = BTreeMap::new();
        for (p, c) in kinds.chars().enumerate() {
            let (file, rows) = match c {
                'M' => ("mixer.a_proj.weight", 96),
                '*' => ("mixer.o_proj.weight", 128),
                '-' => ("mixer.up_proj.weight", 256),
                other => panic!("bad kind {other}"),
            };
            let name = format!("model.layers.{p}.{file}");
            map.insert(
                name.clone(),
                HfHeader { raw: name, shape: vec![rows, 128], dtype: Dtype::Bf16 },
            );
        }
        HfHeaders { map }
    }

    fn toy_config() -> &'static str {
        r#"{
          "model_type": "dory2",
          "architectures": ["Dory2ForCausalLM"],
          "num_hidden_layers": 3,
          "max_position_embeddings": 262144,
          "hidden_size": 3072,
          "intermediate_size": 12288,
          "num_attention_heads": 24,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "rms_norm_eps": 1e-5,
          "n_input_layers": 1,
          "n_recurrent_layers": 1,
          "n_output_layers": 1,
          "n_recurrent_loops": 4,
          "recurrent_kv_cache_mode": "per_loop",
          "loop_conditioning_hidden_size": 256,
          "loop_conditioning_max_loops": 4,
          "loop_adapter_rank": 256,
          "loop_input_mixing": true,
          "linear_conv_kernel_dim": 4,
          "linear_num_value_heads": 96,
          "linear_value_head_dim": 32,
          "linear_key_head_dim": 64,
          "linear_num_key_heads": 8,
          "linear_num_householder": 3,
          "eos_token_id": 11,
          "vocab_size": 2
        }"#
    }

    #[test]
    fn detects_dory2_dir() {
        let d = tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), r#"{"model_type":"dory2"}"#).unwrap();
        assert!(is_dory2_hf_dir(d.path()));
        std::fs::write(d.path().join("config.json"), r#"{"model_type":"qwen35"}"#).unwrap();
        assert!(!is_dory2_hf_dir(d.path()));
    }

    #[test]
    fn layer_pattern_from_tensor_names() {
        // layer 0 GDP, layer 1 attention, layer 2 MLP, layer 3 has nothing -> error
        let mut m = BTreeMap::new();
        for (name, shape) in [
            ("model.layers.0.mixer.a_proj.weight", vec![96, 128]),
            ("model.layers.1.mixer.o_proj.weight", vec![128, 128]),
            ("model.layers.2.mixer.up_proj.weight", vec![256, 128]),
        ] {
            m.insert(name.to_string(), HfHeader { raw: name.into(), shape, dtype: Dtype::Bf16 });
        }
        let h = HfHeaders { map: m };
        assert_eq!(derive_layer_pattern(&h, 3).unwrap(), "M*-");
        let err = derive_layer_pattern(&h, 4).unwrap_err().to_string();
        assert!(err.contains("layer 3"), "{err}");
    }

    #[test]
    fn scans_shard_headers() {
        let d = tempdir().unwrap();
        let hdr = r#"{"__metadata__":{"format":"pt"},
            "model.layers.0.mixer.a_proj.weight":{"dtype":"U8","shape":[48,64],"data_offsets":[0,3072]}}"#;
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(hdr.as_bytes());
        std::fs::write(d.path().join("model-00001-of-00002.safetensors"), &buf).unwrap();
        let h = scan_hf_headers(d.path()).unwrap();
        assert!(h.has("model.layers.0.mixer.a_proj.weight"));
        let hdr = h.require("model.layers.0.mixer.a_proj.weight").unwrap();
        assert_eq!(hdr.raw, "model.layers.0.mixer.a_proj.weight");
        assert_eq!(hdr.shape, vec![48, 64]);
        assert_eq!(hdr.dtype, Dtype::U8);
        assert!(h.get("model.layers.1.mixer.o_proj.weight").is_none());
    }

    #[test]
    fn added_tokens_keep_the_vocab_size() {
        let d = tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), toy_config()).unwrap();
        // vocab has 2 entries, config.json claims 2, one added_token at id 2 -> 3 tokens.
        std::fs::write(
            d.path().join("tokenizer.json"),
            r#"{"model":{"vocab":{"a":0,"b":1}},
                "added_tokens":[{"id":2,"content":"<extra>"},{"id":4,"content":"<far>"}]}"#,
        )
        .unwrap();
        let meta = hf_metadata(d.path(), &toy_headers("M*-")).unwrap();
        let tokens = meta
            .iter()
            .find(|(k, _)| k == "tokenizer.ggml.tokens")
            .expect("tokenizer.ggml.tokens");
        let Kv::StrArr(tokens) = &tokens.1 else { panic!("tokens not a StrArr") };
        assert_eq!(tokens, &vec!["a".to_string(), "b".to_string(), "<extra>".into(), String::new(), "<far>".into()]);
        let eos = meta.iter().find(|(k, _)| k == "tokenizer.ggml.eos_token_id");
        assert_eq!(eos.map(|(_, v)| v), Some(&Kv::U32(11)));
    }

    #[test]
    fn metadata_covers_appendix_b() {
        let d = tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), toy_config()).unwrap();
        std::fs::write(d.path().join("tokenizer.json"), r#"{"model":{"vocab":{"a":0,"b":1}}}"#).unwrap();
        let meta = hf_metadata(d.path(), &toy_headers("M*-")).unwrap();
        let got: BTreeMap<&str, &Kv> = meta.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let s = |v: &str| Kv::Str(v.to_string());
        assert_eq!(got["general.architecture"], &s("dory2"));
        assert_eq!(
            got["general.name"],
            &s(d.path().file_name().unwrap().to_str().unwrap())
        );
        assert_eq!(got["dory2.block_count"], &Kv::U32(3));
        assert_eq!(got["dory2.context_length"], &Kv::U32(262144));
        assert_eq!(got["dory2.embedding_length"], &Kv::U32(3072));
        assert_eq!(got["dory2.feed_forward_length"], &Kv::U32(12288));
        assert_eq!(got["dory2.attention.head_count"], &Kv::U32(24));
        assert_eq!(got["dory2.attention.head_count_kv"], &Kv::U32(8));
        assert_eq!(got["dory2.attention.key_length"], &Kv::U32(128));
        assert_eq!(got["dory2.attention.value_length"], &Kv::U32(128));
        assert_eq!(got["dory2.attention.layer_norm_rms_epsilon"], &Kv::F32(1e-5));
        assert_eq!(got["dory2.input_layer_count"], &Kv::U32(1));
        assert_eq!(got["dory2.recurrent_layer_count"], &Kv::U32(1));
        assert_eq!(got["dory2.output_layer_count"], &Kv::U32(1));
        assert_eq!(got["dory2.num_loops"], &Kv::U32(4));
        assert_eq!(got["dory2.layer_pattern"], &s("M*-"));
        assert_eq!(got["dory2.recurrent_kv_cache_mode"], &s("per_loop"));
        assert_eq!(got["dory2.loop_conditioning.hidden_size"], &Kv::U32(256));
        assert_eq!(got["dory2.loop_conditioning.max_loops"], &Kv::U32(4));
        assert_eq!(got["dory2.loop_adapter_rank"], &Kv::U32(256));
        assert_eq!(got["dory2.loop_input_mixing"], &Kv::Bool(true));
        assert_eq!(got["dory2.ssm.conv_kernel"], &Kv::U32(4));
        assert_eq!(got["dory2.ssm.inner_size"], &Kv::U32(3072));
        assert_eq!(got["dory2.ssm.state_size"], &Kv::U32(64));
        assert_eq!(got["dory2.ssm.time_step_rank"], &Kv::U32(96));
        assert_eq!(got["dory2.ssm.group_count"], &Kv::U32(8));
        assert_eq!(got["dory2.ssm.householder_count"], &Kv::U32(3));
        assert_eq!(got["tokenizer.ggml.tokens"], &Kv::StrArr(vec!["a".into(), "b".into()]));
        assert_eq!(got["tokenizer.ggml.eos_token_id"], &Kv::U32(11));
    }
}
