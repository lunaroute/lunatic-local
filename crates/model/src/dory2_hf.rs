//! NVIDIA `Dory2.0-4B-NVFP4` HF checkpoint importer: directory detection,
//! header-only scan and the synthetic GGUF metadata the Dory 2 engine reads.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::safetensors::Dtype;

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

/// The GGUF metadata keys the Dory 2 engine reads, all from `config.json`
/// plus the `layer_pattern` derived from the shard headers.
pub(crate) fn hf_metadata(dir: &Path, headers: &HfHeaders) -> Result<Vec<(String, Kv)>> {
    let cfg_path = dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    let root: Value = serde_json::from_str(&raw)
        .with_context(|| format!("{}: invalid config.json", cfg_path.display()))?;

    let n_layers = cfg_u32(&root, "num_hidden_layers")?;
    let val_heads = cfg_u32(&root, "linear_num_value_heads")?;
    let inner_size = val_heads * cfg_u32(&root, "linear_value_head_dim")?;
    let pattern = derive_layer_pattern(headers, n_layers as usize)?;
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

    let mut kv: Vec<(String, Kv)> = Vec::new();
    let mut push = |k: &str, v: Kv| kv.push((k.to_string(), v));
    push("general.architecture", Kv::Str("dory2".into()));
    push("general.name", Kv::Str(name));
    push("dory2.block_count", Kv::U32(n_layers));
    push(
        "dory2.context_length",
        Kv::U32(cfg_u32(&root, "max_position_embeddings")?),
    );
    push(
        "dory2.embedding_length",
        Kv::U32(cfg_u32(&root, "hidden_size")?),
    );
    push(
        "dory2.feed_forward_length",
        Kv::U32(cfg_u32(&root, "intermediate_size")?),
    );
    push(
        "dory2.attention.head_count",
        Kv::U32(cfg_u32(&root, "num_attention_heads")?),
    );
    push(
        "dory2.attention.head_count_kv",
        Kv::U32(cfg_u32(&root, "num_key_value_heads")?),
    );
    let head_dim = cfg_u32(&root, "head_dim")?;
    push("dory2.attention.key_length", Kv::U32(head_dim));
    push("dory2.attention.value_length", Kv::U32(head_dim));
    push(
        "dory2.attention.layer_norm_rms_epsilon",
        Kv::F32(cfg_f32(&root, "rms_norm_eps")?),
    );
    push(
        "dory2.input_layer_count",
        Kv::U32(cfg_u32(&root, "n_input_layers")?),
    );
    push(
        "dory2.recurrent_layer_count",
        Kv::U32(cfg_u32(&root, "n_recurrent_layers")?),
    );
    push(
        "dory2.output_layer_count",
        Kv::U32(cfg_u32(&root, "n_output_layers")?),
    );
    push("dory2.num_loops", Kv::U32(cfg_u32(&root, "n_recurrent_loops")?));
    push("dory2.layer_pattern", Kv::Str(pattern));
    push(
        "dory2.recurrent_kv_cache_mode",
        Kv::Str(cfg_str(&root, "recurrent_kv_cache_mode")?),
    );
    push(
        "dory2.loop_conditioning.hidden_size",
        Kv::U32(cfg_u32(&root, "loop_conditioning_hidden_size")?),
    );
    push(
        "dory2.loop_conditioning.max_loops",
        Kv::U32(cfg_u32(&root, "loop_conditioning_max_loops")?),
    );
    push(
        "dory2.loop_adapter_rank",
        Kv::U32(cfg_u32(&root, "loop_adapter_rank")?),
    );
    push(
        "dory2.loop_input_mixing",
        Kv::Bool(cfg_bool(&root, "loop_input_mixing")?),
    );
    push(
        "dory2.ssm.conv_kernel",
        Kv::U32(cfg_u32(&root, "linear_conv_kernel_dim")?),
    );
    push("dory2.ssm.inner_size", Kv::U32(inner_size));
    push(
        "dory2.ssm.state_size",
        Kv::U32(cfg_u32(&root, "linear_key_head_dim")?),
    );
    push("dory2.ssm.time_step_rank", Kv::U32(val_heads));
    push(
        "dory2.ssm.group_count",
        Kv::U32(cfg_u32(&root, "linear_num_key_heads")?),
    );
    push(
        "dory2.ssm.householder_count",
        Kv::U32(cfg_u32(&root, "linear_num_householder")?),
    );
    push(
        "tokenizer.ggml.tokens",
        Kv::StrArr(read_tokenizer_tokens(dir)?),
    );
    if let Some(eos) = eos_token_id(dir) {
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
fn eos_token_id(dir: &Path) -> Option<u32> {
    let raw = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let root: Value = serde_json::from_str(&raw).ok()?;
    let v = root.get("eos_token_id")?;
    let id = v.as_u64().or_else(|| v.as_array()?.first()?.as_u64())?;
    u32::try_from(id).ok()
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
