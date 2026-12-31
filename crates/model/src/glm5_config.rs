//! Configuration, directory detection, and memory estimation for GLM-5.3-Flash (`glm5_next`).

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glm5LayerKind {
    Kda,
    Dsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glm5MlpKind {
    Dense,
    Sparse,
}

#[derive(Debug, Clone)]
pub struct Glm5Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub first_k_dense_replace: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub swiglu_limit: f32,
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: usize,
    pub rms_norm_eps: f32,
    pub linear_num_heads: usize,
    pub linear_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_lower_bound: f32,
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_kpool: usize,
    pub index_kpool_always_select_tail: bool,
    pub max_position_embeddings: usize,
    pub eos_token_ids: Vec<u32>,
    pub layer_types: Vec<Glm5LayerKind>,
    pub mlp_layer_types: Vec<Glm5MlpKind>,
    pub is_nvfp4: bool,
}

impl Glm5Config {
    /// Returns `true` if `path` is a directory containing a GLM-5.3-Flash (`glm5_next`) `config.json`.
    pub fn is_glm5_dir(path: &Path) -> bool {
        if !path.is_dir() {
            return false;
        }
        let cfg_path = path.join("config.json");
        let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        if v.get("model_type").and_then(|x| x.as_str()) == Some("glm5_next")
            || v.get("model_type").and_then(|x| x.as_str()) == Some("glm5_next_text")
        {
            return true;
        }
        v.get("architectures")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter().any(|s| {
                    matches!(
                        s.as_str(),
                        Some("Glm5NextForConditionalGeneration" | "Glm5NextForCausalLM")
                    )
                })
            })
            .unwrap_or(false)
    }

    /// Parse `config.json` (and optional `hf_quant_config.json`) from a GLM-5.3-Flash HF directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("read {}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", cfg_path.display()))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_usize = |k: &str, default: Option<usize>| -> Result<usize> {
            match tc.get(k).and_then(|v| v.as_u64()) {
                Some(n) => Ok(n as usize),
                None => default.with_context(|| format!("missing text_config.{k}")),
            }
        };
        let get_f32 = |k: &str, default: f32| -> f32 {
            tc.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(default)
        };
        let get_bool = |k: &str, default: bool| -> bool {
            tc.get(k).and_then(|v| v.as_bool()).unwrap_or(default)
        };

        let vocab_size = get_usize("vocab_size", None)?;
        let hidden_size = get_usize("hidden_size", None)?;
        let num_hidden_layers = get_usize("num_hidden_layers", None)?;
        let first_k_dense_replace = get_usize("first_k_dense_replace", Some(3))?;
        let intermediate_size = get_usize("intermediate_size", None)?;
        let moe_intermediate_size = get_usize("moe_intermediate_size", None)?;
        let n_routed_experts = get_usize("n_routed_experts", None)?;
        let n_shared_experts = get_usize("n_shared_experts", Some(1))?;
        let num_experts_per_tok = get_usize("num_experts_per_tok", Some(8))?;
        let routed_scaling_factor = get_f32("routed_scaling_factor", 2.5);
        let norm_topk_prob = get_bool("norm_topk_prob", true);
        let swiglu_limit = get_f32("swiglu_limit", 10.0);
        let hc_mult = get_usize("hc_mult", Some(4))?;
        let hc_eps = get_f32("hc_eps", 1e-6);
        let hc_sinkhorn_iters = get_usize("hc_sinkhorn_iters", Some(20))?;
        let rms_norm_eps = get_f32("rms_norm_eps", 1e-5);

        let lin_cfg = tc.get("linear_attn_config");
        let linear_num_heads = tc
            .get("linear_num_heads")
            .or_else(|| lin_cfg.and_then(|c| c.get("num_heads")))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .context("missing linear_num_heads")?;
        let linear_head_dim = tc
            .get("linear_head_dim")
            .or_else(|| lin_cfg.and_then(|c| c.get("head_dim")))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .context("missing linear_head_dim")?;
        let linear_conv_kernel_dim = tc
            .get("linear_conv_kernel_dim")
            .or_else(|| lin_cfg.and_then(|c| c.get("short_conv_kernel_size")))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(4);
        let linear_lower_bound = tc
            .get("linear_lower_bound")
            .or_else(|| lin_cfg.and_then(|c| c.get("gate_lower_bound")))
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(-5.0);

        let num_attention_heads = get_usize("num_attention_heads", None)?;
        let q_lora_rank = get_usize("q_lora_rank", None)?;
        let kv_lora_rank = get_usize("kv_lora_rank", None)?;
        let qk_nope_head_dim = get_usize("qk_nope_head_dim", None)?;
        let qk_rope_head_dim = get_usize("qk_rope_head_dim", Some(0))?;
        let v_head_dim = get_usize("v_head_dim", None)?;
        let index_n_heads = get_usize("index_n_heads", Some(32))?;
        let index_head_dim = get_usize("index_head_dim", Some(128))?;
        let index_topk = get_usize("index_topk", Some(2048))?;
        let index_kpool = get_usize("index_kpool", Some(4))?;
        let index_kpool_always_select_tail = get_bool("index_kpool_always_select_tail", true);
        let max_position_embeddings = get_usize("max_position_embeddings", Some(1_048_576))?;

        let eos_token_ids = match tc.get("eos_token_id") {
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as u32))
                .collect(),
            Some(Value::Number(n)) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            _ => vec![154820, 154827, 154829],
        };

        let layer_types: Vec<Glm5LayerKind> = match tc.get("layer_types").and_then(|v| v.as_array()) {
            Some(arr) => arr
                .iter()
                .map(|x| match x.as_str() {
                    Some("linear_attention") => Ok(Glm5LayerKind::Kda),
                    Some("deepseek_sparse_attention" | "indexed_attention") => {
                        Ok(Glm5LayerKind::Dsa)
                    }
                    other => bail!("unsupported glm5_next layer_type: {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?,
            None => bail!("missing text_config.layer_types"),
        };
        let mlp_layer_types: Vec<Glm5MlpKind> =
            match tc.get("mlp_layer_types").and_then(|v| v.as_array()) {
                Some(arr) => arr
                    .iter()
                    .map(|x| match x.as_str() {
                        Some("dense") => Ok(Glm5MlpKind::Dense),
                        Some("sparse") => Ok(Glm5MlpKind::Sparse),
                        other => bail!("unsupported glm5_next mlp_layer_type: {other:?}"),
                    })
                    .collect::<Result<Vec<_>>>()?,
                None => (0..num_hidden_layers)
                    .map(|i| {
                        if i < first_k_dense_replace {
                            Glm5MlpKind::Dense
                        } else {
                            Glm5MlpKind::Sparse
                        }
                    })
                    .collect(),
            };

        ensure!(
            layer_types.len() == num_hidden_layers,
            "layer_types len {} != num_hidden_layers {}",
            layer_types.len(),
            num_hidden_layers
        );
        ensure!(
            mlp_layer_types.len() == num_hidden_layers,
            "mlp_layer_types len {} != num_hidden_layers {}",
            mlp_layer_types.len(),
            num_hidden_layers
        );
        ensure!(hc_mult == 4, "glm5_next requires hc_mult == 4, got {hc_mult}");
        ensure!(
            qk_rope_head_dim == 0,
            "glm5_next requires NoPE MLA (qk_rope_head_dim == 0), got {qk_rope_head_dim}"
        );
        ensure!(
            index_kpool == 4,
            "glm5_next requires index_kpool == 4, got {index_kpool}"
        );
        ensure!(
            linear_conv_kernel_dim == 4,
            "glm5_next requires linear_conv_kernel_dim == 4, got {linear_conv_kernel_dim}"
        );

        let is_nvfp4 = std::fs::read_to_string(dir.join("hf_quant_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|q| {
                q.get("quantization")
                    .and_then(|qq| qq.get("quant_algo"))
                    .and_then(|a| a.as_str())
                    .map(|s| s.eq_ignore_ascii_case("NVFP4"))
            })
            .unwrap_or(false);

        Ok(Self {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            first_k_dense_replace,
            intermediate_size,
            moe_intermediate_size,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            routed_scaling_factor,
            norm_topk_prob,
            swiglu_limit,
            hc_mult,
            hc_eps,
            hc_sinkhorn_iters,
            rms_norm_eps,
            linear_num_heads,
            linear_head_dim,
            linear_conv_kernel_dim,
            linear_lower_bound,
            num_attention_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            index_n_heads,
            index_head_dim,
            index_topk,
            index_kpool,
            index_kpool_always_select_tail,
            max_position_embeddings,
            eos_token_ids,
            layer_types,
            mlp_layer_types,
            is_nvfp4,
        })
    }

    pub fn num_kda_layers(&self) -> usize {
        self.layer_types.iter().filter(|&&k| k == Glm5LayerKind::Kda).count()
    }

    pub fn num_dsa_layers(&self) -> usize {
        self.layer_types.iter().filter(|&&k| k == Glm5LayerKind::Dsa).count()
    }

    /// Estimate `(weights_bytes_per_rank, kv_and_state_bytes_per_rank)` for text-only v1
    /// (skipping `model.visual.*` and Layer 45 MTP).
    pub fn estimate_memory_bytes(&self, ctx_len: usize, tp_size: usize) -> (u64, u64) {
        let tp = tp_size.max(1) as u64;
        let d = self.hidden_size as u64;
        let v = self.vocab_size as u64;

        // NVFP4 bytes per element: 0.5 B codes + 1/16 B fp8_e4m3 scale = 9/16 B = 0.5625 B
        let nvfp4_bytes = |elems: u64| -> u64 {
            if self.is_nvfp4 {
                (elems * 9) / 16
            } else {
                elems * 2
            }
        };

        // Replicated embed_tokens (BF16) + vocab-sharded lm_head (BF16)
        let mut weights_rank: u64 = v * d * 2 + (v * d * 2) / tp;

        for i in 0..self.num_hidden_layers {
            // mHC params (tiny, replicated)
            weights_rank += 2 * ((2 + self.hc_mult as u64) * self.hc_mult as u64) * (self.hc_mult as u64 * d) * 4;
            // Attention / KDA (BF16)
            match self.layer_types[i] {
                Glm5LayerKind::Kda => {
                    let qkv = (self.linear_num_heads * self.linear_head_dim) as u64;
                    let hd = self.linear_head_dim as u64;
                    // Sharded: q, k, v, o, f_b, g_b, b_proj
                    let sharded = (4 * qkv * d + 2 * qkv * hd + self.linear_num_heads as u64 * d) * 2;
                    // Replicated: f_a, g_a
                    let repl = (2 * hd * d) * 2;
                    weights_rank += sharded / tp + repl;
                }
                Glm5LayerKind::Dsa => {
                    let nh = self.num_attention_heads as u64;
                    let ql = self.q_lora_rank as u64;
                    let kvl = self.kv_lora_rank as u64;
                    let qk = self.qk_nope_head_dim as u64;
                    let vd = self.v_head_dim as u64;
                    let sharded = (nh * qk * ql + nh * (qk + vd) * kvl + d * nh * vd) * 2;
                    let idx_w = (self.index_n_heads as u64 * self.index_head_dim as u64 * ql
                        + 2 * self.index_head_dim as u64 * d
                        + self.index_n_heads as u64 * d)
                        * 2;
                    let repl = (ql * d + kvl * d) * 2 + idx_w;
                    weights_rank += sharded / tp + repl;
                }
            }
            // MLP / MoE
            match self.mlp_layer_types[i] {
                Glm5MlpKind::Dense => {
                    let elems = 3 * d * self.intermediate_size as u64;
                    weights_rank += nvfp4_bytes(elems) / tp;
                }
                Glm5MlpKind::Sparse => {
                    let routed_elems =
                        self.n_routed_experts as u64 * 3 * d * self.moe_intermediate_size as u64;
                    let shared_bytes =
                        (self.n_shared_experts as u64 * 3 * d * self.moe_intermediate_size as u64 * 2) / tp;
                    let router_bytes = self.n_routed_experts as u64 * d * 4;
                    weights_rank += nvfp4_bytes(routed_elems) / tp + shared_bytes + router_bytes;
                }
            }
        }

        // KV cache (11 DSA layers, compressed c_kv FP16 + compressed k_pool FP16) + KDA FP32 states
        let ctx = ctx_len as u64;
        let n_dsa = self.num_dsa_layers() as u64;
        let n_kda = self.num_kda_layers() as u64;
        let kv_mla = n_dsa * ctx * self.kv_lora_rank as u64 * 2;
        let kpool_groups = ctx.div_ceil(self.index_kpool as u64);
        let kv_kpool = n_dsa * kpool_groups * self.index_head_dim as u64 * 2;
        let kda_state = n_kda
            * (self.linear_num_heads as u64 / tp)
            * self.linear_head_dim as u64
            * self.linear_head_dim as u64
            * 4;

        (weights_rank, kv_mla + kv_kpool + kda_state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn make_real_config_json() -> String {
        let mut layer_types = Vec::new();
        for i in 0..45 {
            if i % 4 == 3 {
                layer_types.push("\"deepseek_sparse_attention\"");
            } else {
                layer_types.push("\"linear_attention\"");
            }
        }
        let mut mlp_types = Vec::new();
        for i in 0..45 {
            mlp_types.push(if i < 3 { "\"dense\"" } else { "\"sparse\"" });
        }
        format!(
            r#"{{
  "architectures": ["Glm5NextForConditionalGeneration"],
  "model_type": "glm5_next",
  "text_config": {{
    "eos_token_id": [154820, 154827, 154829],
    "first_k_dense_replace": 3,
    "hc_eps": 1e-6,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hidden_size": 4096,
    "index_head_dim": 128,
    "index_kpool": 4,
    "index_kpool_always_select_tail": true,
    "index_n_heads": 32,
    "index_topk": 2048,
    "intermediate_size": 12288,
    "kv_lora_rank": 512,
    "layer_types": [{}],
    "linear_conv_kernel_dim": 4,
    "linear_head_dim": 128,
    "linear_lower_bound": -5.0,
    "linear_num_heads": 64,
    "max_position_embeddings": 1048576,
    "mhc": true,
    "mla_use_nope": true,
    "mlp_layer_types": [{}],
    "model_type": "glm5_next_text",
    "moe_intermediate_size": 2048,
    "n_routed_experts": 288,
    "n_shared_experts": 1,
    "norm_topk_prob": true,
    "num_attention_heads": 64,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 45,
    "num_key_value_heads": 64,
    "q_lora_rank": 1536,
    "qk_nope_head_dim": 256,
    "qk_rope_head_dim": 0,
    "rms_norm_eps": 1e-5,
    "routed_scaling_factor": 2.5,
    "swiglu_limit": 10.0,
    "v_head_dim": 256,
    "vocab_size": 154880
  }}
}}"#,
            layer_types.join(","),
            mlp_types.join(",")
        )
    }

    #[test]
    fn parses_real_nvfp4_config_and_estimates_memory() {
        let dir = std::env::temp_dir().join(format!("glm5_cfg_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), make_real_config_json()).unwrap();
        fs::write(
            dir.join("hf_quant_config.json"),
            r#"{"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4","group_size":16}}"#,
        )
        .unwrap();

        assert!(Glm5Config::is_glm5_dir(&dir));
        let cfg = Glm5Config::from_dir(&dir).unwrap();
        assert_eq!(cfg.num_hidden_layers, 45);
        assert_eq!(cfg.layer_types.iter().filter(|&&k| k == Glm5LayerKind::Kda).count(), 34);
        assert_eq!(cfg.layer_types.iter().filter(|&&k| k == Glm5LayerKind::Dsa).count(), 11);
        assert_eq!(cfg.mlp_layer_types.iter().filter(|&&k| k == Glm5MlpKind::Dense).count(), 3);
        assert_eq!(cfg.mlp_layer_types.iter().filter(|&&k| k == Glm5MlpKind::Sparse).count(), 42);
        assert!(cfg.is_nvfp4);
        assert_eq!(cfg.eos_token_ids, vec![154820, 154827, 154829]);

        let (weights_per_rank, kv_state_per_rank) = cfg.estimate_memory_bytes(131_072, 2);
        let w_gib = weights_per_rank as f64 / (1024.0 * 1024.0 * 1024.0);
        let kv_gib = kv_state_per_rank as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!((84.0..=94.0).contains(&w_gib), "unexpected weights_per_rank GiB: {w_gib:.2}");
        assert!(kv_gib < 2.5, "unexpected kv+state GiB: {kv_gib:.2}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn accepts_indexed_attention_alias_and_rejects_bad_invariants() {
        let dir = std::env::temp_dir().join(format!("glm5_cfg_tiny_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let tiny = r#"{
  "architectures": ["Glm5NextForConditionalGeneration"],
  "model_type": "glm5_next",
  "text_config": {
    "eos_token_id": [154820],
    "first_k_dense_replace": 1,
    "hc_eps": 1e-6,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hidden_size": 128,
    "index_head_dim": 128,
    "index_kpool": 4,
    "index_kpool_always_select_tail": true,
    "index_n_heads": 32,
    "index_topk": 128,
    "intermediate_size": 128,
    "kv_lora_rank": 256,
    "layer_types": ["linear_attention", "indexed_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_head_dim": 128,
    "linear_lower_bound": -5.0,
    "linear_num_heads": 4,
    "max_position_embeddings": 8192,
    "mlp_layer_types": ["dense", "sparse"],
    "moe_intermediate_size": 128,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "norm_topk_prob": true,
    "num_attention_heads": 4,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 2,
    "q_lora_rank": 128,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 0,
    "rms_norm_eps": 1e-5,
    "routed_scaling_factor": 2.5,
    "swiglu_limit": 10.0,
    "v_head_dim": 32,
    "vocab_size": 1024
  }
}"#;
        fs::write(dir.join("config.json"), tiny).unwrap();
        let cfg = Glm5Config::from_dir(&dir).unwrap();
        assert_eq!(cfg.layer_types, vec![Glm5LayerKind::Kda, Glm5LayerKind::Dsa]);
        assert!(!cfg.is_nvfp4);

        let bad_rope = tiny.replace("\"qk_rope_head_dim\": 0", "\"qk_rope_head_dim\": 64");
        fs::write(dir.join("config.json"), bad_rope).unwrap();
        assert!(Glm5Config::from_dir(&dir).is_err());

        let bad_hc = tiny.replace("\"hc_mult\": 4", "\"hc_mult\": 2");
        fs::write(dir.join("config.json"), bad_hc).unwrap();
        assert!(Glm5Config::from_dir(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
