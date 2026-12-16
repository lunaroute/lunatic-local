//! HuggingFace `config.json` schema for Qwen4 (`qwen4_moe` / `qwen4_exp`) and
//! `DFlash2DraftModel` (`RadixArk/Qwen4-35B-A3B-Dflash2`).

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4HfConfig {
    pub model_type: String,
    pub hidden_size: usize,              // 2048
    pub num_hidden_layers: usize,        // 40
    pub vocab_size: usize,               // 248320
    pub max_position_embeddings: usize,  // 1048576
    pub rms_norm_eps: f32,               // 1e-6
    pub eos_token_id: u32,               // 248044 (PLE n-gram reset EOS)
    pub image_token_id: u32,             // 248056
    // Hyper-Connections
    pub hc_count: usize,                 // 4
    pub hc_lowrank: usize,               // 256
    // QSA Attention + IMRoPE + Lightning Indexer
    pub num_attention_heads: usize,      // 16
    pub num_key_value_heads: usize,      // 2
    pub head_dim: usize,                 // 256
    pub rotary_dim: usize,               // 64
    pub rope_theta: f32,                 // 10_000_000.0
    pub is_linear_layer: Vec<bool>,      // len = num_hidden_layers (true = GDN, false = QSA)
    pub indexer_n_heads: usize,          // 4
    pub indexer_kv_heads: usize,         // 1
    pub indexer_head_dim: usize,         // 128
    pub indexer_budget: usize,           // 2048
    pub indexer_compress_ratio: usize,   // 4
    // Gated DeltaNet (GDN)
    pub linear_conv_kernel_dim: usize,   // 4
    pub linear_key_head_dim: usize,      // 128
    pub linear_value_head_dim: usize,    // 128
    pub linear_num_key_heads: usize,     // 16
    pub linear_num_value_heads: usize,   // 32
    pub gdn_sigmoid_gate: bool,          // true ("sigmoid")
    // MoE + Shared Expert
    pub num_experts: usize,              // 256
    pub num_experts_per_tok: usize,      // 8
    pub moe_intermediate_size: usize,    // 512
    pub shared_expert_intermediate_size: usize, // 512
    // PLE (0-indexed layer ID, e.g. HF ple_layer_ids=[2] -> Some(1))
    pub ple_layer: Option<usize>,        // Some(1)
    pub ple_embed_dim: usize,            // 2048
    pub ple_conv_kernel_size: usize,     // 4
    pub ngram_size: usize,               // 3
    pub heads_per_ngram: usize,          // 8
    pub split_ngram_parts: usize,        // 128
    // Built-in MTP
    pub mtp_num_hidden_layers: usize,    // 1
    pub tie_word_embeddings: bool,
}

impl Qwen4HfConfig {
    pub fn is_qwen4_dir(dir: &Path) -> bool {
        let Ok(s) = std::fs::read_to_string(dir.join("config.json")) else {
            return false;
        };
        let Ok(v) = serde_json::from_str::<Value>(&s) else {
            return false;
        };
        Self::is_qwen4_json(&v)
    }

    pub fn is_qwen4_json(v: &Value) -> bool {
        let mt = v.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
        if mt.starts_with("qwen4") {
            return true;
        }
        if let Some(tc) = v.get("text_config") {
            let tmt = tc.get("model_type").and_then(|x| x.as_str()).unwrap_or("");
            if tmt.starts_with("qwen4") {
                return true;
            }
        }
        v.get("architectures")
            .and_then(|a| a.as_array())
            .is_some_and(|arr| arr.iter().any(|x| x.as_str().is_some_and(|s| s.starts_with("Qwen4"))))
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let raw = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let root: Value = serde_json::from_str(&raw).with_context(|| format!("parse {}", path.display()))?;
        Self::from_json(&root)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        ensure!(Self::is_qwen4_json(root), "not a Qwen4 config.json");
        let tc = root.get("text_config").unwrap_or(root);

        let u = |obj: &Value, k: &str, def: Option<usize>| -> Result<usize> {
            if let Some(v) = obj.get(k).and_then(|x| x.as_u64()) {
                return Ok(v as usize);
            }
            if let Some(v) = root.get(k).and_then(|x| x.as_u64()) {
                return Ok(v as usize);
            }
            def.with_context(|| format!("missing config key {k}"))
        };
        let f = |obj: &Value, k: &str, def: f32| -> f32 {
            obj.get(k)
                .or_else(|| root.get(k))
                .and_then(|x| x.as_f64())
                .map(|v| v as f32)
                .unwrap_or(def)
        };

        let model_type = root
            .get("model_type")
            .and_then(|x| x.as_str())
            .unwrap_or("qwen4_moe")
            .to_string();
        let hidden_size = u(tc, "hidden_size", None)?;
        let num_hidden_layers = u(tc, "num_hidden_layers", None)?;
        let vocab_size = u(tc, "vocab_size", None)?;
        let max_position_embeddings = u(tc, "max_position_embeddings", Some(1_048_576))?;
        let rms_norm_eps = f(tc, "rms_norm_eps", 1e-6);

        let parse_last_id = |v: &Value| -> Option<u32> {
            v.as_u64()
                .map(|n| n as u32)
                .or_else(|| v.as_array()?.last()?.as_u64().map(|n| n as u32))
        };
        let eos_token_id = tc
            .get("eos_token_id")
            .and_then(parse_last_id)
            .or_else(|| root.get("eos_token_id").and_then(parse_last_id))
            .unwrap_or(248_044);
        let image_token_id = root
            .get("image_token_id")
            .or_else(|| tc.get("image_token_id"))
            .and_then(|x| x.as_u64())
            .map(|n| n as u32)
            .unwrap_or(eos_token_id);

        let hc_count = u(tc, "hc_count", Some(4))?;
        let hc_lowrank = u(tc, "hc_lowrank", Some(256))?;
        ensure!(hc_count > 1 && hc_lowrank > 0, "invalid hc_count={hc_count} hc_lowrank={hc_lowrank}");

        let num_attention_heads = u(tc, "num_attention_heads", None)?;
        let num_key_value_heads = u(tc, "num_key_value_heads", None)?;
        let head_dim = u(tc, "head_dim", Some(hidden_size / num_attention_heads))?;
        ensure!(
            num_attention_heads.is_multiple_of(num_key_value_heads),
            "num_attention_heads must be divisible by num_key_value_heads"
        );

        let rope_params = tc.get("rope_parameters").or_else(|| tc.get("rope_scaling"));
        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(|x| x.as_f64())
            .map(|v| v as f32)
            .unwrap_or_else(|| f(tc, "partial_rotary_factor", 0.25));
        let rotary_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .map(|v| v as f32)
            .unwrap_or_else(|| f(tc, "rope_theta", 10_000_000.0));

        let full_interval = u(tc, "full_attention_interval", Some(4))?;
        let is_linear_layer: Vec<bool> = if let Some(arr) = tc.get("layer_types").and_then(|x| x.as_array()) {
            ensure!(arr.len() == num_hidden_layers, "layer_types len != num_hidden_layers");
            arr.iter()
                .map(|x| x.as_str().unwrap_or("") == "linear_attention")
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|i| (i + 1) % full_interval != 0)
                .collect()
        };

        let indexer_n_heads = u(tc, "indexer_n_heads", Some(4))?;
        let indexer_kv_heads = u(tc, "indexer_kv_heads", Some(1))?;
        let indexer_head_dim = u(tc, "indexer_head_dim", Some(128))?;
        let indexer_budget = u(tc, "indexer_budget", Some(2048))?;
        let indexer_compress_ratio = u(tc, "indexer_compress_ratio", Some(4))?;
        ensure!(
            indexer_kv_heads == 1 && indexer_compress_ratio > 1 && indexer_budget.is_multiple_of(indexer_compress_ratio),
            "invalid QSA indexer config"
        );

        let linear_conv_kernel_dim = u(tc, "linear_conv_kernel_dim", Some(4))?;
        let linear_key_head_dim = u(tc, "linear_key_head_dim", Some(128))?;
        let linear_value_head_dim = u(tc, "linear_value_head_dim", Some(128))?;
        let linear_num_key_heads = u(tc, "linear_num_key_heads", Some(16))?;
        let linear_num_value_heads = u(tc, "linear_num_value_heads", Some(32))?;
        ensure!(
            linear_key_head_dim == linear_value_head_dim
                && linear_num_value_heads.is_multiple_of(linear_num_key_heads),
            "invalid GDN head config"
        );
        let gate_type = tc
            .get("output_gate_type")
            .and_then(|x| x.as_str())
            .unwrap_or("sigmoid");
        let gdn_sigmoid_gate = gate_type == "sigmoid";

        let num_experts = u(tc, "num_experts", Some(0))?;
        let num_experts_per_tok = u(tc, "num_experts_per_tok", Some(0))?;
        let moe_intermediate_size = u(tc, "moe_intermediate_size", Some(512))?;
        let shared_expert_intermediate_size = u(tc, "shared_expert_intermediate_size", Some(512))?;

        let ple_ids: Vec<usize> = tc
            .get("ple_layer_ids")
            .and_then(|x| x.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        let ple_layer = if let Some(&id1) = ple_ids.first() {
            ensure!(ple_ids.len() == 1 && id1 >= 1 && id1 <= num_hidden_layers, "invalid ple_layer_ids");
            ensure!(is_linear_layer[id1 - 1], "PLE layer must be a linear_attention layer");
            Some(id1 - 1)
        } else {
            None
        };
        let ple_embed_dim = u(tc, "ple_embed_dim", Some(hidden_size))?;
        let ple_conv_kernel_size = u(tc, "ple_conv_kernel_size", Some(4))?;
        let ngram_size = u(tc, "ngram_size", Some(3))?;
        let heads_per_ngram = u(tc, "heads_per_ngram", Some(8))?;
        let split_ngram_parts = u(tc, "split_ngram_parts", Some(128))?;

        let mtp_num_hidden_layers = tc
            .get("mtp_num_hidden_layers")
            .and_then(|x| x.as_u64())
            .or_else(|| tc.get("mtp").and_then(|m| m.get("num_hidden_layers")).and_then(|x| x.as_u64()))
            .unwrap_or(0) as usize;
        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false);

        Ok(Self {
            model_type,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            eos_token_id,
            image_token_id,
            hc_count,
            hc_lowrank,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            is_linear_layer,
            indexer_n_heads,
            indexer_kv_heads,
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            linear_conv_kernel_dim,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_num_key_heads,
            linear_num_value_heads,
            gdn_sigmoid_gate,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            ple_layer,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            split_ngram_parts,
            mtp_num_hidden_layers,
            tie_word_embeddings,
        })
    }

    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    #[inline]
    pub fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    #[inline]
    pub fn gdn_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_val_dim()
    }

    #[inline]
    pub fn qsa_q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn qsa_kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn ple_n_heads(&self) -> usize {
        if self.ple_layer.is_some() {
            (self.ngram_size - 1) * self.heads_per_ngram
        } else {
            0
        }
    }

    #[inline]
    pub fn ple_head_dim(&self) -> usize {
        let nh = self.ple_n_heads();
        if nh > 0 { self.ple_embed_dim / nh } else { 0 }
    }

    #[inline]
    pub fn ple_hist_len(&self) -> usize {
        if self.ple_layer.is_some() && self.ple_conv_kernel_size > 0 {
            (self.ple_conv_kernel_size - 1) * self.ngram_size
        } else {
            0
        }
    }

    #[inline]
    pub fn num_qsa_layers(&self) -> usize {
        self.is_linear_layer.iter().filter(|&&lin| !lin).count()
    }

    /// Per-rank sharded configuration for tensor parallelism (`tp_size ∈ {1, 2}`).
    pub fn sharded(&self, tp_size: usize) -> Result<Self> {
        ensure!(tp_size == 1 || tp_size == 2, "unsupported Qwen4 HF tp_size={tp_size} (expected 1 or 2)");
        if tp_size == 1 {
            return Ok(self.clone());
        }
        ensure!(
            self.num_attention_heads.is_multiple_of(tp_size),
            "num_attention_heads {} not divisible by tp={tp_size}",
            self.num_attention_heads
        );
        ensure!(
            self.num_key_value_heads.is_multiple_of(tp_size),
            "num_key_value_heads {} not divisible by tp={tp_size}",
            self.num_key_value_heads
        );
        ensure!(
            self.linear_num_key_heads.is_multiple_of(tp_size),
            "linear_num_key_heads {} not divisible by tp={tp_size}",
            self.linear_num_key_heads
        );
        ensure!(
            self.linear_num_value_heads.is_multiple_of(tp_size),
            "linear_num_value_heads {} not divisible by tp={tp_size}",
            self.linear_num_value_heads
        );
        ensure!(
            self.moe_intermediate_size.is_multiple_of(tp_size)
                && (self.moe_intermediate_size / tp_size).is_multiple_of(16),
            "moe_intermediate_size {} / tp={tp_size} must be a multiple of 16 for NVFP4 block scales",
            self.moe_intermediate_size
        );
        ensure!(
            self.shared_expert_intermediate_size.is_multiple_of(tp_size)
                && (self.shared_expert_intermediate_size / tp_size).is_multiple_of(16),
            "shared_expert_intermediate_size {} / tp={tp_size} must be a multiple of 16",
            self.shared_expert_intermediate_size
        );
        let mut s = self.clone();
        s.num_attention_heads /= tp_size;
        s.num_key_value_heads /= tp_size;
        s.linear_num_key_heads /= tp_size;
        s.linear_num_value_heads /= tp_size;
        s.moe_intermediate_size /= tp_size;
        s.shared_expert_intermediate_size /= tp_size;
        Ok(s)
    }

    #[inline]
    pub fn num_gdn_layers(&self) -> usize {
        self.is_linear_layer.iter().filter(|&&lin| lin).count()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Config {
    pub hidden_size: usize,            // 2048
    pub vocab_size: usize,             // 248320
    pub num_hidden_layers: usize,      // 5
    pub intermediate_size: usize,      // 6144
    pub num_attention_heads: usize,    // 16
    pub num_key_value_heads: usize,    // 2
    pub head_dim: usize,               // 128
    pub rms_norm_eps: f32,             // 1e-6
    pub rope_theta: f32,               // 10_000_000.0
    pub rotary_dim: usize,             // 128
    pub sliding_window: usize,         // 2048
    pub is_causal: bool,               // true
    pub block_size: usize,             // 8 (1 anchor + 7 proposals)
    pub target_layer_ids: Vec<usize>,  // [19, 23, 27, 31, 35] -> tapped at attn_hc mix of layer_id + 1!
    pub mask_token_id: u32,            // 248077
    pub conv_kernel_size: usize,       // 2
    pub conv_group_size: usize,        // 16
    pub selector_rank: usize,          // 256
    pub selector_top_k: usize,         // 16
    pub output_multiplier: f32,        // 1.0
    pub final_logit_softcapping: f32,  // 0.0 (disabled)
    pub softcap_after_correction: bool,
}

impl DFlash2Config {
    /// Resolve an explicit `--draft` directory or an auto-discovered `dflash2` subdirectory / sibling.
    pub fn resolve_dir(model_dir: &Path, explicit_draft: Option<&Path>) -> Option<PathBuf> {
        if let Some(dp) = explicit_draft {
            if dp.is_dir() && dp.join("config.json").is_file() {
                return Some(dp.to_path_buf());
            }
            if dp.is_file() {
                if let Some(parent) = dp.parent() {
                    if parent.join("config.json").is_file() {
                        return Some(parent.to_path_buf());
                    }
                }
            }
        }
        let bundled = model_dir.join("dflash2");
        if bundled.join("config.json").is_file() && bundled.join("model.safetensors").is_file() {
            return Some(bundled);
        }
        if let Some(parent) = model_dir.parent() {
            for cand_name in ["Qwen4-35B-A3B-Dflash2", "Qwen4-35B-A3B-dflash2", "dflash2"] {
                let sib = parent.join(cand_name);
                if sib.join("config.json").is_file() && sib.join("model.safetensors").is_file() {
                    return Some(sib);
                }
            }
        }
        None
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let raw = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let root: Value = serde_json::from_str(&raw).with_context(|| format!("parse {}", path.display()))?;
        Self::from_json(&root)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let arch_ok = root
            .get("architectures")
            .and_then(|a| a.as_array())
            .is_some_and(|arr| {
                arr.iter().any(|x| {
                    matches!(
                        x.as_str(),
                        Some("DFlash2DraftModel" | "DFlashDraftModel")
                    )
                })
            });
        if !arch_ok && root.get("dflash_config").is_none() {
            bail!("not a DFlash / DFlash2 draft config.json");
        }
        let df = root.get("dflash_config").unwrap_or(root);
        let u = |k: &str, def: Option<usize>| -> Result<usize> {
            if let Some(v) = df.get(k).and_then(|x| x.as_u64()) {
                return Ok(v as usize);
            }
            if let Some(v) = root.get(k).and_then(|x| x.as_u64()) {
                return Ok(v as usize);
            }
            def.with_context(|| format!("DFlash2 config missing {k}"))
        };
        let f = |k: &str, def: f32| -> f32 {
            df.get(k)
                .or_else(|| root.get(k))
                .and_then(|x| x.as_f64())
                .map(|v| v as f32)
                .unwrap_or(def)
        };

        let hidden_size = u("hidden_size", None)?;
        let vocab_size = u("vocab_size", None)?;
        let num_hidden_layers = u("num_hidden_layers", None)?;
        let intermediate_size = u("intermediate_size", None)?;
        let num_attention_heads = u("num_attention_heads", None)?;
        let num_key_value_heads = u("num_key_value_heads", None)?;
        ensure!(num_attention_heads > 0 && num_key_value_heads > 0, "invalid DFlash2 head counts");
        let head_dim = u("head_dim", Some(hidden_size / num_attention_heads))?;
        let rms_norm_eps = f("rms_norm_eps", 1e-6);
        let nested_theta = root.pointer("/rope_parameters/rope_theta").and_then(Value::as_f64);
        let rope_theta = f("rope_theta", nested_theta.unwrap_or(10_000_000.0) as f32);
        let partial_rotary_factor = f("partial_rotary_factor", 1.0);
        let rotary_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;
        let sliding_window = u("sliding_window", Some(2048))?;
        let is_causal = root
            .get("is_causal")
            .or_else(|| df.get("is_causal"))
            .and_then(|x| x.as_bool())
            .unwrap_or(true);

        let block_size = u("block_size", Some(8))?;
        let target_layer_ids: Vec<usize> = df
            .get("target_layer_ids")
            .or_else(|| root.get("target_layer_ids"))
            .and_then(|x| x.as_array())
            .with_context(|| "DFlash2 config missing target_layer_ids")?
            .iter()
            .filter_map(|v| v.as_u64().map(|n| n as usize))
            .collect();
        ensure!(!target_layer_ids.is_empty() && block_size >= 2, "invalid DFlash2 block_size or target_layer_ids");
        let mask_token_id = u("mask_token_id", None)? as u32;
        let conv_kernel_size = u("conv_kernel_size", Some(0))?;
        let conv_group_size = u("conv_group_size", Some(0))?;
        if conv_kernel_size > 0 {
            ensure!(
                conv_group_size > 0 && hidden_size.is_multiple_of(conv_group_size),
                "invalid DFlash2 conv_group_size={conv_group_size} for hidden_size={hidden_size}"
            );
        }
        let selector_rank = u("selector_rank", Some(0))?;
        let selector_top_k = u("selector_top_k", Some(0))?;
        let output_multiplier = f("output_multiplier", 1.0);
        let final_logit_softcapping = f("final_logit_softcapping", 0.0);
        let softcap_after_correction =
            df.get("selector_softcap_mode").and_then(Value::as_str) == Some("after_correction");

        Ok(Self {
            hidden_size,
            vocab_size,
            num_hidden_layers,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rotary_dim,
            sliding_window,
            is_causal,
            block_size,
            target_layer_ids,
            mask_token_id,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            output_multiplier,
            final_logit_softcapping,
            softcap_after_correction,
        })
    }

    /// Check the target interface and fixed dimensions of the Inco checkpoint
    /// before sizing buffers for the shared CUDA kernels.
    pub fn validate_inkling(&self, target: &crate::config::Inkling2Config) -> Result<()> {
        let mtp = target.mtp.as_ref().context("Inkling DFlash2 requires target tap metadata")?;
        ensure!(
            self.target_layer_ids == mtp.target_layer_ids && self.target_layer_ids.len() == 4
                && self.block_size == 8 && self.block_size == mtp.block_size,
            "Inkling DFlash2 block size or target visits do not match the target"
        );
        ensure!(
            self.hidden_size == target.text.hidden_size && self.hidden_size == 2304
                && self.vocab_size == target.text.vocab_size
                && (self.mask_token_id as usize) < target.text.unpadded_vocab_size,
            "Inkling DFlash2 embedding dimensions or mask token do not match the target"
        );
        ensure!(
            self.num_hidden_layers == 5 && self.intermediate_size == 6912
                && self.num_attention_heads == 32 && self.num_key_value_heads == 8
                && self.head_dim == 128 && self.rotary_dim == self.head_dim
                && self.sliding_window == 2048 && !self.is_causal
                && self.conv_kernel_size == 2 && self.conv_group_size == 16
                && self.selector_rank == 256 && self.selector_top_k == 16
                && self.softcap_after_correction && self.final_logit_softcapping > 0.0,
            "unsupported Inkling DFlash2 attention, convolution or selector geometry"
        );
        Ok(())
    }

    #[inline]
    pub fn conv_groups(&self) -> usize {
        if self.conv_group_size > 0 {
            self.hidden_size / self.conv_group_size
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inkling_dflash2_geometry() -> Result<()> {
        let mut json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2304, "vocab_size": 201024, "num_hidden_layers": 5,
            "intermediate_size": 6912, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "is_causal": false,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "dflash_config": {
                "block_size": 8, "target_layer_ids": [5, 23, 41, 48],
                "mask_token_id": 200056, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16,
                "selector_softcap_mode": "after_correction", "final_logit_softcapping": 30.0
            }
        });
        let cfg = DFlash2Config::from_json(&json)?;
        assert_eq!(cfg.rope_theta, 10000.0);
        assert!(!cfg.is_causal && cfg.softcap_after_correction);
        assert_eq!(cfg.conv_groups(), 144);
        assert_eq!(cfg.final_logit_softcapping, 30.0);
        assert_eq!(cfg.target_layer_ids, [5, 23, 41, 48]);
        json["num_attention_heads"] = 0.into();
        assert!(DFlash2Config::from_json(&json).is_err());
        Ok(())
    }

    #[test]
    fn parses_radixark_qwen4_and_dflash2_configs() -> Result<()> {
        let q4_json: Value = serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "image_token_id": 248056,
            "model_type": "qwen4_moe",
            "text_config": {
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "hc_count": 4,
                "hc_lowrank": 256,
                "head_dim": 256,
                "heads_per_ngram": 8,
                "hidden_size": 2048,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_kv_heads": 1,
                "indexer_n_heads": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text",
                "moe_intermediate_size": 512,
                "mtp_num_hidden_layers": 1,
                "ngram_size": 3,
                "num_attention_heads": 16,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 40,
                "num_key_value_heads": 2,
                "output_gate_type": "sigmoid",
                "partial_rotary_factor": 0.25,
                "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048,
                "ple_layer_ids": [2],
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000},
                "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128,
                "vocab_size": 248320
            }
        });
        let cfg = Qwen4HfConfig::from_json(&q4_json)?;
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.num_gdn_layers(), 30);
        assert_eq!(cfg.num_qsa_layers(), 10);
        assert_eq!(cfg.ple_layer, Some(1));
        assert_eq!(cfg.ple_n_heads(), 16);
        assert_eq!(cfg.ple_head_dim(), 128);
        assert_eq!(cfg.ple_hist_len(), 9);
        assert_eq!(cfg.rotary_dim, 64);
        assert!(cfg.gdn_sigmoid_gate);

        let df_json: Value = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 5,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "sliding_window": 2048,
            "is_causal": true,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16
            }
        });
        let df = DFlash2Config::from_json(&df_json)?;
        assert_eq!(df.block_size, 8);
        assert_eq!(df.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(df.conv_groups(), 128);
        assert_eq!(df.rope_theta, 10_000_000.0);
        assert!(df.is_causal && !df.softcap_after_correction);
        assert_eq!(df.rotary_dim, 128);
        Ok(())
    }
}
