//! Inkling 2 (`inkling2` and `inkling2_loop`) config & `hf_quant_config.json` schema.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const INKLING2_PAD_TOKEN_ID: u32 = 199_999;
pub const INKLING2_EOS_TOKEN_ID: u32 = 200_006;
pub const INKLING2_END_MESSAGE_TOKEN_ID: u32 = 200_010;
pub const INKLING2_IMAGE_TOKEN_ID: u32 = 200_054;

fn default_true() -> bool {
    true
}
fn default_image_token_id() -> u32 {
    INKLING2_IMAGE_TOKEN_ID
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2TextConfig {
    #[serde(default)]
    pub model_max_length: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    pub log_scaling_n_floor: Option<usize>,
    #[serde(default)]
    pub log_scaling_alpha: f32,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub pre_norm_pre_affine: bool,
    #[serde(default)]
    pub final_norm_pre_affine: bool,
    #[serde(default = "default_true")]
    pub use_value_norm_no_gamma: bool,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f32,
    pub swa_head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    #[serde(default = "default_true")]
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    #[serde(default = "default_true")]
    pub use_gate_bias: bool,
    #[serde(default)]
    pub loop_config: Option<Inkling2LoopConfig>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub target_layer_ids: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2Config {
    pub model_type: String,
    pub eos_token_id: u32,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(rename = "text_config")]
    pub text: Inkling2TextConfig,
    #[serde(rename = "mtp_config", default)]
    pub mtp: Option<Inkling2MtpConfig>,
}

impl Inkling2Config {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let s = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&s).with_context(|| format!("parse {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Build `Inkling2Config` directly from an `inkling2_loop` GGUF and optional `dflash` DSpark GGUF.
    pub fn from_gguf(g: &gguf::Gguf, dspark: Option<&gguf::Gguf>) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").context("missing general.architecture")?;
        if arch != "inkling2_loop" && arch != "inkling2" {
            bail!("expected general.architecture = inkling2_loop, got {arch}");
        }
        let u = |k: &str| m.get_u32(&format!("{arch}.{k}")).with_context(|| format!("missing {arch}.{k}"));
        let f = |k: &str| m.get_f32(&format!("{arch}.{k}")).with_context(|| format!("missing {arch}.{k}"));

        let n_phys = u("block_count")? as usize;
        let n_embd = u("embedding_length")? as usize;
        let inter = m
            .get_u32(&format!("{arch}.expert_feed_forward_length"))
            .or_else(|| m.get_u32_array(&format!("{arch}.expert_feed_forward_length")).and_then(|v| v.first().copied()))
            .context("missing expert_feed_forward_length")? as usize;
        let n_head = m
            .get_u32(&format!("{arch}.attention.head_count"))
            .or_else(|| m.get_u32_array(&format!("{arch}.attention.head_count")).and_then(|v| v.first().copied()))
            .context("missing head_count")? as usize;
        let n_head_kv = m
            .get_u32(&format!("{arch}.attention.head_count_kv"))
            .or_else(|| m.get_u32_array(&format!("{arch}.attention.head_count_kv")).and_then(|v| v.first().copied()))
            .context("missing head_count_kv")? as usize;
        let head_dim = u("attention.key_length")? as usize;
        let n_expert = u("expert_count")? as usize;
        let n_expert_used = u("expert_used_count")? as usize;
        let route_scale = f("expert_weights_scale").unwrap_or(1.0);
        let rms_eps = f("attention.layer_norm_rms_epsilon")?;
        let qk_clip = f("attention.qk_clip")?;
        let attn_res_block_size = u("attn_res.block_size")? as usize;
        let n_conv = u("shortconv.l_cache")? as usize;
        let d_rel = u("attention.relative_length")? as usize;
        let rel_extent = u("attention.relative_extent")? as usize;
        let rel_clip = f("attention.relative_clip")?;
        let log_floor = u("attention.log_scale_floor").ok().map(|v| v as usize);
        let log_alpha = f("attention.log_scale_alpha").unwrap_or(0.0);
        let vocab_padded = u("vocab_size")? as usize;
        let vocab_unpadded = u("vocab_size_unpadded")? as usize;
        let gate_cap = f("activation.situ_beta")?;
        let up_cap = f("activation.situ_linear_beta").unwrap_or(0.0);
        let final_softcap = f("final_logit_softcapping").unwrap_or(0.0);
        let swa = u("attention.sliding_window")? as usize;
        let is_swa = m
            .get_bool_array(&format!("{arch}.attention.sliding_window_pattern"))
            .context("missing sliding_window_pattern")?;
        let local_layer_ids: Vec<usize> = is_swa
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| if b { Some(i) } else { None })
            .collect();

        let loop_config = if arch == "inkling2_loop" {
            let core_start = u("loop.start")? as usize;
            let core_end = u("loop.end")? as usize;
            let mut num_passes = u("loop.count")? as usize;
            if let Some(lp) = std::env::var("LUNATIC_LOOP_PASSES").ok().and_then(|s| s.parse::<usize>().ok()) {
                num_passes = lp.clamp(1, 6);
            }
            let gate_rank = u("loop.gate_rank")? as usize;
            Some(Inkling2LoopConfig {
                core_start,
                core_end,
                num_passes,
                gate_rank,
                is_varloop: false,
            })
        } else {
            None
        };

        let use_gate_bias = g.tensors.iter().any(|t| t.name == "blk.0.exp_probs_b.bias");
        let eos_token_id = m.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(INKLING2_EOS_TOKEN_ID);
        let model_max_length = m.get_u32(&format!("{arch}.context_length")).unwrap_or(524_288) as usize;

        let text = Inkling2TextConfig {
            model_max_length,
            hidden_size: n_embd,
            num_hidden_layers: n_phys,
            vocab_size: vocab_padded,
            unpadded_vocab_size: vocab_unpadded,
            num_attention_heads: n_head,
            num_key_value_heads: n_head_kv,
            head_dim,
            d_rel,
            rel_extent,
            q_bias: false,
            o_bias: false,
            log_scaling_n_floor: log_floor,
            log_scaling_alpha: log_alpha,
            rms_norm_eps: rms_eps,
            pre_norm_pre_affine: false,
            final_norm_pre_affine: false,
            use_value_norm_no_gamma: true,
            qk_l2_clip_threshold: qk_clip,
            rel_l2_clip_threshold: rel_clip,
            local_layer_ids,
            sconv_kernel_size: n_conv,
            final_logit_softcapping: final_softcap,
            swa_head_dim: head_dim,
            swa_num_attention_heads: n_head,
            swa_num_key_value_heads: n_head_kv,
            sliding_window_size: swa,
            n_layers_per_attn_res_block: attn_res_block_size,
            attn_res_normalize_values: true,
            n_routed_experts: n_expert,
            num_experts_per_tok: n_expert_used,
            n_shared_experts: 0,
            intermediate_size: inter,
            mlp_gate_softcap: gate_cap,
            mlp_up_softcap: up_cap,
            route_scale,
            use_gate_bias,
            loop_config,
        };

        let mtp = if let Some(gd) = dspark {
            let dm = &gd.meta;
            let darch = dm.get_str("general.architecture").unwrap_or("");
            if darch != "dflash" {
                bail!("expected DSpark GGUF general.architecture=dflash, got {darch:?}");
            }
            let n_layer = dm.get_u32("dflash.block_count").context("dflash.block_count")? as usize;
            let dh = dm.get_u32("dflash.embedding_length").context("dflash.embedding_length")? as usize;
            let dff = dm.get_u32("dflash.feed_forward_length").context("dflash.feed_forward_length")? as usize;
            let dnh = dm.get_u32("dflash.attention.head_count").context("dflash.attention.head_count")? as usize;
            let dnkv = dm.get_u32("dflash.attention.head_count_kv").context("dflash.attention.head_count_kv")? as usize;
            let dhd = dm.get_u32("dflash.attention.key_length").unwrap_or(128) as usize;
            let deps = dm.get_f32("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
            let drope = dm.get_f32("dflash.rope.freq_base").unwrap_or(1_000_000.0);
            let dswa = dm.get_u32("dflash.attention.sliding_window").unwrap_or(0) as usize;
            let dis_swa = dm
                .get_bool_array("dflash.sliding_window_pattern")
                .or_else(|| dm.get_bool_array("dflash.attention.sliding_window_pattern"))
                .unwrap_or_else(|| vec![false; n_layer]);
            let dlocal: Vec<usize> = dis_swa
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| if b { Some(i) } else { None })
                .collect();
            let bs = dm.get_u32("dflash.block_size").unwrap_or(8) as usize;
            let target_layer_ids: Vec<usize> = dm
                .get_u32_array("dflash.target_layers")
                .context("dflash.target_layers")?
                .into_iter()
                .map(|x| x as usize)
                .collect();
            let w1 = gd
                .tensors
                .iter()
                .find(|t| t.name == "markov_w1.weight")
                .context("missing markov_w1.weight")?;
            let markov_rank = w1.dims[0] as usize;
            Some(Inkling2MtpConfig {
                hidden_size: dh,
                num_hidden_layers: n_layer,
                num_attention_heads: dnh,
                num_key_value_heads: dnkv,
                head_dim: dhd,
                intermediate_size: dff,
                q_bias: false,
                o_bias: false,
                rms_norm_eps: deps,
                rope_theta: drope,
                local_layer_ids: dlocal,
                sliding_window_size: dswa,
                block_size: bs,
                markov_rank,
                markov_head_type: "rnn_hidden".to_string(),
                target_layer_ids,
            })
        } else {
            None
        };

        let cfg = Self {
            model_type: arch.to_string(),
            eos_token_id,
            image_token_id: INKLING2_IMAGE_TOKEN_ID,
            text,
            mtp,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns a per-rank `Inkling2Config` for `tp_size ∈ {1, 2}` (sharding Q/KV heads and MoE `intermediate_size`
    /// while keeping `mtp` unsharded/replicated so 8-token DSpark drafting runs with zero cross-GPU syncs).
    /// Split `full_inter` across `tp_size` ranks in whole 64-element blocks (the NVFP4/MXFP8 MMA tile
    /// width), preferring a uniform split when each shard is 64-aligned. For `1152` at `TP=4` this yields
    /// `[320, 320, 256, 256]` (offset/len pairs `(0,320)`, `(320,320)`, `(640,256)`, `(896,256)`) instead
    /// of `288`-wide shards that would miss the packed NVFP4 MMA path and force a Q8 K-repack.
    pub fn ink_inter_split(full_inter: usize, tp_rank: usize, tp_size: usize) -> Result<(usize, usize)> {
        anyhow::ensure!(tp_size >= 1 && tp_rank < tp_size, "invalid tp rank {tp_rank}/{tp_size}");
        if tp_size == 1 {
            return Ok((0, full_inter));
        }
        if full_inter % (tp_size * 64) == 0 {
            let local = full_inter / tp_size;
            return Ok((tp_rank * local, local));
        }
        if full_inter.is_multiple_of(64) && full_inter / 64 >= tp_size {
            let blocks = full_inter / 64;
            let base = blocks / tp_size;
            let rem = blocks % tp_size;
            let off_b = tp_rank * base + tp_rank.min(rem);
            let len_b = base + usize::from(tp_rank < rem);
            return Ok((off_b * 64, len_b * 64));
        }
        // Small dense/toy geometries (e.g. inter=128 at TP=4 -> 32 each) keep the legacy uniform split.
        anyhow::ensure!(
            full_inter % tp_size == 0,
            "Inkling2 intermediate_size {full_inter} is not divisible by tp_size={tp_size}"
        );
        let local = full_inter / tp_size;
        Ok((tp_rank * local, local))
    }

    /// Shard for one specific rank. Attention GQA heads divide uniformly; the MoE intermediate dimension
    /// uses [`Self::ink_inter_split`] (uniform when 64-aligned, otherwise uneven 64-block distribution).
    pub fn sharded_rank(&self, tp_size: usize, tp_rank: usize) -> Result<Self> {
        if tp_size <= 1 {
            anyhow::ensure!(tp_rank == 0, "invalid tp rank {tp_rank}/{tp_size}");
            return Ok(self.clone());
        }
        anyhow::ensure!(matches!(tp_size, 2 | 4), "unsupported tp_size {tp_size} (expected 1, 2 or 4)");
        anyhow::ensure!(tp_rank < tp_size, "invalid tp rank {tp_rank}/{tp_size}");
        let t = &self.text;
        if !t.num_attention_heads.is_multiple_of(tp_size) || !t.num_key_value_heads.is_multiple_of(tp_size) {
            bail!(
                "Inkling2 dimensions (n_head={}, n_kv={}) are not divisible by tp_size={tp_size}",
                t.num_attention_heads,
                t.num_key_value_heads
            );
        }
        let (_, local_inter) = Self::ink_inter_split(t.intermediate_size, tp_rank, tp_size)?;
        let mut out = self.clone();
        out.text.num_attention_heads /= tp_size;
        out.text.swa_num_attention_heads /= tp_size;
        out.text.num_key_value_heads /= tp_size;
        out.text.swa_num_key_value_heads /= tp_size;
        out.text.intermediate_size = local_inter;
        Ok(out)
    }

    /// Rank-0 shard view (see [`Self::sharded_rank`]; uneven 64-block splits mean other ranks can
    /// differ in `intermediate_size` at `TP=4`).
    pub fn sharded(&self, tp_size: usize) -> Result<Self> {
        self.sharded_rank(tp_size, 0)
    }

    pub fn validate(&self) -> Result<()> {
        if !matches!(self.model_type.as_str(), "inkling2" | "inkling2_loop") {
            bail!("unsupported model_type {:?}", self.model_type);
        }
        let t = &self.text;
        if t.hidden_size == 0 || t.num_hidden_layers == 0 {
            bail!("hidden_size and num_hidden_layers must be > 0");
        }
        if t.unpadded_vocab_size == 0 || t.unpadded_vocab_size > t.vocab_size {
            bail!("invalid unpadded_vocab_size {} vs vocab_size {}", t.unpadded_vocab_size, t.vocab_size);
        }
        if t.num_attention_heads % t.num_key_value_heads != 0 {
            bail!("num_attention_heads must be a multiple of num_key_value_heads");
        }
        if t.swa_head_dim != t.head_dim
            || t.swa_num_attention_heads != t.num_attention_heads
            || t.swa_num_key_value_heads != t.num_key_value_heads
        {
            bail!("SWA head geometry must match global head geometry");
        }
        if t.q_bias || t.o_bias {
            bail!("Inkling2 q_bias / o_bias are not supported");
        }
        if t.n_shared_experts != 0 {
            bail!("Inkling2 n_shared_experts must be 0");
        }
        if t.num_experts_per_tok == 0 || t.num_experts_per_tok > t.n_routed_experts {
            bail!("invalid num_experts_per_tok");
        }
        if t.n_layers_per_attn_res_block == 0 || t.n_layers_per_attn_res_block > t.num_hidden_layers {
            bail!("invalid n_layers_per_attn_res_block");
        }
        if t.sconv_kernel_size < 2 {
            bail!("sconv_kernel_size must be >= 2");
        }
        if let Some(lc) = &t.loop_config {
            if lc.core_start >= lc.core_end || lc.core_end > t.num_hidden_layers || lc.num_passes == 0 || lc.gate_rank == 0 {
                bail!("invalid loop_config: {lc:?}");
            }
            if lc.core_start % t.n_layers_per_attn_res_block != 0 || lc.core_end % t.n_layers_per_attn_res_block != 0 {
                bail!("loop core [{}, {}) must align to attn_res block size {}", lc.core_start, lc.core_end, t.n_layers_per_attn_res_block);
            }
        }
        if let Some(m) = &self.mtp {
            let visits = t.num_visits();
            if m.hidden_size != t.hidden_size || m.block_size < 2 || m.markov_rank == 0 || m.markov_head_type != "rnn_hidden" {
                bail!("invalid mtp_config");
            }
            if m.target_layer_ids.is_empty() || *m.target_layer_ids.last().unwrap() != visits {
                bail!("mtp target_layer_ids {:?} must end at num_visits={visits}", m.target_layer_ids);
            }
        }
        Ok(())
    }
}

impl Inkling2TextConfig {
    pub fn is_local_layer(&self, layer_id: usize) -> bool {
        self.local_layer_ids.contains(&layer_id)
    }

    pub fn is_core_layer(&self, layer_id: usize) -> bool {
        self.loop_config
            .as_ref()
            .is_some_and(|lc| layer_id >= lc.core_start && layer_id < lc.core_end)
    }

    pub fn num_visits(&self) -> usize {
        match &self.loop_config {
            None => self.num_hidden_layers,
            Some(lc) => {
                let core = lc.core_end - lc.core_start;
                self.num_hidden_layers + core * (lc.num_passes - 1)
            }
        }
    }

    pub fn visit_index(&self, layer_id: usize, pass_idx: usize) -> usize {
        match &self.loop_config {
            None => layer_id,
            Some(lc) => {
                if layer_id < lc.core_start {
                    layer_id
                } else if layer_id < lc.core_end {
                    lc.core_start + pass_idx * (lc.core_end - lc.core_start) + (layer_id - lc.core_start)
                } else {
                    let core = lc.core_end - lc.core_start;
                    lc.core_start + lc.num_passes * core + (layer_id - lc.core_end)
                }
            }
        }
    }

    pub fn visit_to_layer_pass(&self, visit: usize) -> (usize, usize) {
        match &self.loop_config {
            None => (visit, 0),
            Some(lc) => {
                let core = lc.core_end - lc.core_start;
                let coda_start = lc.core_start + lc.num_passes * core;
                if visit < lc.core_start {
                    (visit, 0)
                } else if visit < coda_start {
                    let rel = visit - lc.core_start;
                    (lc.core_start + rel % core, rel / core)
                } else {
                    (lc.core_end + (visit - coda_start), 0)
                }
            }
        }
    }

    pub fn is_local_visit(&self, visit: usize) -> bool {
        let (layer_id, _) = self.visit_to_layer_pass(visit);
        self.is_local_layer(layer_id)
    }

    pub fn global_visit_ordinal(&self, visit: usize) -> Option<usize> {
        if visit >= self.num_visits() || self.is_local_visit(visit) {
            return None;
        }
        Some((0..visit).filter(|&v| !self.is_local_visit(v)).count())
    }

    pub fn num_global_visits(&self) -> usize {
        (0..self.num_visits()).filter(|&v| !self.is_local_visit(v)).count()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertPrecision {
    Bf16,
    Nvfp4,
    Mxfp8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inkling2QuantConfig {
    layer_precision: Vec<ExpertPrecision>,
    pub unembed_f32_output: bool,
}

impl Inkling2QuantConfig {
    pub fn load_optional(dir: &Path, num_layers: usize) -> Result<Option<Self>> {
        let path = dir.join("hf_quant_config.json");
        if !path.is_file() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        Self::from_json_str(&text, num_layers).map(Some)
    }

    pub fn from_json_str(s: &str, num_layers: usize) -> Result<Self> {
        let root: Value = serde_json::from_str(s).context("parse hf_quant_config.json")?;
        let groups = root
            .get("model")
            .and_then(|m| m.get("parameter_groups"))
            .and_then(Value::as_array)
            .context("hf_quant_config.json: missing model.parameter_groups")?;

        let mut layer_map: HashMap<usize, ExpertPrecision> = HashMap::new();
        let mut unembed_f32_output = false;

        for group in groups {
            let compute = group.get("compute_dtype").and_then(Value::as_str).unwrap_or("");
            let output = group.get("output_dtype").and_then(Value::as_str).unwrap_or("");
            let tensors = group
                .get("tensors")
                .and_then(Value::as_array)
                .context("hf_quant_config.json: group missing tensors array")?;
            if group.get("fwd_output_dtype").and_then(Value::as_str) == Some("float32") {
                unembed_f32_output = true;
            }
            match compute {
                "float32" if output == "float32" => {}
                "bfloat16" if output == "bfloat16" => {}
                "nvfp4" if output == "uint8" => {
                    let act = group.get("required_activation_quantization");
                    let fmt = act.and_then(|a| a.get("format")).and_then(Value::as_str);
                    let rule = act.and_then(|a| a.get("scale_selection_rule")).and_then(Value::as_str);
                    let blk = act.and_then(|a| a.get("block_size")).and_then(Value::as_u64);
                    if fmt != Some("nvfp4_e2m1") || rule != Some("fouroversix_mae") || blk != Some(16) {
                        bail!("unsupported nvfp4 activation quant spec: {act:?}");
                    }
                    for t in tensors {
                        if let Some(l) = parse_expert_layer(t.as_str().unwrap_or("")) {
                            if let Some(prev) = layer_map.insert(l, ExpertPrecision::Nvfp4) {
                                if prev != ExpertPrecision::Nvfp4 {
                                    bail!("conflicting precision on layer {l}");
                                }
                            }
                        }
                    }
                }
                "mxfp8" if output == "float8_e4m3fn" => {
                    let act = group.get("required_activation_quantization");
                    let fmt = act.and_then(|a| a.get("format")).and_then(Value::as_str);
                    let sc = act.and_then(|a| a.get("scale_dtype")).and_then(Value::as_str);
                    let blk = act.and_then(|a| a.get("block_size")).and_then(Value::as_u64);
                    if fmt != Some("mxfp8_e4m3") || sc != Some("ue8m0") || blk != Some(32) {
                        bail!("unsupported mxfp8 activation quant spec: {act:?}");
                    }
                    for t in tensors {
                        if let Some(l) = parse_expert_layer(t.as_str().unwrap_or("")) {
                            if let Some(prev) = layer_map.insert(l, ExpertPrecision::Mxfp8) {
                                if prev != ExpertPrecision::Mxfp8 {
                                    bail!("conflicting precision on layer {l}");
                                }
                            }
                        }
                    }
                }
                _ => bail!("hf_quant_config.json: unsupported compute_dtype={compute:?} output_dtype={output:?}"),
            }
        }

        let mut layer_precision = vec![ExpertPrecision::Bf16; num_layers];
        for (l, p) in layer_map {
            if l < num_layers {
                layer_precision[l] = p;
            }
        }
        Ok(Self { layer_precision, unembed_f32_output })
    }

    pub fn expert_precision(&self, layer_id: usize) -> ExpertPrecision {
        self.layer_precision.get(layer_id).copied().unwrap_or(ExpertPrecision::Bf16)
    }
}

fn parse_expert_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("model.llm.layers.")?;
    let (idx, tail) = rest.split_once('.')?;
    if tail.starts_with("mlp.experts.") || tail.starts_with("mlp.w") {
        idx.parse().ok()
    } else {
        None
    }
}
