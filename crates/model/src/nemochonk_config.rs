//! Configuration parser, 72->40 hybrid block mapper, `BF16 + qscale_weight -> MXFP8`
//! converter, CPU reference math oracles, and synthetic consolidated checkpoint builder
//! for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 / ML5).

use crate::safetensors::{write_safetensors, Dtype, Safetensors};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoMixerKind {
    Gdp,
    Dsa { has_indexer: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoFfnKind {
    None,
    Dense,
    LatentMoE,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoBlockSpec {
    pub block_idx: usize,
    pub mixer: NemoMixerKind,
    pub ffn: NemoFfnKind,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
}

impl NemoBlockSpec {
    /// Consolidated Mistral safetensors fold `E` (Shortcut-MoE) tensors under
    /// `layers.<mixer_sublayer>.*`, whereas `-` (Dense FFN) tensors stay under
    /// `layers.<ffn_sublayer>.*`.
    pub fn consolidated_ffn_layer_id(&self) -> Option<usize> {
        match self.ffn {
            NemoFfnKind::None => None,
            NemoFfnKind::Dense => self.ffn_sublayer,
            NemoFfnKind::LatentMoE => Some(self.mixer_sublayer),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    pub clamp_scale: f32,
    // Wide residual
    pub num_residuals: usize,
    pub max_forget: f32,
    // GDP
    pub gdp_qk_heads: usize,
    pub gdp_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel: usize,
    pub gdp_num_householder: usize,
    pub gdp_decay_min: f32,
    // DSA
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    pub dsa_fp8_indexer: bool,
    pub dsa_fp8_kv_cache: bool,
    // Latent Shortcut-MoE
    pub moe_num_experts: usize,
    pub moe_top_k: usize,
    pub moe_routed_scale: f32,
    pub moe_expert_hidden_dim: usize,
    pub moe_num_shared_experts: usize,
    pub moe_latent_dim: usize,
    pub moe_latent_rms_norm: bool,
    pub moe_shortcut: bool,
    pub moe_use_bias: bool,
    // MTP
    pub mtp_n_layers: usize,
    pub mtp_depth: usize,
    pub mtp_megatron_norm: bool,
    pub mtp_is_moe: bool,
    pub mtp_shortcut_moe: bool,
    pub mtp_dsa_topk: usize,
    pub mtp_fp8_kv_cache: bool,
    // Folded 40 blocks
    pub blocks: Vec<NemoBlockSpec>,
}

#[derive(Deserialize)]
struct RawParams {
    dim: usize,
    n_layers: usize,
    head_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    #[serde(default = "default_norm_eps")]
    norm_eps: f32,
    vocab_size: usize,
    #[serde(default)]
    tied_embeddings: bool,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    hybrid_layer_pattern: String,
    #[serde(default = "default_clamp_scale")]
    squared_relu_tanh_clamp_scale: f32,
    dsa: RawDsa,
    moe: RawMoe,
    gdp: RawGdp,
    residual: RawResidualWrap,
    #[serde(default)]
    mtp: Option<RawMtp>,
}

fn default_norm_eps() -> f32 {
    1e-5
}
fn default_max_pos() -> usize {
    1_048_576
}
fn default_clamp_scale() -> f32 {
    16.0
}
fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct RawDsa {
    topk: usize,
    n_heads: usize,
    head_dim: usize,
    #[serde(default = "default_dsa_eps")]
    norm_eps: f32,
    #[serde(default = "default_true")]
    fp8_indexer: bool,
    #[serde(default = "default_true")]
    fp8_kv_cache: bool,
}

fn default_dsa_eps() -> f32 {
    1e-6
}

#[derive(Deserialize)]
struct RawMoe {
    num_experts: usize,
    num_experts_per_tok: usize,
    #[serde(default = "default_one")]
    routed_scale: f32,
    expert_hidden_dim: usize,
    #[serde(default = "default_one_usize")]
    num_shared_experts: usize,
    expert_latent_dim: usize,
    #[serde(default = "default_true")]
    expert_latent_rms_norm: bool,
    #[serde(default = "default_true")]
    shortcut_moe_pos1: bool,
    #[serde(default = "default_true")]
    use_load_balancing_bias: bool,
}

fn default_one() -> f32 {
    1.0
}
fn default_one_usize() -> usize {
    1
}

#[derive(Deserialize)]
struct RawGdpDecay {
    #[serde(default)]
    lower_bound: Option<f32>,
}

#[derive(Deserialize)]
struct RawGdp {
    n_qk_heads: usize,
    n_v_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    conv_kernel_size: usize,
    num_householder: usize,
    #[serde(default)]
    decay: Option<RawGdpDecay>,
}

#[derive(Deserialize)]
struct RawResidualWrap {
    wide_residual: RawWideResidual,
}

#[derive(Deserialize)]
struct RawWideRetention {
    max_forget: f32,
}

#[derive(Deserialize)]
struct RawWideResidual {
    num_residuals: usize,
    #[serde(default)]
    max_forget: Option<f32>,
    #[serde(default)]
    retention: Option<RawWideRetention>,
}

#[derive(Deserialize)]
struct RawMtp {
    #[serde(default)]
    n_layers: usize,
    #[serde(default)]
    depth: usize,
    #[serde(default)]
    norm_strategy: String,
    #[serde(default = "default_true")]
    is_moe: bool,
    #[serde(default = "default_true")]
    shortcut_moe: bool,
    #[serde(default)]
    dsa: Option<RawMtpDsa>,
}

#[derive(Deserialize)]
struct RawMtpDsa {
    topk: usize,
    #[serde(default)]
    fp8_kv_cache: bool,
}

impl NemoChonkConfig {
    pub fn is_nemochonk_gguf(g: &gguf::Gguf) -> bool {
        g.meta.get_str("general.architecture") == Some("nemochonk")
    }

    pub fn from_gguf(g: &gguf::Gguf) -> Result<Self> {
        ensure!(
            Self::is_nemochonk_gguf(g),
            "expected general.architecture == \"nemochonk\", got {:?}",
            g.meta.get_str("general.architecture")
        );
        let m = &g.meta;
        let block_count = m
            .get_u32("nemochonk.block_count")
            .context("missing nemochonk.block_count")? as usize;
        let nextn = m.get_u32("nemochonk.nextn_predict_layers").unwrap_or(0) as usize;
        ensure!(
            block_count > nextn && nextn <= 1,
            "invalid nemochonk block_count={block_count} nextn={nextn}"
        );
        let n_trunk = block_count - nextn;
        let dim = m
            .get_u32("nemochonk.embedding_length")
            .context("missing nemochonk.embedding_length")? as usize;
        let max_pos = m
            .get_u64("nemochonk.context_length")
            .unwrap_or(1_048_576) as usize;
        let vocab_size = m
            .get_u32("nemochonk.vocab_size")
            .map(|v| v as usize)
            .unwrap_or_else(|| g.vocab.tokens.len());
        let n_heads = m
            .get_u32("nemochonk.attention.head_count")
            .context("missing nemochonk.attention.head_count")? as usize;
        let head_dim = m
            .get_u32("nemochonk.attention.key_length")
            .context("missing nemochonk.attention.key_length")? as usize;
        let val_dim = m
            .get_u32("nemochonk.attention.value_length")
            .unwrap_or(head_dim as u32) as usize;
        ensure!(head_dim == val_dim, "nemochonk requires key_length == value_length");
        let norm_eps = m
            .get_f32("nemochonk.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-5);
        let dsa_norm_eps = m
            .get_f32("nemochonk.attention.layer_norm_epsilon")
            .unwrap_or(1e-6);

        let arr_or_scalar = |key: &str, default_val: u32| -> Result<Vec<usize>> {
            if let Some(v) = m.get_u32_array(key) {
                ensure!(
                    v.len() >= n_trunk,
                    "GGUF array {key} len {} < n_trunk {n_trunk}",
                    v.len()
                );
                Ok(v.into_iter().map(|x| x as usize).collect())
            } else {
                let s = m.get_u32(key).unwrap_or(default_val) as usize;
                Ok(vec![s; block_count])
            }
        };

        let kv_arr = arr_or_scalar("nemochonk.attention.head_count_kv", 1)?;
        let ff_arr = arr_or_scalar("nemochonk.feed_forward_length", 0)?;
        let exp_ff_arr = arr_or_scalar("nemochonk.expert_feed_forward_length", 0)?;

        let mut blocks = Vec::with_capacity(n_trunk);
        let mut sub_cursor = 0usize;
        for bidx in 0..n_trunk {
            let mixer = if kv_arr[bidx] == 0 {
                NemoMixerKind::Gdp
            } else {
                ensure!(
                    kv_arr[bidx] == 1,
                    "nemochonk block {bidx} requires head_count_kv in {{0, 1}}, got {}",
                    kv_arr[bidx]
                );
                NemoMixerKind::Dsa { has_indexer: true }
            };
            let ffn = if exp_ff_arr[bidx] > 0 {
                NemoFfnKind::LatentMoE
            } else if ff_arr[bidx] > 0 {
                NemoFfnKind::Dense
            } else {
                NemoFfnKind::None
            };
            let mixer_sub = sub_cursor;
            sub_cursor += 1;
            let ffn_sub = if ffn != NemoFfnKind::None {
                let s = sub_cursor;
                sub_cursor += 1;
                Some(s)
            } else {
                None
            };
            blocks.push(NemoBlockSpec {
                block_idx: bidx,
                mixer,
                ffn,
                mixer_sublayer: mixer_sub,
                ffn_sublayer: ffn_sub,
            });
        }

        let hidden_dim = ff_arr
            .iter()
            .take(n_trunk)
            .copied()
            .max()
            .unwrap_or(0)
            .max(dim);
        let moe_expert_hidden_dim = exp_ff_arr
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(dim);
        let moe_num_experts = m.get_u32("nemochonk.expert_count").unwrap_or(512) as usize;
        let moe_top_k = m.get_u32("nemochonk.expert_used_count").unwrap_or(10) as usize;
        let moe_num_shared_experts = m.get_u32("nemochonk.expert_shared_count").unwrap_or(1) as usize;
        let moe_routed_scale = m.get_f32("nemochonk.expert_weights_scale").unwrap_or(3.16);
        let moe_latent_dim = m.get_u32("nemochonk.moe_latent_size").unwrap_or(768) as usize;
        let moe_shortcut = g.tensors.iter().any(|t| t.name.ends_with(".hc_moe_read.weight"));
        let moe_use_bias = g.tensors.iter().any(|t| t.name.ends_with(".exp_probs_b.bias"));
        let tied_embeddings = !g.tensors.iter().any(|t| t.name == "output.weight");

        let dsa_n_heads = m.get_u32("nemochonk.attention.indexer.head_count").unwrap_or(4) as usize;
        let dsa_head_dim = m.get_u32("nemochonk.attention.indexer.key_length").unwrap_or(128) as usize;
        let dsa_topk = m.get_u32("nemochonk.attention.indexer.top_k").unwrap_or(2048) as usize;

        let gdp_conv_kernel = m.get_u32("nemochonk.ssm.conv_kernel").unwrap_or(4) as usize;
        let gdp_qk_heads = m.get_u32("nemochonk.ssm.group_count").unwrap_or(24) as usize;
        let gdp_qk_head_dim = m.get_u32("nemochonk.ssm.state_size").unwrap_or(128) as usize;
        let gdp_v_heads = m.get_u32("nemochonk.ssm.time_step_rank").unwrap_or(gdp_qk_heads as u32) as usize;
        let ssm_inner = m.get_u32("nemochonk.ssm.inner_size").unwrap_or((gdp_v_heads * 64) as u32) as usize;
        ensure!(
            gdp_v_heads > 0 && ssm_inner % gdp_v_heads == 0,
            "invalid nemochonk ssm.inner_size={ssm_inner} time_step_rank={gdp_v_heads}"
        );
        let gdp_v_head_dim = ssm_inner / gdp_v_heads;
        let gdp_decay_min = m.get_f32("nemochonk.ssm.decay_min").unwrap_or(0.0);
        let num_residuals = m.get_u32("nemochonk.hyper_connection.count").unwrap_or(3) as usize;

        let has_inline_mtp = nextn == 1
            && g.tensors
                .iter()
                .any(|t| t.name == format!("blk.{n_trunk}.nextn.eh_proj.weight"));
        let mtp_shortcut_moe = has_inline_mtp
            && g.tensors
                .iter()
                .any(|t| t.name == format!("blk.{n_trunk}.ffn_pre_exp_norm.weight"));

        Ok(Self {
            dim,
            n_layers: sub_cursor,
            head_dim,
            hidden_dim,
            n_heads,
            n_kv_heads: 1,
            norm_eps,
            vocab_size,
            tied_embeddings,
            max_position_embeddings: max_pos,
            clamp_scale: 16.0,
            num_residuals,
            max_forget: 0.1,
            gdp_qk_heads,
            gdp_v_heads,
            gdp_qk_head_dim,
            gdp_v_head_dim,
            gdp_conv_kernel,
            gdp_num_householder: 3,
            gdp_decay_min,
            dsa_topk,
            dsa_n_heads,
            dsa_head_dim,
            dsa_norm_eps,
            dsa_fp8_indexer: true,
            dsa_fp8_kv_cache: head_dim == 256,
            moe_num_experts,
            moe_top_k,
            moe_routed_scale,
            moe_expert_hidden_dim,
            moe_num_shared_experts,
            moe_latent_dim,
            moe_latent_rms_norm: true,
            moe_shortcut,
            moe_use_bias,
            mtp_n_layers: usize::from(has_inline_mtp),
            mtp_depth: if has_inline_mtp { 3 } else { 0 },
            mtp_megatron_norm: has_inline_mtp,
            mtp_is_moe: has_inline_mtp,
            mtp_shortcut_moe,
            mtp_dsa_topk: if has_inline_mtp { dsa_topk } else { 0 },
            mtp_fp8_kv_cache: false,
            blocks,
        })
    }

    pub fn is_nemochonk_dir(dir: &Path) -> bool {
        let p = dir.join("params.json");
        if !p.is_file() {
            return false;
        }
        let Ok(txt) = std::fs::read_to_string(p) else {
            return false;
        };
        txt.contains("\"hybrid_layer_pattern\"") && txt.contains("\"gdp\"")
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("params.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        Self::from_params_json_str(&txt)
    }

    pub fn from_params_json_str(txt: &str) -> Result<Self> {
        let raw: RawParams = serde_json::from_str(txt).context("parse NemoChonk params.json")?;
        let pat: Vec<char> = raw.hybrid_layer_pattern.trim().chars().collect();
        ensure!(
            pat.len() == raw.n_layers,
            "hybrid_layer_pattern len {} != n_layers {}",
            pat.len(),
            raw.n_layers
        );
        let mut blocks: Vec<NemoBlockSpec> = Vec::new();
        for (sub_idx, &ch) in pat.iter().enumerate() {
            match ch {
                'M' => blocks.push(NemoBlockSpec {
                    block_idx: blocks.len(),
                    mixer: NemoMixerKind::Gdp,
                    ffn: NemoFfnKind::None,
                    mixer_sublayer: sub_idx,
                    ffn_sublayer: None,
                }),
                '*' => blocks.push(NemoBlockSpec {
                    block_idx: blocks.len(),
                    mixer: NemoMixerKind::Dsa { has_indexer: true },
                    ffn: NemoFfnKind::None,
                    mixer_sublayer: sub_idx,
                    ffn_sublayer: None,
                }),
                '-' => {
                    let prev = blocks
                        .last_mut()
                        .with_context(|| format!("sublayer {sub_idx} '-' without preceding mixer"))?;
                    ensure!(prev.ffn == NemoFfnKind::None, "sublayer {sub_idx} attaches second FFN");
                    prev.ffn = NemoFfnKind::Dense;
                    prev.ffn_sublayer = Some(sub_idx);
                }
                'E' => {
                    let prev = blocks
                        .last_mut()
                        .with_context(|| format!("sublayer {sub_idx} 'E' without preceding mixer"))?;
                    ensure!(prev.ffn == NemoFfnKind::None, "sublayer {sub_idx} attaches second FFN");
                    prev.ffn = NemoFfnKind::LatentMoE;
                    prev.ffn_sublayer = Some(sub_idx);
                }
                other => bail!("unsupported hybrid_layer_pattern symbol {other:?} at {sub_idx}"),
            }
        }
        ensure!(raw.gdp.n_qk_heads == raw.gdp.n_v_heads, "GDP requires equal qk and v head counts");

        let (mtp_n_layers, mtp_depth, mtp_megatron_norm, mtp_is_moe, mtp_shortcut_moe, mtp_dsa_topk, mtp_fp8_kv_cache) =
            if let Some(m) = raw.mtp {
                let (tk, fp8_kv) = m
                    .dsa
                    .map(|d| (d.topk, d.fp8_kv_cache))
                    .unwrap_or((raw.dsa.topk, false));
                (
                    m.n_layers,
                    m.depth,
                    m.norm_strategy == "megatron",
                    m.is_moe,
                    m.shortcut_moe,
                    tk,
                    fp8_kv,
                )
            } else {
                (0, 0, false, false, false, 0, false)
            };

        Ok(Self {
            dim: raw.dim,
            n_layers: raw.n_layers,
            head_dim: raw.head_dim,
            hidden_dim: raw.hidden_dim,
            n_heads: raw.n_heads,
            n_kv_heads: raw.n_kv_heads,
            norm_eps: raw.norm_eps,
            vocab_size: raw.vocab_size,
            tied_embeddings: raw.tied_embeddings,
            max_position_embeddings: raw.max_position_embeddings,
            clamp_scale: raw.squared_relu_tanh_clamp_scale,
            num_residuals: raw.residual.wide_residual.num_residuals,
            max_forget: raw
                .residual
                .wide_residual
                .retention
                .map(|r| r.max_forget)
                .or(raw.residual.wide_residual.max_forget)
                .unwrap_or(0.1),
            gdp_qk_heads: raw.gdp.n_qk_heads,
            gdp_v_heads: raw.gdp.n_v_heads,
            gdp_qk_head_dim: raw.gdp.qk_head_dim,
            gdp_v_head_dim: raw.gdp.v_head_dim,
            gdp_conv_kernel: raw.gdp.conv_kernel_size,
            gdp_num_householder: raw.gdp.num_householder,
            gdp_decay_min: raw.gdp.decay.and_then(|d| d.lower_bound).unwrap_or(0.0),
            dsa_topk: raw.dsa.topk,
            dsa_n_heads: raw.dsa.n_heads,
            dsa_head_dim: raw.dsa.head_dim,
            dsa_norm_eps: raw.dsa.norm_eps,
            dsa_fp8_indexer: raw.dsa.fp8_indexer,
            dsa_fp8_kv_cache: raw.dsa.fp8_kv_cache,
            moe_num_experts: raw.moe.num_experts,
            moe_top_k: raw.moe.num_experts_per_tok,
            moe_routed_scale: raw.moe.routed_scale,
            moe_expert_hidden_dim: raw.moe.expert_hidden_dim,
            moe_num_shared_experts: raw.moe.num_shared_experts,
            moe_latent_dim: raw.moe.expert_latent_dim,
            moe_latent_rms_norm: raw.moe.expert_latent_rms_norm,
            moe_shortcut: raw.moe.shortcut_moe_pos1,
            moe_use_bias: raw.moe.use_load_balancing_bias,
            mtp_n_layers,
            mtp_depth,
            mtp_megatron_norm,
            mtp_is_moe,
            mtp_shortcut_moe,
            mtp_dsa_topk,
            mtp_fp8_kv_cache,
            blocks,
        })
    }

    pub fn num_gdp_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.mixer == NemoMixerKind::Gdp).count()
    }

    pub fn num_dsa_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| matches!(b.mixer, NemoMixerKind::Dsa { .. }))
            .count()
    }

    pub fn gdp_q_dim(&self) -> usize {
        self.gdp_qk_heads * self.gdp_qk_head_dim
    }

    pub fn gdp_k_dim(&self) -> usize {
        self.gdp_qk_heads * self.gdp_num_householder * self.gdp_qk_head_dim
    }

    pub fn gdp_v_dim(&self) -> usize {
        self.gdp_v_heads * self.gdp_num_householder * self.gdp_v_head_dim
    }

    pub fn gdp_o_dim(&self) -> usize {
        self.gdp_v_heads * self.gdp_v_head_dim
    }

    pub fn gdp_conv_dim(&self) -> usize {
        self.gdp_q_dim() + self.gdp_k_dim() + self.gdp_v_dim()
    }
}

// ============================================================================
// FP8 E4M3 / UE8M0 / MXFP4 E2M1 exact bitwise conversion & CPU reference math
// ============================================================================

#[inline]
pub fn round_bf16_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) & 0xFFFF_0000)
}

#[inline]
pub fn ue8m0_to_f32(exp: u8) -> f32 {
    if exp == 0 {
        f32::from_bits(0x0040_0000) // 2^-127
    } else if exp == 255 {
        f32::NAN
    } else {
        f32::from_bits((exp as u32) << 23)
    }
}

#[inline]
pub fn upward_pow2_scale_f32(amax: f32, amax_floor: f32, fp8_max: f32) -> (f32, f32, u8) {
    let a = amax.max(amax_floor);
    let raw = a / fp8_max;
    let bits = (raw.to_bits().wrapping_add(0x007F_FFFF)) & 0x7F80_0000;
    let exp = ((bits >> 23) & 0xFF).min(254) as u8;
    let scale = if exp == 0 { 0.0 } else { f32::from_bits((exp as u32) << 23) };
    let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    (scale, inv, exp)
}

#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 0 {
        sign * (man as f32) * (1.0 / 512.0) // 2^-6 * (man / 8)
    } else if exp == 15 && man == 7 {
        f32::NAN
    } else {
        sign * (1.0 + (man as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
    }
}

#[inline]
pub fn f32_to_e4m3_rtne(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = val.abs().min(448.0);
    if ax == 0.0 {
        return sign;
    }
    // Exact nearest-even search over the 127 finite non-negative E4M3 codes (fast for load/tests).
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..0x7F {
        let cand = e4m3_to_f32(code);
        let err = (ax - cand).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

#[inline]
pub fn mxfp4_e2m1_to_f32(nib: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0x0F) as usize]
}

/// Convert consolidated `BF16 [rows, cols]` + `F32 [rows, cols / 32]` power-of-two `qscale_weight`
/// into `MXFP8` `E4M3 [rows, cols]` + `UE8M0 [rows, cols / 32]`.
pub fn quantize_bf16_qscale_to_mxfp8_cpu(
    bf16_bytes: &[u8],
    f32_scale_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    use std::sync::OnceLock;
    static BF16_E4M3_LUT: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
    let lut = BF16_E4M3_LUT.get_or_init(|| {
        let mut t = Box::new([0u8; 65536]);
        for bits in 0..=u16::MAX {
            t[bits as usize] = f32_to_e4m3_rtne(bf16::from_bits(bits).to_f32());
        }
        t
    });

    ensure!(cols.is_multiple_of(32), "MXFP8 cols {cols} must be divisible by 32");
    let k32 = cols / 32;
    ensure!(bf16_bytes.len() == rows * cols * 2, "BF16 byte len mismatch");
    ensure!(f32_scale_bytes.len() == rows * k32 * 4, "qscale_weight byte len mismatch");

    let mut codes = vec![0u8; rows * cols];
    let mut e8m0 = vec![0u8; rows * k32];

    for r in 0..rows {
        for g in 0..k32 {
            let s_idx = r * k32 + g;
            let s_bits = u32::from_le_bytes(f32_scale_bytes[s_idx * 4..s_idx * 4 + 4].try_into().unwrap());
            ensure!(
                (s_bits & 0x807F_FFFF) == 0,
                "MXFP8 qscale_weight must be a positive power of two (got bits 0x{s_bits:08x})"
            );
            let exp = ((s_bits >> 23) & 0xFF) as u8;
            ensure!((1..=254).contains(&exp), "MXFP8 qscale_weight exponent {exp} out of [1, 254]");
            e8m0[s_idx] = exp;
            let inv_scale = 1.0f32 / f32::from_bits(s_bits);
            let base = r * cols + g * 32;
            for j in 0..32 {
                let idx = base + j;
                let w = bf16::from_le_bytes([bf16_bytes[2 * idx], bf16_bytes[2 * idx + 1]]).to_f32();
                // Since `w` is BF16 and `inv_scale` is an exact power of two, `w * inv_scale`
                // has <= 7 mantissa bits and is lossless in BF16 across E4M3's entire [2^-9, 448] range.
                let scaled_bf16 = bf16::from_f32((w * inv_scale).clamp(-448.0, 448.0));
                codes[idx] = lut[scaled_bf16.to_bits() as usize];
            }
        }
    }
    Ok((codes, e8m0))
}

#[inline]
pub fn cpu_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn cpu_silu(x: f32) -> f32 {
    x * cpu_sigmoid(x)
}

#[inline]
pub fn cpu_softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Clamped squared ReLU (`relu(bf16(scale * tanh(x / scale)))^2`) returning `f32` rounded to `bf16`.
#[inline]
pub fn cpu_clamped_relu2(x: f32, clamp_scale: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let clamped = bf16::from_f32(clamp_scale * (x / clamp_scale).tanh()).to_f32();
    bf16::from_f32(clamped * clamped).to_f32()
}

/// Score-space sigmoid top-k router with additive load-balancing bias and `routed_scale`.
pub fn cpu_sigmoid_bias_topk(
    logits: &[f32],
    biases: &[f32],
    top_k: usize,
    routed_scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let n = logits.len();
    assert_eq!(biases.len(), n);
    let scores: Vec<f32> = logits.iter().map(|&l| cpu_sigmoid(l)).collect();
    let mut order: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, s + biases[i]))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    order.truncate(top_k.min(n));
    let ids: Vec<usize> = order.iter().map(|&(i, _)| i).collect();
    let denom: f32 = ids.iter().map(|&i| scores[i]).sum::<f32>().max(1e-20);
    let weights: Vec<f32> = ids.iter().map(|&i| routed_scale * scores[i] / denom).collect();
    (ids, weights)
}

pub fn cpu_rmsnorm_bf16(x: &[bf16], weight: &[bf16], eps: f32) -> Vec<bf16> {
    let d = weight.len();
    let n_rows = x.len() / d;
    let mut out = vec![bf16::ZERO; x.len()];
    for r in 0..n_rows {
        let row = &x[r * d..(r + 1) * d];
        let sq: f32 = row.iter().map(|v| {
            let f = v.to_f32();
            f * f
        }).sum();
        let rstd = (sq / (d as f32) + eps).sqrt().recip();
        for c in 0..d {
            out[r * d + c] = bf16::from_f32(row[c].to_f32() * rstd * weight[c].to_f32());
        }
    }
    out
}

pub fn cpu_layernorm_bf16(x: &[bf16], weight: &[bf16], bias: &[bf16], eps: f32) -> Vec<bf16> {
    let d = weight.len();
    let n_rows = x.len() / d;
    let mut out = vec![bf16::ZERO; x.len()];
    for r in 0..n_rows {
        let row = &x[r * d..(r + 1) * d];
        let mean: f32 = row.iter().map(|v| v.to_f32()).sum::<f32>() / (d as f32);
        let var: f32 = row
            .iter()
            .map(|v| {
                let df = v.to_f32() - mean;
                df * df
            })
            .sum::<f32>()
            / (d as f32);
        let rstd = (var + eps).sqrt().recip();
        for c in 0..d {
            out[r * d + c] = bf16::from_f32((row[c].to_f32() - mean) * rstd * weight[c].to_f32() + bias[c].to_f32());
        }
    }
    out
}

/// Fused WideResidual write (`Y_s = gamma_s X_s + 2 sigmoid(w_s) (U + U_extra)`) + read + RMSNorm.
#[allow(clippy::too_many_arguments)]
pub fn cpu_wide_write_read_rmsnorm(
    streams: &mut [bf16],
    update: Option<&[bf16]>,
    extra_update: Option<&[bf16]>,
    write_logit: Option<&[bf16]>,
    retention_logit: Option<&[bf16]>,
    max_forget: f32,
    read_logit: &[bf16],
    norm_weight: &[bf16],
    eps: f32,
    num_tokens: usize,
    dim: usize,
) -> Vec<bf16> {
    let n_streams = read_logit.len();
    assert_eq!(streams.len(), num_tokens * n_streams * dim);
    if let (Some(upd), Some(wl)) = (update, write_logit) {
        assert_eq!(upd.len(), num_tokens * dim);
        assert_eq!(wl.len(), n_streams);
        let write_fac: Vec<f32> = wl.iter().map(|l| bf16::from_f32(2.0 * cpu_sigmoid(l.to_f32())).to_f32()).collect();
        let ret_fac: Vec<f32> = if let Some(rl) = retention_logit {
            rl.iter()
                .map(|l| bf16::from_f32(1.0 - max_forget * cpu_sigmoid(-l.to_f32())).to_f32())
                .collect()
        } else {
            vec![1.0; n_streams]
        };
        for t in 0..num_tokens {
            for c in 0..dim {
                let mut u = upd[t * dim + c].to_f32();
                if let Some(ex) = extra_update {
                    u = bf16::from_f32(u + ex[t * dim + c].to_f32()).to_f32();
                }
                for s in 0..n_streams {
                    let idx = (t * n_streams + s) * dim + c;
                    let xs = streams[idx].to_f32();
                    streams[idx] = bf16::from_f32(xs * ret_fac[s] + u * write_fac[s]);
                }
            }
        }
    }

    let read_fac: Vec<f32> = read_logit
        .iter()
        .map(|l| bf16::from_f32(cpu_sigmoid(l.to_f32())).to_f32())
        .collect();
    let mut mixed = vec![bf16::ZERO; num_tokens * dim];
    for t in 0..num_tokens {
        for c in 0..dim {
            let mut acc = 0.0f32;
            for s in 0..n_streams {
                acc += read_fac[s] * streams[(t * n_streams + s) * dim + c].to_f32();
            }
            mixed[t * dim + c] = bf16::from_f32(acc);
        }
    }
    cpu_rmsnorm_bf16(&mixed, norm_weight, eps)
}

/// Single-token 3-Householder GDP recurrence + `RMSNormGated(norm_before_gate = False)`.
/// `state` has shape `[n_heads, v_dim, k_dim]` in row-major `f32`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_gdp_h3_step_and_gated_norm(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay_raw: &[f32],
    beta_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gate: &[f32],
    o_norm_w: &[f32],
    eps: f32,
    n_heads: usize,
    n_u: usize,
    k_dim: usize,
    v_dim: usize,
) -> Vec<f32> {
    cpu_gdp_h3_step_and_gated_norm_scaled(
        state, q, k, v, decay_raw, beta_raw, a_log, dt_bias, gate, o_norm_w, eps, n_heads, n_u, k_dim, v_dim, 2.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_gdp_h3_step_and_gated_norm_scaled(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay_raw: &[f32],
    beta_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gate: &[f32],
    o_norm_w: &[f32],
    eps: f32,
    n_heads: usize,
    n_u: usize,
    k_dim: usize,
    v_dim: usize,
    beta_scale: f32,
) -> Vec<f32> {
    let q_scale = (k_dim as f32).sqrt().recip();
    let mut out = vec![0.0f32; n_heads * v_dim];
    for h in 0..n_heads {
        let g = (-a_log[h].exp() * cpu_softplus(decay_raw[h] + dt_bias[h])).exp();
        let st = &mut state[h * v_dim * k_dim..(h + 1) * v_dim * k_dim];
        // u = 0..n_u Householder delta-rule updates (decay `g` applied ONLY on u == 0)
        for u in 0..n_u {
            if u == 0 {
                for x in st.iter_mut() {
                    *x *= g;
                }
            }
            let k_slice = &k[(h * n_u + u) * k_dim..(h * n_u + u + 1) * k_dim];
            let k_norm = (k_slice.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
            let beta = beta_scale * cpu_sigmoid(beta_raw[h * n_u + u]);
            let v_slice = &v[(h * n_u + u) * v_dim..(h * n_u + u + 1) * v_dim];
            for vi in 0..v_dim {
                let row = &mut st[vi * k_dim..(vi + 1) * k_dim];
                let mut sk = 0.0f32;
                for ki in 0..k_dim {
                    sk += row[ki] * (k_slice[ki] * k_norm);
                }
                let delta = beta * (v_slice[vi] - sk);
                for ki in 0..k_dim {
                    row[ki] += delta * (k_slice[ki] * k_norm);
                }
            }
        }
        // Query readout + post-gate RMSNorm (`norm_before_gate = False`: `rms_norm(o * silu(gate)) * w`)
        let q_slice = &q[h * k_dim..(h + 1) * k_dim];
        let q_norm = (q_slice.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip() * q_scale;
        let mut o_gated = vec![0.0f32; v_dim];
        for vi in 0..v_dim {
            let row = &st[vi * k_dim..(vi + 1) * k_dim];
            let mut o_v = 0.0f32;
            for ki in 0..k_dim {
                o_v += row[ki] * (q_slice[ki] * q_norm);
            }
            o_gated[vi] = o_v * cpu_silu(gate[h * v_dim + vi]);
        }
        let rstd = (o_gated.iter().map(|x| x * x).sum::<f32>() / (v_dim as f32) + eps)
            .sqrt()
            .recip();
        for vi in 0..v_dim {
            out[h * v_dim + vi] = o_gated[vi] * rstd * o_norm_w[h * v_dim + vi];
        }
    }
    out
}

/// Pack one DSA indexer key (`128` elements) into Mistral's `132`-byte FP8 row (`[E4M3 x 128 | f32 scale]`).
pub fn cpu_pack_dsa_indexer_key_row(k_normed: &[f32]) -> Vec<u8> {
    let d = k_normed.len();
    let amax = k_normed.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let (scale, inv, _) = upward_pow2_scale_f32(amax, 1e-10, 448.0);
    let mut row = vec![0u8; d + 4];
    for i in 0..d {
        row[i] = f32_to_e4m3_rtne((k_normed[i] * inv).clamp(-448.0, 448.0));
    }
    row[d..d + 4].copy_from_slice(&scale.to_le_bytes());
    row
}

/// Pack one DSA MQA `[K(256) | V(256)]` pair into Mistral's `528`-byte `fp8_ds_mla` row
/// (`[K e4m3 (256) | V e4m3 (256) | 4 x f32 pow2 scales per 128]`).
pub fn cpu_pack_dsa_mqa_kv_row(k: &[f32], v: &[f32]) -> Vec<u8> {
    let hd = k.len();
    assert_eq!(v.len(), hd);
    assert!(hd.is_multiple_of(128));
    let groups = hd / 128;
    let mut row = vec![0u8; 2 * hd + 2 * groups * 4];
    for (part, src) in [(0usize, k), (1usize, v)] {
        for g in 0..groups {
            let chunk = &src[g * 128..(g + 1) * 128];
            let amax = chunk.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let (scale, inv, _) = upward_pow2_scale_f32(amax, 0.0, 448.0);
            for i in 0..128 {
                row[part * hd + g * 128 + i] = f32_to_e4m3_rtne((chunk[i] * inv).clamp(-448.0, 448.0));
            }
            let s_off = 2 * hd + (part * groups + g) * 4;
            row[s_off..s_off + 4].copy_from_slice(&scale.to_le_bytes());
        }
    }
    row
}

// ============================================================================
// Full CPU Reference Forward Pass & Synthetic Consolidated Toy Checkpoint
// ============================================================================

fn read_bf16_vec(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<bf16>> {
    let b = st.get(name, Dtype::Bf16, shape)?;
    Ok(b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]])).collect())
}

fn read_f32_vec(st: &Safetensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let b = st.get(name, Dtype::F32, shape)?;
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn cpu_linear_maybe_mxfp8(
    st: &Safetensors,
    prefix: &str,
    x: &[bf16],
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<bf16>> {
    let w_name = format!("{prefix}.weight");
    let qs_name = format!("{prefix}.qscale_weight");
    let w_bytes = st.get(&w_name, Dtype::Bf16, &[out_dim, in_dim])?;
    let n_tok = x.len() / in_dim;
    let mut out = vec![bf16::ZERO; n_tok * out_dim];

    if st.has(&qs_name) {
        let qs_bytes = st.get(&qs_name, Dtype::F32, &[out_dim, in_dim / 32])?;
        let (codes, e8m0) = quantize_bf16_qscale_to_mxfp8_cpu(w_bytes, qs_bytes, out_dim, in_dim)?;
        let k32 = in_dim / 32;
        for t in 0..n_tok {
            let xr = &x[t * in_dim..(t + 1) * in_dim];
            for r in 0..out_dim {
                let mut acc = 0.0f32;
                for g in 0..k32 {
                    let ws = ue8m0_to_f32(e8m0[r * k32 + g]);
                    let mut sub = 0.0f32;
                    for j in 0..32 {
                        sub += e4m3_to_f32(codes[r * in_dim + g * 32 + j]) * xr[g * 32 + j].to_f32();
                    }
                    acc += sub * ws;
                }
                out[t * out_dim + r] = bf16::from_f32(acc);
            }
        }
    } else {
        for t in 0..n_tok {
            let xr = &x[t * in_dim..(t + 1) * in_dim];
            for r in 0..out_dim {
                let mut acc = 0.0f32;
                let row_off = r * in_dim * 2;
                for c in 0..in_dim {
                    let w = bf16::from_le_bytes([w_bytes[row_off + 2 * c], w_bytes[row_off + 2 * c + 1]]).to_f32();
                    acc += w * xr[c].to_f32();
                }
                out[t * out_dim + r] = bf16::from_f32(acc);
            }
        }
    }
    Ok(out)
}

fn cpu_mxfp4_expert_linear(
    w_packed: &[u8],
    w_scales: &[u8],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let k32 = in_dim / 32;
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let mut acc = 0.0f32;
        for g in 0..k32 {
            let ws = ue8m0_to_f32(w_scales[r * k32 + g]);
            let mut sub = 0.0f32;
            let byte_base = r * (in_dim / 2) + g * 16;
            for b in 0..16 {
                let packed = w_packed[byte_base + b];
                sub += mxfp4_e2m1_to_f32(packed & 0x0F) * x[g * 32 + 2 * b];
                sub += mxfp4_e2m1_to_f32(packed >> 4) * x[g * 32 + 2 * b + 1];
            }
            acc += sub * ws;
        }
        out[r] = acc;
    }
    out
}

fn cpu_run_dsa_layer(
    st: &Safetensors,
    pfx: &str,
    cfg: &NemoChonkConfig,
    x_norm: &[bf16],
    topk_cap: usize,
    fp8_kv_cache: bool,
) -> Result<Vec<bf16>> {
    let n_tok = x_norm.len() / cfg.dim;
    let q_all = cpu_linear_maybe_mxfp8(st, &format!("{pfx}.attention.wq"), x_norm, cfg.n_heads * cfg.head_dim, cfg.dim)?;
    let k_all = cpu_linear_maybe_mxfp8(st, &format!("{pfx}.attention.wk"), x_norm, cfg.n_kv_heads * cfg.head_dim, cfg.dim)?;
    let v_all = cpu_linear_maybe_mxfp8(st, &format!("{pfx}.attention.wv"), x_norm, cfg.n_kv_heads * cfg.head_dim, cfg.dim)?;

    // Indexer
    let qi_w = read_bf16_vec(st, &format!("{pfx}.attention.indexer.q_input_norm.weight"), &[cfg.dim])?;
    let qi_b = read_bf16_vec(st, &format!("{pfx}.attention.indexer.q_input_norm.bias"), &[cfg.dim])?;
    let q_in = cpu_layernorm_bf16(x_norm, &qi_w, &qi_b, cfg.dsa_norm_eps);
    let iq_all = cpu_linear_maybe_mxfp8(
        st,
        &format!("{pfx}.attention.indexer.wq_b"),
        &q_in,
        cfg.dsa_n_heads * cfg.dsa_head_dim,
        cfg.dim,
    )?;
    let ik_raw = cpu_linear_maybe_mxfp8(st, &format!("{pfx}.attention.indexer.wk"), x_norm, cfg.dsa_head_dim, cfg.dim)?;
    let kn_w = read_bf16_vec(st, &format!("{pfx}.attention.indexer.k_norm.weight"), &[cfg.dsa_head_dim])?;
    let kn_b = read_bf16_vec(st, &format!("{pfx}.attention.indexer.k_norm.bias"), &[cfg.dsa_head_dim])?;
    let ik_norm = cpu_layernorm_bf16(&ik_raw, &kn_w, &kn_b, cfg.dsa_norm_eps);
    let iw_all = cpu_linear_maybe_mxfp8(st, &format!("{pfx}.attention.indexer.weights_proj"), x_norm, cfg.dsa_n_heads, cfg.dim)?;

    let mut idx_cache: Vec<Vec<u8>> = Vec::with_capacity(n_tok);
    let mut kv_deq_k: Vec<Vec<f32>> = Vec::with_capacity(n_tok);
    let mut kv_deq_v: Vec<Vec<f32>> = Vec::with_capacity(n_tok);

    for t in 0..n_tok {
        let ik_f32: Vec<f32> = ik_norm[t * cfg.dsa_head_dim..(t + 1) * cfg.dsa_head_dim]
            .iter()
            .map(|x| x.to_f32())
            .collect();
        idx_cache.push(cpu_pack_dsa_indexer_key_row(&ik_f32));

        let kf: Vec<f32> = k_all[t * cfg.head_dim..(t + 1) * cfg.head_dim]
            .iter()
            .map(|x| x.to_f32())
            .collect();
        let vf: Vec<f32> = v_all[t * cfg.head_dim..(t + 1) * cfg.head_dim]
            .iter()
            .map(|x| x.to_f32())
            .collect();
        if fp8_kv_cache {
            let row = cpu_pack_dsa_mqa_kv_row(&kf, &vf);
            let groups = cfg.head_dim / 128;
            let mut dk = vec![0.0f32; cfg.head_dim];
            let mut dv = vec![0.0f32; cfg.head_dim];
            for g in 0..groups {
                let sk_off = 2 * cfg.head_dim + g * 4;
                let sv_off = 2 * cfg.head_dim + (groups + g) * 4;
                let sk = f32::from_le_bytes(row[sk_off..sk_off + 4].try_into().unwrap());
                let sv = f32::from_le_bytes(row[sv_off..sv_off + 4].try_into().unwrap());
                for i in 0..128 {
                    dk[g * 128 + i] = e4m3_to_f32(row[g * 128 + i]) * sk;
                    dv[g * 128 + i] = e4m3_to_f32(row[cfg.head_dim + g * 128 + i]) * sv;
                }
            }
            kv_deq_k.push(dk);
            kv_deq_v.push(dv);
        } else {
            kv_deq_k.push(kf);
            kv_deq_v.push(vf);
        }
    }

    let weights_scale = ((cfg.dsa_head_dim * cfg.dsa_n_heads) as f32).sqrt().recip();
    let sm_scale = (cfg.head_dim as f32).sqrt().recip();
    let mut attn_concat = vec![bf16::ZERO; n_tok * cfg.n_heads * cfg.head_dim];

    for t in 0..n_tok {
        // Quantize indexer Q per head (UE8M0)
        let mut q_fp8 = vec![0.0f32; cfg.dsa_n_heads * cfg.dsa_head_dim];
        let mut w_scaled = vec![0.0f32; cfg.dsa_n_heads];
        for h in 0..cfg.dsa_n_heads {
            let qh = &iq_all[(t * cfg.dsa_n_heads + h) * cfg.dsa_head_dim..(t * cfg.dsa_n_heads + h + 1) * cfg.dsa_head_dim];
            let amax = qh.iter().fold(0.0f32, |m, v| m.max(v.to_f32().abs()));
            let (qs, qinv, _) = upward_pow2_scale_f32(amax, 1e-10, 448.0);
            for i in 0..cfg.dsa_head_dim {
                q_fp8[h * cfg.dsa_head_dim + i] = e4m3_to_f32(f32_to_e4m3_rtne((qh[i].to_f32() * qinv).clamp(-448.0, 448.0)));
            }
            w_scaled[h] = iw_all[t * cfg.dsa_n_heads + h].to_f32() * qs * weights_scale;
        }
        // Score causal keys 0..=t
        let mut scored: Vec<(usize, f32)> = (0..=t)
            .map(|s| {
                let krow = &idx_cache[s];
                let ks = f32::from_le_bytes(krow[cfg.dsa_head_dim..cfg.dsa_head_dim + 4].try_into().unwrap());
                let mut sum_h = 0.0f32;
                for h in 0..cfg.dsa_n_heads {
                    let mut dot = 0.0f32;
                    for i in 0..cfg.dsa_head_dim {
                        dot += q_fp8[h * cfg.dsa_head_dim + i] * e4m3_to_f32(krow[i]);
                    }
                    sum_h += w_scaled[h] * dot.max(0.0);
                }
                (s, ks * sum_h)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(topk_cap.min(t + 1));

        for h in 0..cfg.n_heads {
            let qh = &q_all[(t * cfg.n_heads + h) * cfg.head_dim..(t * cfg.n_heads + h + 1) * cfg.head_dim];
            let logits: Vec<f32> = scored
                .iter()
                .map(|&(s, _)| {
                    let kr = &kv_deq_k[s];
                    let mut dot = 0.0f32;
                    for d in 0..cfg.head_dim {
                        dot += qh[d].to_f32() * kr[d];
                    }
                    dot * sm_scale
                })
                .collect();
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
            let denom: f32 = exps.iter().sum::<f32>().max(1e-20);
            for d in 0..cfg.head_dim {
                let mut acc = 0.0f32;
                for (idx, &(s, _)) in scored.iter().enumerate() {
                    acc += (exps[idx] / denom) * kv_deq_v[s][d];
                }
                attn_concat[(t * cfg.n_heads + h) * cfg.head_dim + d] = bf16::from_f32(acc);
            }
        }
    }

    cpu_linear_maybe_mxfp8(st, &format!("{pfx}.attention.wo"), &attn_concat, cfg.dim, cfg.n_heads * cfg.head_dim)
}

fn cpu_run_latent_moe(
    st: &Safetensors,
    pfx: &str,
    cfg: &NemoChonkConfig,
    routed_in: &[bf16],
    shared_in: &[bf16],
) -> Result<(Vec<bf16>, Vec<bf16>)> {
    let n_tok = routed_in.len() / cfg.dim;
    // Shared expert
    let sh_h = cpu_linear_maybe_mxfp8(
        st,
        &format!("{pfx}.shared_experts.w1"),
        shared_in,
        cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts,
        cfg.dim,
    )?;
    let sh_act: Vec<bf16> = sh_h
        .iter()
        .map(|v| bf16::from_f32(cpu_clamped_relu2(v.to_f32(), cfg.clamp_scale)))
        .collect();
    let shared_out = cpu_linear_maybe_mxfp8(
        st,
        &format!("{pfx}.shared_experts.w2"),
        &sh_act,
        cfg.dim,
        cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts,
    )?;

    // Router logits in FP32
    let gate_b = st.get(&format!("{pfx}.gate.weight"), Dtype::Bf16, &[cfg.moe_num_experts, cfg.dim])?;
    let biases = if cfg.moe_use_bias {
        read_f32_vec(st, &format!("{pfx}.router_biases"), &[cfg.moe_num_experts])?
    } else {
        vec![0.0; cfg.moe_num_experts]
    };
    let z_lat = cpu_linear_maybe_mxfp8(
        st,
        &format!("{pfx}.routed_expert_down_proj"),
        routed_in,
        cfg.moe_latent_dim,
        cfg.dim,
    )?;
    let lat_norm_w = read_bf16_vec(st, &format!("{pfx}.routed_expert_norm.weight"), &[cfg.moe_latent_dim])?;

    let mut y_lat = vec![bf16::ZERO; n_tok * cfg.moe_latent_dim];
    for t in 0..n_tok {
        let xr = &routed_in[t * cfg.dim..(t + 1) * cfg.dim];
        let mut r_logits = vec![0.0f32; cfg.moe_num_experts];
        for e in 0..cfg.moe_num_experts {
            let mut acc = 0.0f32;
            let row_off = e * cfg.dim * 2;
            for c in 0..cfg.dim {
                let w = bf16::from_le_bytes([gate_b[row_off + 2 * c], gate_b[row_off + 2 * c + 1]]).to_f32();
                acc += w * xr[c].to_f32();
            }
            r_logits[e] = acc;
        }
        let (ids, wts) = cpu_sigmoid_bias_topk(&r_logits, &biases, cfg.moe_top_k, cfg.moe_routed_scale);
        let zt: Vec<f32> = z_lat[t * cfg.moe_latent_dim..(t + 1) * cfg.moe_latent_dim]
            .iter()
            .map(|v| v.to_f32())
            .collect();
        let mut acc_lat = vec![0.0f32; cfg.moe_latent_dim];
        for (&eid, &wt) in ids.iter().zip(wts.iter()) {
            let w1 = st.get(
                &format!("{pfx}.experts.{eid}.w1.weight"),
                Dtype::U8,
                &[cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 2],
            )?;
            let w1s = st.get(
                &format!("{pfx}.experts.{eid}.w1.weight_scale"),
                Dtype::U8,
                &[cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 32],
            )?;
            let w2 = st.get(
                &format!("{pfx}.experts.{eid}.w2.weight"),
                Dtype::U8,
                &[cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 2],
            )?;
            let w2s = st.get(
                &format!("{pfx}.experts.{eid}.w2.weight_scale"),
                Dtype::U8,
                &[cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 32],
            )?;
            let h1 = cpu_mxfp4_expert_linear(w1, w1s, &zt, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim);
            let h1_act: Vec<f32> = h1.into_iter().map(|v| cpu_clamped_relu2(v, cfg.clamp_scale)).collect();
            let h2 = cpu_mxfp4_expert_linear(w2, w2s, &h1_act, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim);
            for d in 0..cfg.moe_latent_dim {
                acc_lat[d] += wt * h2[d];
            }
        }
        for d in 0..cfg.moe_latent_dim {
            y_lat[t * cfg.moe_latent_dim + d] = bf16::from_f32(acc_lat[d]);
        }
    }
    let y_lat_norm = if cfg.moe_latent_rms_norm {
        cpu_rmsnorm_bf16(&y_lat, &lat_norm_w, cfg.norm_eps)
    } else {
        y_lat
    };
    let routed_out = cpu_linear_maybe_mxfp8(
        st,
        &format!("{pfx}.routed_expert_up_proj"),
        &y_lat_norm,
        cfg.dim,
        cfg.moe_latent_dim,
    )?;
    Ok((routed_out, shared_out))
}

/// Full deterministic CPU reference forward pass on a `NemoChonk` consolidated checkpoint
/// directory, returning `(last_token_logits_f32, last_token_normed_hidden_bf16)`.
pub fn cpu_nemochonk_forward_full(dir: &Path, tokens: &[u32]) -> Result<(Vec<f32>, Vec<bf16>)> {
    ensure!(!tokens.is_empty(), "tokens must be non-empty");
    let cfg = NemoChonkConfig::from_dir(dir)?;
    let st = Safetensors::open_dir(dir)?;
    let n_tok = tokens.len();

    let emb_bytes = st.get("tok_embeddings.weight", Dtype::Bf16, &[cfg.vocab_size, cfg.dim])?;
    let mut streams = vec![bf16::ZERO; n_tok * cfg.num_residuals * cfg.dim];
    for (t, &tid) in tokens.iter().enumerate() {
        let ti = tid as usize;
        ensure!(ti < cfg.vocab_size, "token id {ti} >= vocab_size {}", cfg.vocab_size);
        let row = &emb_bytes[ti * cfg.dim * 2..(ti + 1) * cfg.dim * 2];
        for c in 0..cfg.dim {
            let v = bf16::from_le_bytes([row[2 * c], row[2 * c + 1]]);
            for s in 0..cfg.num_residuals {
                streams[(t * cfg.num_residuals + s) * cfg.dim + c] = v;
            }
        }
    }

    for blk in &cfg.blocks {
        let mpfx = format!("layers.{}", blk.mixer_sublayer);
        let attn_rd = read_bf16_vec(&st, &format!("{mpfx}.attention_connection.reader.read_logit"), &[cfg.num_residuals])?;
        let attn_wr = read_bf16_vec(&st, &format!("{mpfx}.attention_connection.writer.write_logit"), &[cfg.num_residuals])?;
        let attn_rt = read_bf16_vec(
            &st,
            &format!("{mpfx}.attention_connection.writer.discount.retention_logit"),
            &[cfg.num_residuals],
        )?;
        let attn_nw = read_bf16_vec(&st, &format!("{mpfx}.attention_norm.weight"), &[cfg.dim])?;

        // Shortcut-MoE reads wide residual streams BEFORE the mixer writes!
        let shortcut_in = if blk.ffn == NemoFfnKind::LatentMoE && cfg.moe_shortcut {
            let sc_rd = read_bf16_vec(&st, &format!("{mpfx}.shortcut_moe_reader.read_logit"), &[cfg.num_residuals])?;
            let sc_nw = read_bf16_vec(&st, &format!("{mpfx}.shortcut_moe_pre_norm.weight"), &[cfg.dim])?;
            Some(cpu_wide_write_read_rmsnorm(
                &mut streams,
                None,
                None,
                None,
                None,
                cfg.max_forget,
                &sc_rd,
                &sc_nw,
                cfg.norm_eps,
                n_tok,
                cfg.dim,
            ))
        } else {
            None
        };

        let x_mixer = cpu_wide_write_read_rmsnorm(
            &mut streams,
            None,
            None,
            None,
            None,
            cfg.max_forget,
            &attn_rd,
            &attn_nw,
            cfg.norm_eps,
            n_tok,
            cfg.dim,
        );

        let mixer_out = match blk.mixer {
            NemoMixerKind::Gdp => {
                let q_raw = cpu_linear_maybe_mxfp8(&st, &format!("{mpfx}.attention.wq"), &x_mixer, cfg.gdp_q_dim(), cfg.dim)?;
                let k_raw = cpu_linear_maybe_mxfp8(&st, &format!("{mpfx}.attention.wk"), &x_mixer, cfg.gdp_k_dim(), cfg.dim)?;
                let v_raw = cpu_linear_maybe_mxfp8(&st, &format!("{mpfx}.attention.wv"), &x_mixer, cfg.gdp_v_dim(), cfg.dim)?;
                let gate_raw = cpu_linear_maybe_mxfp8(&st, &format!("{mpfx}.attention.wo_gate"), &x_mixer, cfg.gdp_o_dim(), cfg.dim)?;
                let dec_raw = cpu_linear_maybe_mxfp8(&st, &format!("{mpfx}.attention.w_decay"), &x_mixer, cfg.gdp_v_heads, cfg.dim)?;
                let beta_raw = cpu_linear_maybe_mxfp8(
                    &st,
                    &format!("{mpfx}.attention.w_beta"),
                    &x_mixer,
                    cfg.gdp_v_heads * cfg.gdp_num_householder,
                    cfg.dim,
                )?;

                let qc_w = read_bf16_vec(&st, &format!("{mpfx}.attention.q_conv1d.weight"), &[cfg.gdp_q_dim(), cfg.gdp_conv_kernel])?;
                let kc_w = read_bf16_vec(&st, &format!("{mpfx}.attention.k_conv1d.weight"), &[cfg.gdp_k_dim(), cfg.gdp_conv_kernel])?;
                let vc_w = read_bf16_vec(&st, &format!("{mpfx}.attention.v_conv1d.weight"), &[cfg.gdp_v_dim(), cfg.gdp_conv_kernel])?;
                let a_log: Vec<f32> = read_bf16_vec(&st, &format!("{mpfx}.attention.decay.A_log"), &[cfg.gdp_v_heads])?
                    .into_iter()
                    .map(|v| v.to_f32())
                    .collect();
                let dt_bias: Vec<f32> = read_bf16_vec(&st, &format!("{mpfx}.attention.decay.dt_bias"), &[cfg.gdp_v_heads])?
                    .into_iter()
                    .map(|v| v.to_f32())
                    .collect();
                let o_norm_w: Vec<f32> = read_bf16_vec(&st, &format!("{mpfx}.attention.o_norm.weight"), &[cfg.gdp_o_dim()])?
                    .into_iter()
                    .map(|v| v.to_f32())
                    .collect();

                let conv_1d = |inp: &[bf16], w: &[bf16], ch: usize| -> Vec<f32> {
                    let kw = cfg.gdp_conv_kernel;
                    let mut y = vec![0.0f32; n_tok * ch];
                    for t in 0..n_tok {
                        for c in 0..ch {
                            let mut acc = 0.0f32;
                            for k in 0..kw {
                                let src_t = (t + k) as isize - (kw as isize - 1);
                                if src_t >= 0 {
                                    acc += inp[(src_t as usize) * ch + c].to_f32() * w[c * kw + k].to_f32();
                                }
                            }
                            y[t * ch + c] = bf16::from_f32(cpu_silu(acc)).to_f32();
                        }
                    }
                    y
                };

                let q_c = conv_1d(&q_raw, &qc_w, cfg.gdp_q_dim());
                let k_c = conv_1d(&k_raw, &kc_w, cfg.gdp_k_dim());
                let v_c = conv_1d(&v_raw, &vc_w, cfg.gdp_v_dim());

                let mut state = vec![0.0f32; cfg.gdp_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim];
                let mut o_all = vec![bf16::ZERO; n_tok * cfg.gdp_o_dim()];
                for t in 0..n_tok {
                    let dec_t: Vec<f32> = dec_raw[t * cfg.gdp_v_heads..(t + 1) * cfg.gdp_v_heads]
                        .iter()
                        .map(|v| v.to_f32())
                        .collect();
                    let beta_t: Vec<f32> = beta_raw
                        [t * cfg.gdp_v_heads * cfg.gdp_num_householder..(t + 1) * cfg.gdp_v_heads * cfg.gdp_num_householder]
                        .iter()
                        .map(|v| v.to_f32())
                        .collect();
                    let gate_t: Vec<f32> = gate_raw[t * cfg.gdp_o_dim()..(t + 1) * cfg.gdp_o_dim()]
                        .iter()
                        .map(|v| v.to_f32())
                        .collect();
                    let ot = cpu_gdp_h3_step_and_gated_norm(
                        &mut state,
                        &q_c[t * cfg.gdp_q_dim()..(t + 1) * cfg.gdp_q_dim()],
                        &k_c[t * cfg.gdp_k_dim()..(t + 1) * cfg.gdp_k_dim()],
                        &v_c[t * cfg.gdp_v_dim()..(t + 1) * cfg.gdp_v_dim()],
                        &dec_t,
                        &beta_t,
                        &a_log,
                        &dt_bias,
                        &gate_t,
                        &o_norm_w,
                        cfg.norm_eps,
                        cfg.gdp_v_heads,
                        cfg.gdp_num_householder,
                        cfg.gdp_qk_head_dim,
                        cfg.gdp_v_head_dim,
                    );
                    for d in 0..cfg.gdp_o_dim() {
                        o_all[t * cfg.gdp_o_dim() + d] = bf16::from_f32(ot[d]);
                    }
                }
                cpu_linear_maybe_mxfp8(&st, &format!("{mpfx}.attention.wo"), &o_all, cfg.dim, cfg.gdp_o_dim())?
            }
            NemoMixerKind::Dsa { .. } => cpu_run_dsa_layer(&st, &mpfx, &cfg, &x_mixer, cfg.dsa_topk, cfg.dsa_fp8_kv_cache)?,
        };

        if let Some(flid) = blk.consolidated_ffn_layer_id() {
            let fpfx = format!("layers.{flid}");
            let ffn_rd = read_bf16_vec(&st, &format!("{fpfx}.ffn_connection.reader.read_logit"), &[cfg.num_residuals])?;
            let ffn_wr = read_bf16_vec(&st, &format!("{fpfx}.ffn_connection.writer.write_logit"), &[cfg.num_residuals])?;
            let ffn_rt = read_bf16_vec(
                &st,
                &format!("{fpfx}.ffn_connection.writer.discount.retention_logit"),
                &[cfg.num_residuals],
            )?;
            let ffn_nw = read_bf16_vec(&st, &format!("{fpfx}.ffn_norm.weight"), &[cfg.dim])?;

            let x_ffn = cpu_wide_write_read_rmsnorm(
                &mut streams,
                Some(&mixer_out),
                None,
                Some(&attn_wr),
                Some(&attn_rt),
                cfg.max_forget,
                &ffn_rd,
                &ffn_nw,
                cfg.norm_eps,
                n_tok,
                cfg.dim,
            );
            match blk.ffn {
                NemoFfnKind::Dense => {
                    let h1 = cpu_linear_maybe_mxfp8(&st, &format!("{fpfx}.ffn.ffn.w1"), &x_ffn, cfg.hidden_dim, cfg.dim)?;
                    let h1_act: Vec<bf16> = h1
                        .iter()
                        .map(|v| bf16::from_f32(cpu_clamped_relu2(v.to_f32(), cfg.clamp_scale)))
                        .collect();
                    let ffn_out = cpu_linear_maybe_mxfp8(&st, &format!("{fpfx}.ffn.ffn.w2"), &h1_act, cfg.dim, cfg.hidden_dim)?;
                    let _ = cpu_wide_write_read_rmsnorm(
                        &mut streams,
                        Some(&ffn_out),
                        None,
                        Some(&ffn_wr),
                        Some(&ffn_rt),
                        cfg.max_forget,
                        &ffn_rd,
                        &ffn_nw,
                        cfg.norm_eps,
                        n_tok,
                        cfg.dim,
                    );
                }
                NemoFfnKind::LatentMoE => {
                    let routed_in = shortcut_in.as_deref().unwrap_or(&x_ffn);
                    let (routed_out, shared_out) = cpu_run_latent_moe(&st, &fpfx, &cfg, routed_in, &x_ffn)?;
                    let _ = cpu_wide_write_read_rmsnorm(
                        &mut streams,
                        Some(&routed_out),
                        Some(&shared_out),
                        Some(&ffn_wr),
                        Some(&ffn_rt),
                        cfg.max_forget,
                        &ffn_rd,
                        &ffn_nw,
                        cfg.norm_eps,
                        n_tok,
                        cfg.dim,
                    );
                }
                NemoFfnKind::None => unreachable!(),
            }
        } else {
            let _ = cpu_wide_write_read_rmsnorm(
                &mut streams,
                Some(&mixer_out),
                None,
                Some(&attn_wr),
                Some(&attn_rt),
                cfg.max_forget,
                &attn_rd,
                &attn_nw,
                cfg.norm_eps,
                n_tok,
                cfg.dim,
            );
        }
    }

    let final_rd = read_bf16_vec(&st, "wide_residual_readout.read_logit", &[cfg.num_residuals])?;
    let final_nw = read_bf16_vec(&st, "norm.weight", &[cfg.dim])?;
    let final_h = cpu_wide_write_read_rmsnorm(
        &mut streams,
        None,
        None,
        None,
        None,
        cfg.max_forget,
        &final_rd,
        &final_nw,
        cfg.norm_eps,
        n_tok,
        cfg.dim,
    );
    let last_h = final_h[(n_tok - 1) * cfg.dim..n_tok * cfg.dim].to_vec();
    let out_w = st.get("output.weight", Dtype::Bf16, &[cfg.vocab_size, cfg.dim])?;
    let mut logits = vec![0.0f32; cfg.vocab_size];
    for v in 0..cfg.vocab_size {
        let mut acc = 0.0f32;
        let off = v * cfg.dim * 2;
        for c in 0..cfg.dim {
            let w = bf16::from_le_bytes([out_w[off + 2 * c], out_w[off + 2 * c + 1]]).to_f32();
            acc += w * last_h[c].to_f32();
        }
        logits[v] = acc;
    }
    Ok((logits, last_h))
}

pub fn cpu_nemochonk_forward_logits(dir: &Path, tokens: &[u32]) -> Result<Vec<f32>> {
    Ok(cpu_nemochonk_forward_full(dir, tokens)?.0)
}

/// Write a compact (< 1.5 MiB), complete Mistral consolidated `NemoChonk` checkpoint
/// (`params.json`, `tekken.json`, `consolidated.safetensors.index.json`,
/// `consolidated-00001-of-00001.safetensors`) whose inner dimensions (`64`, `128`, `256`)
/// exercise the exact production `MXFP8`, `MXFP4`, `GDP`, `DSA`, and depth-3 `MTP` paths.
pub fn write_toy_nemochonk_checkpoint_with_params(dir: &Path, params_json: &str) -> Result<NemoChonkConfig> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("params.json"), params_json)?;
    let cfg = NemoChonkConfig::from_params_json_str(params_json)?;
    write_toy_nemochonk_checkpoint_rest(dir, params_json, cfg)
}

/// Existing 128-hidden / 2-head / 2-GDP-head toy checkpoint (TP=1 regression fixture).
pub fn write_toy_nemochonk_checkpoint(dir: &Path) -> Result<NemoChonkConfig> {
    write_toy_nemochonk_checkpoint_with_params(dir, r#"{
      "dim": 128,
      "n_layers": 7,
      "head_dim": 256,
      "hidden_dim": 128,
      "n_heads": 2,
      "n_kv_heads": 1,
      "rope_theta": 10000.0,
      "norm_eps": 1e-05,
      "vocab_size": 1280,
      "tied_embeddings": false,
      "max_position_embeddings": 4096,
      "nope": "nope",
      "dsa": {
        "topk": 8,
        "n_heads": 4,
        "head_dim": 128,
        "norm_eps": 1e-06,
        "fp8_indexer": true,
        "fp8_kv_cache": true
      },
      "moe": {
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "routed_scale": 3.16,
        "expert_hidden_dim": 128,
        "num_shared_experts": 1,
        "expert_latent_dim": 128,
        "expert_latent_rms_norm": true,
        "shortcut_moe_pos1": true,
        "use_load_balancing_bias": true
      },
      "mtp": {
        "n_layers": 1,
        "depth": 3,
        "norm_strategy": "megatron",
        "is_moe": true,
        "shortcut_moe": true,
        "dsa": {
          "topk": 8,
          "n_heads": 4,
          "head_dim": 128,
          "norm_eps": 1e-06,
          "fp8_indexer": true,
          "fp8_kv_cache": false
        }
      },
      "hybrid_layer_pattern": "M-M*EME",
      "ffn_type": "squared_relu",
      "squared_relu_tanh_clamp_scale": 16.0,
      "gdp": {
        "n_qk_heads": 2,
        "n_v_heads": 2,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "num_householder": 3
      },
      "residual": {
        "wide_residual": {
          "num_residuals": 3,
          "max_forget": 0.1
        }
      }
    }"#)
}

/// TP-friendly toy checkpoint: `dim=256`, `4` DSA query heads, `4` GDP heads and `256` MoE expert
/// hidden (`256/TP` remains 32-element aligned for TP=2 and TP=4).
pub fn write_toy_nemochonk_checkpoint_tp(dir: &Path) -> Result<NemoChonkConfig> {
    let mut json = r#"{
      "dim": 128,
      "n_layers": 7,
      "head_dim": 256,
      "hidden_dim": 128,
      "n_heads": 2,
      "n_kv_heads": 1,
      "rope_theta": 10000.0,
      "norm_eps": 1e-05,
      "vocab_size": 1280,
      "tied_embeddings": false,
      "max_position_embeddings": 4096,
      "nope": "nope",
      "dsa": {
        "topk": 8,
        "n_heads": 4,
        "head_dim": 128,
        "norm_eps": 1e-06,
        "fp8_indexer": true,
        "fp8_kv_cache": true
      },
      "moe": {
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "routed_scale": 3.16,
        "expert_hidden_dim": 128,
        "num_shared_experts": 1,
        "expert_latent_dim": 128,
        "expert_latent_rms_norm": true,
        "shortcut_moe_pos1": true,
        "use_load_balancing_bias": true
      },
      "mtp": {
        "n_layers": 1,
        "depth": 3,
        "norm_strategy": "megatron",
        "is_moe": true,
        "shortcut_moe": true,
        "dsa": {
          "topk": 8,
          "n_heads": 4,
          "head_dim": 128,
          "norm_eps": 1e-06,
          "fp8_indexer": true,
          "fp8_kv_cache": false
        }
      },
      "hybrid_layer_pattern": "M-M*EME",
      "ffn_type": "squared_relu",
      "squared_relu_tanh_clamp_scale": 16.0,
      "gdp": {
        "n_qk_heads": 2,
        "n_v_heads": 2,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "num_householder": 3
      },
      "residual": {
        "wide_residual": {
          "num_residuals": 3,
          "max_forget": 0.1
        }
      }
    }"#.to_string();
    for (old, new) in [
        ("\"dim\": 128,", "\"dim\": 256,"),
        ("\"hidden_dim\": 128,", "\"hidden_dim\": 256,"),
        ("\"n_heads\": 2,", "\"n_heads\": 4,"),
        ("\"n_qk_heads\": 2,", "\"n_qk_heads\": 4,"),
        ("\"n_v_heads\": 2,", "\"n_v_heads\": 4,"),
        ("\"expert_hidden_dim\": 128,", "\"expert_hidden_dim\": 256,"),
    ] {
        assert!(json.contains(old), "toy params missing {old}");
        json = json.replace(old, new);
    }
    write_toy_nemochonk_checkpoint_with_params(dir, &json)
}

fn write_toy_nemochonk_checkpoint_rest(
    dir: &Path,
    _params_json: &str,
    cfg: NemoChonkConfig,
) -> Result<NemoChonkConfig> {

    // Byte-complete Tekken v15 tokenizer (`1000` special slots + `256` single-byte BPE ranks + `24` pad = `1280` vocab)
    let mut vocab = Vec::with_capacity(280);
    let b64_1 = |byte_ch: u8| -> String {
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        format!(
            "{}{}==",
            A[(byte_ch >> 2) as usize] as char,
            A[((byte_ch & 3) << 4) as usize] as char
        )
    };
    for r in 0..=255u8 {
        vocab.push(serde_json::json!({
            "rank": r as usize,
            "token_bytes": b64_1(r),
            "token_str": serde_json::Value::Null,
        }));
    }
    let specials = serde_json::json!([
        {"rank": 0, "token_str": "<unk>", "is_control": true},
        {"rank": 1, "token_str": "<s>", "is_control": true},
        {"rank": 2, "token_str": "</s>", "is_control": true},
        {"rank": 3, "token_str": "[INST]", "is_control": true},
        {"rank": 4, "token_str": "[/INST]", "is_control": true},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
        {"rank": 32, "token_str": "[ARGS]", "is_control": true},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": true},
        {"rank": 34, "token_str": "[THINK]", "is_control": true},
        {"rank": 35, "token_str": "[/THINK]", "is_control": true},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
    ]);
    let tekken = serde_json::json!({
        "config": {
            "pattern": "(?s:.)",
            "num_vocab_tokens": 256,
            "default_vocab_size": 1280,
            "default_num_special_tokens": 1000,
            "version": "v15"
        },
        "vocab": vocab,
        "special_tokens": specials
    });
    std::fs::write(dir.join("tekken.json"), serde_json::to_vec(&tekken)?)?;

    struct ToyBuilder {
        seed: u64,
        tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
    }
    impl ToyBuilder {
        fn next_f32(&mut self) -> f32 {
            self.seed = self
                .seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((self.seed >> 40) as i32) - (1 << 23);
            (u as f32) / ((1 << 23) as f32)
        }
        fn add_bf16(&mut self, name: String, shape: &[usize], scale: f32) {
            let n: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(n * 2);
            for _ in 0..n {
                bytes.extend_from_slice(&bf16::from_f32(self.next_f32() * scale).to_le_bytes());
            }
            self.tensors.insert(name, ("BF16", shape.to_vec(), bytes));
        }
        fn add_ones_bf16(&mut self, name: String, d: usize) {
            let mut bytes = Vec::with_capacity(d * 2);
            let one = bf16::from_f32(1.0).to_le_bytes();
            for _ in 0..d {
                bytes.extend_from_slice(&one);
            }
            self.tensors.insert(name, ("BF16", vec![d], bytes));
        }
        fn add_zeros_bf16(&mut self, name: String, d: usize) {
            self.tensors.insert(name, ("BF16", vec![d], vec![0u8; d * 2]));
        }
        fn add_qscaled_bf16(&mut self, pfx: &str, rows: usize, cols: usize) {
            let k32 = cols / 32;
            let mut w_bytes = Vec::with_capacity(rows * cols * 2);
            for _ in 0..(rows * cols) {
                let v = ((self.next_f32() * 16.0).round()) * 0.03125;
                w_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            let mut s_bytes = Vec::with_capacity(rows * k32 * 4);
            let s = 0.03125f32.to_le_bytes();
            for _ in 0..(rows * k32) {
                s_bytes.extend_from_slice(&s);
            }
            self.tensors
                .insert(format!("{pfx}.weight"), ("BF16", vec![rows, cols], w_bytes));
            self.tensors
                .insert(format!("{pfx}.qscale_weight"), ("F32", vec![rows, k32], s_bytes));
        }
        fn add_conn(&mut self, pfx: &str, n_res: usize) {
            self.add_bf16(format!("{pfx}.reader.read_logit"), &[n_res], 0.2);
            self.add_bf16(format!("{pfx}.writer.write_logit"), &[n_res], 0.2);
            self.add_bf16(format!("{pfx}.writer.discount.retention_logit"), &[n_res], 0.2);
        }
        fn add_dsa(&mut self, pfx: &str, cfg: &NemoChonkConfig) {
            self.add_qscaled_bf16(&format!("{pfx}.attention.wq"), cfg.n_heads * cfg.head_dim, cfg.dim);
            self.add_qscaled_bf16(&format!("{pfx}.attention.wk"), cfg.n_kv_heads * cfg.head_dim, cfg.dim);
            self.add_qscaled_bf16(&format!("{pfx}.attention.wv"), cfg.n_kv_heads * cfg.head_dim, cfg.dim);
            self.add_qscaled_bf16(&format!("{pfx}.attention.wo"), cfg.dim, cfg.n_heads * cfg.head_dim);
            self.add_ones_bf16(format!("{pfx}.attention.indexer.q_input_norm.weight"), cfg.dim);
            self.add_zeros_bf16(format!("{pfx}.attention.indexer.q_input_norm.bias"), cfg.dim);
            self.add_qscaled_bf16(
                &format!("{pfx}.attention.indexer.wq_b"),
                cfg.dsa_n_heads * cfg.dsa_head_dim,
                cfg.dim,
            );
            self.add_bf16(
                format!("{pfx}.attention.indexer.wk.weight"),
                &[cfg.dsa_head_dim, cfg.dim],
                0.2,
            );
            self.add_ones_bf16(format!("{pfx}.attention.indexer.k_norm.weight"), cfg.dsa_head_dim);
            self.add_zeros_bf16(format!("{pfx}.attention.indexer.k_norm.bias"), cfg.dsa_head_dim);
            self.add_bf16(
                format!("{pfx}.attention.indexer.weights_proj.weight"),
                &[cfg.dsa_n_heads, cfg.dim],
                0.2,
            );
        }
        fn add_moe(&mut self, pfx: &str, cfg: &NemoChonkConfig, with_wide_reader: bool) {
            self.add_bf16(format!("{pfx}.gate.weight"), &[cfg.moe_num_experts, cfg.dim], 0.3);
            let mut rb = Vec::with_capacity(cfg.moe_num_experts * 4);
            for e in 0..cfg.moe_num_experts {
                rb.extend_from_slice(&((e as f32) * 0.01).to_le_bytes());
            }
            self.tensors
                .insert(format!("{pfx}.router_biases"), ("F32", vec![cfg.moe_num_experts], rb));
            self.add_bf16(
                format!("{pfx}.routed_expert_down_proj.weight"),
                &[cfg.moe_latent_dim, cfg.dim],
                0.2,
            );
            self.add_ones_bf16(format!("{pfx}.routed_expert_norm.weight"), cfg.moe_latent_dim);
            self.add_bf16(
                format!("{pfx}.routed_expert_up_proj.weight"),
                &[cfg.dim, cfg.moe_latent_dim],
                0.2,
            );
            self.add_ones_bf16(format!("{pfx}.shortcut_moe_pre_norm.weight"), cfg.dim);
            if with_wide_reader {
                self.add_bf16(format!("{pfx}.shortcut_moe_reader.read_logit"), &[cfg.num_residuals], 0.2);
            }
            self.add_qscaled_bf16(&format!("{pfx}.shared_experts.w1"), cfg.moe_expert_hidden_dim, cfg.dim);
            self.add_qscaled_bf16(&format!("{pfx}.shared_experts.w2"), cfg.dim, cfg.moe_expert_hidden_dim);
            for e in 0..cfg.moe_num_experts {
                let mut w1 = vec![0u8; cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 2)];
                for b in &mut w1 {
                    let lo = ((self.next_f32().abs() * 7.0) as u8) & 0x07;
                    let hi = (((self.next_f32().abs() * 7.0) as u8) & 0x07) | 0x08;
                    *b = lo | (hi << 4);
                }
                let w1s = vec![123u8; cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 32)];
                let mut w2 = vec![0u8; cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 2)];
                for b in &mut w2 {
                    let lo = ((self.next_f32().abs() * 7.0) as u8) & 0x07;
                    let hi = ((self.next_f32().abs() * 7.0) as u8) & 0x07;
                    *b = lo | (hi << 4);
                }
                let w2s = vec![123u8; cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 32)];
                self.tensors.insert(
                    format!("{pfx}.experts.{e}.w1.weight"),
                    ("U8", vec![cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 2], w1),
                );
                self.tensors.insert(
                    format!("{pfx}.experts.{e}.w1.weight_scale"),
                    ("U8", vec![cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 32], w1s),
                );
                self.tensors.insert(
                    format!("{pfx}.experts.{e}.w2.weight"),
                    ("U8", vec![cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 2], w2),
                );
                self.tensors.insert(
                    format!("{pfx}.experts.{e}.w2.weight_scale"),
                    ("U8", vec![cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 32], w2s),
                );
            }
        }
    }

    let mut tb = ToyBuilder {
        seed: 0x9E37_79B9_7F4A_7C15,
        tensors: BTreeMap::new(),
    };
    tb.add_bf16("tok_embeddings.weight".into(), &[cfg.vocab_size, cfg.dim], 0.25);
    tb.add_bf16("output.weight".into(), &[cfg.vocab_size, cfg.dim], 0.25);
    tb.add_ones_bf16("norm.weight".into(), cfg.dim);
    tb.add_bf16("wide_residual_readout.read_logit".into(), &[cfg.num_residuals], 0.2);

    for blk in &cfg.blocks {
        let mpfx = format!("layers.{}", blk.mixer_sublayer);
        tb.add_ones_bf16(format!("{mpfx}.attention_norm.weight"), cfg.dim);
        tb.add_conn(&format!("{mpfx}.attention_connection"), cfg.num_residuals);
        match blk.mixer {
            NemoMixerKind::Gdp => {
                tb.add_bf16(format!("{mpfx}.attention.wq.weight"), &[cfg.gdp_q_dim(), cfg.dim], 0.15);
                tb.add_bf16(format!("{mpfx}.attention.wk.weight"), &[cfg.gdp_k_dim(), cfg.dim], 0.15);
                tb.add_bf16(format!("{mpfx}.attention.wv.weight"), &[cfg.gdp_v_dim(), cfg.dim], 0.15);
                tb.add_bf16(format!("{mpfx}.attention.wo_gate.weight"), &[cfg.gdp_o_dim(), cfg.dim], 0.15);
                tb.add_bf16(format!("{mpfx}.attention.w_decay.weight"), &[cfg.gdp_v_heads, cfg.dim], 0.15);
                tb.add_bf16(
                    format!("{mpfx}.attention.w_beta.weight"),
                    &[cfg.gdp_v_heads * cfg.gdp_num_householder, cfg.dim],
                    0.15,
                );
                tb.add_bf16(
                    format!("{mpfx}.attention.q_conv1d.weight"),
                    &[cfg.gdp_q_dim(), cfg.gdp_conv_kernel],
                    0.2,
                );
                tb.add_bf16(
                    format!("{mpfx}.attention.k_conv1d.weight"),
                    &[cfg.gdp_k_dim(), cfg.gdp_conv_kernel],
                    0.2,
                );
                tb.add_bf16(
                    format!("{mpfx}.attention.v_conv1d.weight"),
                    &[cfg.gdp_v_dim(), cfg.gdp_conv_kernel],
                    0.2,
                );
                tb.add_bf16(format!("{mpfx}.attention.decay.A_log"), &[cfg.gdp_v_heads], 0.1);
                tb.add_bf16(format!("{mpfx}.attention.decay.dt_bias"), &[cfg.gdp_v_heads], 0.1);
                tb.add_ones_bf16(format!("{mpfx}.attention.o_norm.weight"), cfg.gdp_o_dim());
                tb.add_bf16(format!("{mpfx}.attention.wo.weight"), &[cfg.dim, cfg.gdp_o_dim()], 0.15);
            }
            NemoMixerKind::Dsa { .. } => tb.add_dsa(&mpfx, &cfg),
        }

        if let Some(flid) = blk.consolidated_ffn_layer_id() {
            let fpfx = format!("layers.{flid}");
            tb.add_ones_bf16(format!("{fpfx}.ffn_norm.weight"), cfg.dim);
            tb.add_conn(&format!("{fpfx}.ffn_connection"), cfg.num_residuals);
            match blk.ffn {
                NemoFfnKind::Dense => {
                    tb.add_qscaled_bf16(&format!("{fpfx}.ffn.ffn.w1"), cfg.hidden_dim, cfg.dim);
                    tb.add_qscaled_bf16(&format!("{fpfx}.ffn.ffn.w2"), cfg.dim, cfg.hidden_dim);
                }
                NemoFfnKind::LatentMoE => tb.add_moe(&fpfx, &cfg, true),
                NemoFfnKind::None => {}
            }
        }
    }

    tb.add_ones_bf16("mtp_norm.weight".into(), cfg.dim);
    tb.add_ones_bf16("mtp_norm_e.weight".into(), cfg.dim);
    tb.add_ones_bf16("mtp_norm_h.weight".into(), cfg.dim);
    tb.add_qscaled_bf16("mtp_linear", cfg.dim, cfg.dim * 2);
    tb.add_ones_bf16("mtp_layers.0.attention_norm.weight".into(), cfg.dim);
    tb.add_ones_bf16("mtp_layers.0.ffn_norm.weight".into(), cfg.dim);
    tb.add_dsa("mtp_layers.0", &cfg);
    tb.add_moe("mtp_layers.0", &cfg, false);
    tb.add_bf16("vision_encoder.dummy.weight".into(), &[8, 8], 0.1);

    let tensors = tb.tensors;

    let shard_name = "consolidated-00001-of-00001.safetensors";
    let refs: Vec<(&str, &str, &[usize], &[u8])> = tensors
        .iter()
        .map(|(k, (dt, sh, b))| (k.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    write_safetensors(&dir.join(shard_name), &refs)?;

    let mut weight_map = serde_json::Map::new();
    for k in tensors.keys() {
        weight_map.insert(k.clone(), serde_json::Value::String(shard_name.to_string()));
    }
    let idx_json = serde_json::json!({
        "metadata": { "total_size": tensors.values().map(|(_, _, b)| b.len()).sum::<usize>() },
        "weight_map": weight_map,
    });
    std::fs::write(
        dir.join("consolidated.safetensors.index.json"),
        serde_json::to_vec_pretty(&idx_json)?,
    )?;

    Ok(cfg)
}

/// Auto-discover an external `mtp-*.gguf` draft head next to `<model.gguf>` or under `./mtp/` / `./MTP/`.
pub fn discover_nemochonk_mtp_gguf(model_path: &Path) -> Option<std::path::PathBuf> {
    let dir = model_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut candidates = Vec::new();
    for sub in [dir.to_path_buf(), dir.join("mtp"), dir.join("MTP")] {
        let Ok(rd) = std::fs::read_dir(&sub) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p == model_path || !p.is_file() {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let low = fname.to_ascii_lowercase();
            if low.ends_with(".gguf") && (low.starts_with("mtp-") || low.contains("-mtp-") || low.contains("_mtp")) {
                candidates.push(p);
            }
        }
    }
    candidates.sort();
    candidates.into_iter().next()
}

fn gguf_dequant_f32(g: &gguf::Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ty = t.ty.with_context(|| format!("unknown ggml type on {name}"))?;
    let canon = quant::Canonical::from_ggml(ty)
        .with_context(|| format!("unsupported ggml type {:?} on {name}", ty))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let mut out = vec![0.0f32; ne];
    quant::dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn gguf_linear_bf16(g: &gguf::Gguf, name: &str, x: &[bf16], out_dim: usize, in_dim: usize) -> Result<Vec<bf16>> {
    let w = gguf_dequant_f32(g, name)?;
    ensure!(
        w.len() == out_dim * in_dim,
        "GGUF linear {name} len {} != {} * {}",
        w.len(),
        out_dim,
        in_dim
    );
    let n_tok = x.len() / in_dim;
    let mut out = vec![bf16::ZERO; n_tok * out_dim];
    for t in 0..n_tok {
        let xr = &x[t * in_dim..(t + 1) * in_dim];
        for r in 0..out_dim {
            let mut acc = 0.0f32;
            let wr = &w[r * in_dim..(r + 1) * in_dim];
            for c in 0..in_dim {
                acc += wr[c] * xr[c].to_f32();
            }
            out[t * out_dim + r] = bf16::from_f32(acc);
        }
    }
    Ok(out)
}

fn cpu_hc_read_rmsnorm_gguf(
    streams: &[bf16],
    read_fac: &[f32],
    norm_w: &[bf16],
    eps: f32,
    num_tokens: usize,
    dim: usize,
) -> Vec<bf16> {
    let n_streams = read_fac.len();
    let mut mixed = vec![bf16::ZERO; num_tokens * dim];
    for t in 0..num_tokens {
        for c in 0..dim {
            let mut acc = 0.0f32;
            for s in 0..n_streams {
                acc += read_fac[s] * streams[(t * n_streams + s) * dim + c].to_f32();
            }
            mixed[t * dim + c] = bf16::from_f32(acc);
        }
    }
    cpu_rmsnorm_bf16(&mixed, norm_w, eps)
}

fn cpu_hc_write_gguf(
    streams: &mut [bf16],
    mix_3x3: &[f32],
    write_fac: &[f32],
    update: &[bf16],
    extra_update: Option<&[bf16]>,
    num_tokens: usize,
    dim: usize,
) {
    let n_streams = write_fac.len();
    for t in 0..num_tokens {
        for c in 0..dim {
            let mut u = update[t * dim + c].to_f32();
            if let Some(ex) = extra_update {
                u = bf16::from_f32(u + ex[t * dim + c].to_f32()).to_f32();
            }
            let mut old_s = [0.0f32; 4];
            for s in 0..n_streams {
                old_s[s] = streams[(t * n_streams + s) * dim + c].to_f32();
            }
            for s in 0..n_streams {
                let mut mixed = 0.0f32;
                for k in 0..n_streams {
                    mixed += mix_3x3[s * n_streams + k] * old_s[k];
                }
                streams[(t * n_streams + s) * dim + c] = bf16::from_f32(mixed + write_fac[s] * u);
            }
        }
    }
}

/// Deterministic CPU reference forward pass on a `general.architecture == "nemochonk"` GGUF checkpoint.
pub fn cpu_nemochonk_gguf_forward_full(g: &gguf::Gguf, tokens: &[u32]) -> Result<(Vec<f32>, Vec<bf16>)> {
    ensure!(!tokens.is_empty(), "tokens must be non-empty");
    let cfg = NemoChonkConfig::from_gguf(g)?;
    let n_tok = tokens.len();
    let emb_all = gguf_dequant_f32(g, "token_embd.weight")?;
    let mut streams = vec![bf16::ZERO; n_tok * cfg.num_residuals * cfg.dim];
    for (t, &tid) in tokens.iter().enumerate() {
        let ti = tid as usize;
        ensure!(ti < cfg.vocab_size, "token id {ti} >= vocab_size {}", cfg.vocab_size);
        let row = &emb_all[ti * cfg.dim..(ti + 1) * cfg.dim];
        for c in 0..cfg.dim {
            let v = bf16::from_f32(row[c]);
            for s in 0..cfg.num_residuals {
                streams[(t * cfg.num_residuals + s) * cfg.dim + c] = v;
            }
        }
    }

    let f32_to_bf16_vec = |v: Vec<f32>| -> Vec<bf16> { v.into_iter().map(bf16::from_f32).collect() };

    for blk in &cfg.blocks {
        let il = blk.block_idx;
        let pfx = format!("blk.{il}");
        let attn_rd = gguf_dequant_f32(g, &format!("{pfx}.hc_attn_read.weight"))?;
        let attn_wr = gguf_dequant_f32(g, &format!("{pfx}.hc_attn_write.weight"))?;
        let attn_mx = gguf_dequant_f32(g, &format!("{pfx}.hc_attn_mix.weight"))?;
        let attn_nw = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.attn_norm.weight"))?);

        let shortcut_in = if blk.ffn == NemoFfnKind::LatentMoE && cfg.moe_shortcut {
            let sc_rd = gguf_dequant_f32(g, &format!("{pfx}.hc_moe_read.weight"))?;
            let sc_nw = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.ffn_pre_exp_norm.weight"))?);
            Some(cpu_hc_read_rmsnorm_gguf(&streams, &sc_rd, &sc_nw, cfg.norm_eps, n_tok, cfg.dim))
        } else {
            None
        };

        let x_mixer = cpu_hc_read_rmsnorm_gguf(&streams, &attn_rd, &attn_nw, cfg.norm_eps, n_tok, cfg.dim);

        let mixer_out = match blk.mixer {
            NemoMixerKind::Gdp => {
                let q_raw = gguf_linear_bf16(g, &format!("{pfx}.attn_q.weight"), &x_mixer, cfg.gdp_q_dim(), cfg.dim)?;
                let k_raw = gguf_linear_bf16(g, &format!("{pfx}.attn_k.weight"), &x_mixer, cfg.gdp_k_dim(), cfg.dim)?;
                let v_raw = gguf_linear_bf16(g, &format!("{pfx}.attn_v.weight"), &x_mixer, cfg.gdp_v_dim(), cfg.dim)?;
                let gate_raw = gguf_linear_bf16(g, &format!("{pfx}.attn_gate.weight"), &x_mixer, cfg.gdp_o_dim(), cfg.dim)?;
                let dec_raw = gguf_linear_bf16(g, &format!("{pfx}.ssm_alpha.weight"), &x_mixer, cfg.gdp_v_heads, cfg.dim)?;
                let beta_raw = gguf_linear_bf16(
                    g,
                    &format!("{pfx}.ssm_beta.weight"),
                    &x_mixer,
                    cfg.gdp_v_heads * cfg.gdp_num_householder,
                    cfg.dim,
                )?;
                let conv_w = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.ssm_conv1d.weight"))?);
                let ssm_a = gguf_dequant_f32(g, &format!("{pfx}.ssm_a.weight"))?;
                let dt_bias = gguf_dequant_f32(g, &format!("{pfx}.ssm_dt.bias"))?;
                let o_norm_w = gguf_dequant_f32(g, &format!("{pfx}.ssm_norm.weight"))?;

                let q_d = cfg.gdp_q_dim();
                let k_d = cfg.gdp_k_dim();
                let v_d = cfg.gdp_v_dim();
                let conv_1d = |inp: &[bf16], w: &[bf16], ch: usize| -> Vec<f32> {
                    let kw = cfg.gdp_conv_kernel;
                    let mut y = vec![0.0f32; n_tok * ch];
                    for t in 0..n_tok {
                        for c in 0..ch {
                            let mut acc = 0.0f32;
                            for k in 0..kw {
                                let src_t = (t + k) as isize - (kw as isize - 1);
                                if src_t >= 0 {
                                    acc += inp[(src_t as usize) * ch + c].to_f32() * w[c * kw + k].to_f32();
                                }
                            }
                            y[t * ch + c] = bf16::from_f32(cpu_silu(acc)).to_f32();
                        }
                    }
                    y
                };
                let q_c = conv_1d(&q_raw, &conv_w[..q_d * cfg.gdp_conv_kernel], q_d);
                let k_c_umaj = conv_1d(
                    &k_raw,
                    &conv_w[q_d * cfg.gdp_conv_kernel..(q_d + k_d) * cfg.gdp_conv_kernel],
                    k_d,
                );
                let v_c_umaj = conv_1d(
                    &v_raw,
                    &conv_w[(q_d + k_d) * cfg.gdp_conv_kernel..(q_d + k_d + v_d) * cfg.gdp_conv_kernel],
                    v_d,
                );

                // Reorder `[u=0..3, h=0..H, dim]` -> `[h=0..H, u=0..3, dim]` for `cpu_gdp_h3_step_and_gated_norm`.
                let h_cnt = cfg.gdp_v_heads;
                let u_cnt = cfg.gdp_num_householder;
                let kd = cfg.gdp_qk_head_dim;
                let vd = cfg.gdp_v_head_dim;
                let a_log_equiv: Vec<f32> = ssm_a.iter().map(|&a| (-a).max(1e-30).ln()).collect();

                let mut state = vec![0.0f32; h_cnt * vd * kd];
                let mut o_all = vec![bf16::ZERO; n_tok * cfg.gdp_o_dim()];
                for t in 0..n_tok {
                    let mut kt = vec![0.0f32; k_d];
                    let mut vt = vec![0.0f32; v_d];
                    let mut bt = vec![0.0f32; h_cnt * u_cnt];
                    for u in 0..u_cnt {
                        for h in 0..h_cnt {
                            let src_k = &k_c_umaj[t * k_d + (u * h_cnt + h) * kd..t * k_d + (u * h_cnt + h + 1) * kd];
                            kt[(h * u_cnt + u) * kd..(h * u_cnt + u + 1) * kd].copy_from_slice(src_k);
                            let src_v = &v_c_umaj[t * v_d + (u * h_cnt + h) * vd..t * v_d + (u * h_cnt + h + 1) * vd];
                            vt[(h * u_cnt + u) * vd..(h * u_cnt + u + 1) * vd].copy_from_slice(src_v);
                            bt[h * u_cnt + u] = beta_raw[t * h_cnt * u_cnt + u * h_cnt + h].to_f32();
                        }
                    }
                    let dec_t: Vec<f32> = dec_raw[t * h_cnt..(t + 1) * h_cnt].iter().map(|v| v.to_f32()).collect();
                    let gate_t: Vec<f32> = gate_raw[t * cfg.gdp_o_dim()..(t + 1) * cfg.gdp_o_dim()]
                        .iter()
                        .map(|v| v.to_f32())
                        .collect();
                    let ot = cpu_gdp_h3_step_and_gated_norm_scaled(
                        &mut state,
                        &q_c[t * q_d..(t + 1) * q_d],
                        &kt,
                        &vt,
                        &dec_t,
                        &bt,
                        &a_log_equiv,
                        &dt_bias,
                        &gate_t,
                        &o_norm_w,
                        cfg.norm_eps,
                        h_cnt,
                        u_cnt,
                        kd,
                        vd,
                        1.0,
                    );
                    for d in 0..cfg.gdp_o_dim() {
                        o_all[t * cfg.gdp_o_dim() + d] = bf16::from_f32(ot[d]);
                    }
                }
                gguf_linear_bf16(g, &format!("{pfx}.attn_output.weight"), &o_all, cfg.dim, cfg.gdp_o_dim())?
            }
            NemoMixerKind::Dsa { .. } => {
                let q_all = gguf_linear_bf16(g, &format!("{pfx}.attn_q.weight"), &x_mixer, cfg.n_heads * cfg.head_dim, cfg.dim)?;
                let k_all = gguf_linear_bf16(g, &format!("{pfx}.attn_k.weight"), &x_mixer, cfg.n_kv_heads * cfg.head_dim, cfg.dim)?;
                let v_all = gguf_linear_bf16(g, &format!("{pfx}.attn_v.weight"), &x_mixer, cfg.n_kv_heads * cfg.head_dim, cfg.dim)?;
                let qi_w = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.indexer.q_norm.weight"))?);
                let qi_b = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.indexer.q_norm.bias"))?);
                let q_in = cpu_layernorm_bf16(&x_mixer, &qi_w, &qi_b, cfg.dsa_norm_eps);
                let iq_all = gguf_linear_bf16(
                    g,
                    &format!("{pfx}.indexer.attn_q_b.weight"),
                    &q_in,
                    cfg.dsa_n_heads * cfg.dsa_head_dim,
                    cfg.dim,
                )?;
                let ik_raw = gguf_linear_bf16(g, &format!("{pfx}.indexer.attn_k.weight"), &x_mixer, cfg.dsa_head_dim, cfg.dim)?;
                let kn_w = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.indexer.k_norm.weight"))?);
                let kn_b = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.indexer.k_norm.bias"))?);
                let ik_norm = cpu_layernorm_bf16(&ik_raw, &kn_w, &kn_b, cfg.dsa_norm_eps);
                let iw_all = gguf_linear_bf16(g, &format!("{pfx}.indexer.proj.weight"), &x_mixer, cfg.dsa_n_heads, cfg.dim)?;

                let mut idx_cache: Vec<Vec<u8>> = Vec::with_capacity(n_tok);
                let mut kv_deq_k: Vec<Vec<f32>> = Vec::with_capacity(n_tok);
                let mut kv_deq_v: Vec<Vec<f32>> = Vec::with_capacity(n_tok);
                for t in 0..n_tok {
                    let ik_f32: Vec<f32> = ik_norm[t * cfg.dsa_head_dim..(t + 1) * cfg.dsa_head_dim]
                        .iter()
                        .map(|x| x.to_f32())
                        .collect();
                    idx_cache.push(cpu_pack_dsa_indexer_key_row(&ik_f32));
                    let kf: Vec<f32> = k_all[t * cfg.head_dim..(t + 1) * cfg.head_dim].iter().map(|x| x.to_f32()).collect();
                    let vf: Vec<f32> = v_all[t * cfg.head_dim..(t + 1) * cfg.head_dim].iter().map(|x| x.to_f32()).collect();
                    if cfg.dsa_fp8_kv_cache {
                        let row = cpu_pack_dsa_mqa_kv_row(&kf, &vf);
                        let groups = cfg.head_dim / 128;
                        let mut dk = vec![0.0f32; cfg.head_dim];
                        let mut dv = vec![0.0f32; cfg.head_dim];
                        for gr in 0..groups {
                            let sk_off = 2 * cfg.head_dim + gr * 4;
                            let sv_off = 2 * cfg.head_dim + (groups + gr) * 4;
                            let sk = f32::from_le_bytes(row[sk_off..sk_off + 4].try_into().unwrap());
                            let sv = f32::from_le_bytes(row[sv_off..sv_off + 4].try_into().unwrap());
                            for i in 0..128 {
                                dk[gr * 128 + i] = e4m3_to_f32(row[gr * 128 + i]) * sk;
                                dv[gr * 128 + i] = e4m3_to_f32(row[cfg.head_dim + gr * 128 + i]) * sv;
                            }
                        }
                        kv_deq_k.push(dk);
                        kv_deq_v.push(dv);
                    } else {
                        kv_deq_k.push(kf);
                        kv_deq_v.push(vf);
                    }
                }
                let weights_scale = ((cfg.dsa_head_dim * cfg.dsa_n_heads) as f32).sqrt().recip();
                let sm_scale = (cfg.head_dim as f32).sqrt().recip();
                let mut attn_concat = vec![bf16::ZERO; n_tok * cfg.n_heads * cfg.head_dim];
                for t in 0..n_tok {
                    let mut q_fp8 = vec![0.0f32; cfg.dsa_n_heads * cfg.dsa_head_dim];
                    let mut w_scaled = vec![0.0f32; cfg.dsa_n_heads];
                    for h in 0..cfg.dsa_n_heads {
                        let qh = &iq_all[(t * cfg.dsa_n_heads + h) * cfg.dsa_head_dim..(t * cfg.dsa_n_heads + h + 1) * cfg.dsa_head_dim];
                        let amax = qh.iter().fold(0.0f32, |m, v| m.max(v.to_f32().abs()));
                        let (qs, qinv, _) = upward_pow2_scale_f32(amax, 1e-10, 448.0);
                        for i in 0..cfg.dsa_head_dim {
                            q_fp8[h * cfg.dsa_head_dim + i] =
                                e4m3_to_f32(f32_to_e4m3_rtne((qh[i].to_f32() * qinv).clamp(-448.0, 448.0)));
                        }
                        w_scaled[h] = iw_all[t * cfg.dsa_n_heads + h].to_f32() * qs * weights_scale;
                    }
                    let mut scored: Vec<(usize, f32)> = (0..=t)
                        .map(|s| {
                            let krow = &idx_cache[s];
                            let ks = f32::from_le_bytes(krow[cfg.dsa_head_dim..cfg.dsa_head_dim + 4].try_into().unwrap());
                            let mut sum_h = 0.0f32;
                            for h in 0..cfg.dsa_n_heads {
                                let mut dot = 0.0f32;
                                for i in 0..cfg.dsa_head_dim {
                                    dot += q_fp8[h * cfg.dsa_head_dim + i] * e4m3_to_f32(krow[i]);
                                }
                                sum_h += w_scaled[h] * dot.max(0.0);
                            }
                            (s, ks * sum_h)
                        })
                        .collect();
                    if t + 1 > cfg.dsa_topk {
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        scored.truncate(cfg.dsa_topk);
                    }
                    for h in 0..cfg.n_heads {
                        let qh = &q_all[(t * cfg.n_heads + h) * cfg.head_dim..(t * cfg.n_heads + h + 1) * cfg.head_dim];
                        let logits: Vec<f32> = scored
                            .iter()
                            .map(|&(s, _)| {
                                let kr = &kv_deq_k[s];
                                let mut dot = 0.0f32;
                                for d in 0..cfg.head_dim {
                                    dot += qh[d].to_f32() * kr[d];
                                }
                                dot * sm_scale
                            })
                            .collect();
                        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                        let denom: f32 = exps.iter().sum::<f32>().max(1e-20);
                        for d in 0..cfg.head_dim {
                            let mut acc = 0.0f32;
                            for (idx, &(s, _)) in scored.iter().enumerate() {
                                acc += (exps[idx] / denom) * kv_deq_v[s][d];
                            }
                            attn_concat[(t * cfg.n_heads + h) * cfg.head_dim + d] = bf16::from_f32(acc);
                        }
                    }
                }
                gguf_linear_bf16(g, &format!("{pfx}.attn_output.weight"), &attn_concat, cfg.dim, cfg.n_heads * cfg.head_dim)?
            }
        };

        cpu_hc_write_gguf(&mut streams, &attn_mx, &attn_wr, &mixer_out, None, n_tok, cfg.dim);

        if blk.ffn != NemoFfnKind::None {
            let ffn_rd = gguf_dequant_f32(g, &format!("{pfx}.hc_ffn_read.weight"))?;
            let ffn_wr = gguf_dequant_f32(g, &format!("{pfx}.hc_ffn_write.weight"))?;
            let ffn_mx = gguf_dequant_f32(g, &format!("{pfx}.hc_ffn_mix.weight"))?;
            let ffn_nw = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.ffn_norm.weight"))?);
            let x_ffn = cpu_hc_read_rmsnorm_gguf(&streams, &ffn_rd, &ffn_nw, cfg.norm_eps, n_tok, cfg.dim);
            match blk.ffn {
                NemoFfnKind::Dense => {
                    let h1 = gguf_linear_bf16(g, &format!("{pfx}.ffn_up.weight"), &x_ffn, cfg.hidden_dim, cfg.dim)?;
                    let h1_act: Vec<bf16> = h1
                        .iter()
                        .map(|v| bf16::from_f32(cpu_clamped_relu2(v.to_f32(), cfg.clamp_scale)))
                        .collect();
                    let ffn_out = gguf_linear_bf16(g, &format!("{pfx}.ffn_down.weight"), &h1_act, cfg.dim, cfg.hidden_dim)?;
                    cpu_hc_write_gguf(&mut streams, &ffn_mx, &ffn_wr, &ffn_out, None, n_tok, cfg.dim);
                }
                NemoFfnKind::LatentMoE => {
                    let routed_in = shortcut_in.as_deref().unwrap_or(&x_ffn);
                    let sh_hid = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
                    let sh_h = gguf_linear_bf16(g, &format!("{pfx}.ffn_up_shexp.weight"), &x_ffn, sh_hid, cfg.dim)?;
                    let sh_act: Vec<bf16> = sh_h
                        .iter()
                        .map(|v| bf16::from_f32(cpu_clamped_relu2(v.to_f32(), cfg.clamp_scale)))
                        .collect();
                    let shared_out = gguf_linear_bf16(g, &format!("{pfx}.ffn_down_shexp.weight"), &sh_act, cfg.dim, sh_hid)?;

                    let gate_w = gguf_dequant_f32(g, &format!("{pfx}.ffn_gate_inp.weight"))?;
                    let biases = if cfg.moe_use_bias {
                        gguf_dequant_f32(g, &format!("{pfx}.exp_probs_b.bias"))?
                    } else {
                        vec![0.0f32; cfg.moe_num_experts]
                    };
                    let z_lat = gguf_linear_bf16(
                        g,
                        &format!("{pfx}.ffn_latent_down.weight"),
                        routed_in,
                        cfg.moe_latent_dim,
                        cfg.dim,
                    )?;
                    let up_exps = gguf_dequant_f32(g, &format!("{pfx}.ffn_up_exps.weight"))?;
                    let dn_exps = gguf_dequant_f32(g, &format!("{pfx}.ffn_down_exps.weight"))?;
                    let up_per = cfg.moe_expert_hidden_dim * cfg.moe_latent_dim;
                    let dn_per = cfg.moe_latent_dim * cfg.moe_expert_hidden_dim;

                    let mut y_lat = vec![bf16::ZERO; n_tok * cfg.moe_latent_dim];
                    for t in 0..n_tok {
                        let xr = &routed_in[t * cfg.dim..(t + 1) * cfg.dim];
                        let mut r_logits = vec![0.0f32; cfg.moe_num_experts];
                        for e in 0..cfg.moe_num_experts {
                            let mut acc = 0.0f32;
                            for c in 0..cfg.dim {
                                acc += gate_w[e * cfg.dim + c] * xr[c].to_f32();
                            }
                            r_logits[e] = acc;
                        }
                        let (ids, wts) = cpu_sigmoid_bias_topk(&r_logits, &biases, cfg.moe_top_k, cfg.moe_routed_scale);
                        let zt: Vec<f32> = z_lat[t * cfg.moe_latent_dim..(t + 1) * cfg.moe_latent_dim]
                            .iter()
                            .map(|v| v.to_f32())
                            .collect();
                        let mut acc_lat = vec![0.0f32; cfg.moe_latent_dim];
                        for (&eid, &wt) in ids.iter().zip(wts.iter()) {
                            let w_up = &up_exps[eid * up_per..(eid + 1) * up_per];
                            let w_dn = &dn_exps[eid * dn_per..(eid + 1) * dn_per];
                            let mut h1 = vec![0.0f32; cfg.moe_expert_hidden_dim];
                            for r in 0..cfg.moe_expert_hidden_dim {
                                let mut s = 0.0f32;
                                for c in 0..cfg.moe_latent_dim {
                                    s += w_up[r * cfg.moe_latent_dim + c] * zt[c];
                                }
                                h1[r] = cpu_clamped_relu2(s, cfg.clamp_scale);
                            }
                            for d in 0..cfg.moe_latent_dim {
                                let mut s = 0.0f32;
                                for c in 0..cfg.moe_expert_hidden_dim {
                                    s += w_dn[d * cfg.moe_expert_hidden_dim + c] * h1[c];
                                }
                                acc_lat[d] += wt * s;
                            }
                        }
                        for d in 0..cfg.moe_latent_dim {
                            y_lat[t * cfg.moe_latent_dim + d] = bf16::from_f32(acc_lat[d]);
                        }
                    }
                    let lat_nw = f32_to_bf16_vec(gguf_dequant_f32(g, &format!("{pfx}.ffn_routed_norm.weight"))?);
                    let y_lat_norm = cpu_rmsnorm_bf16(&y_lat, &lat_nw, cfg.norm_eps);
                    let routed_out = gguf_linear_bf16(
                        g,
                        &format!("{pfx}.ffn_latent_up.weight"),
                        &y_lat_norm,
                        cfg.dim,
                        cfg.moe_latent_dim,
                    )?;
                    cpu_hc_write_gguf(&mut streams, &ffn_mx, &ffn_wr, &routed_out, Some(&shared_out), n_tok, cfg.dim);
                }
                NemoFfnKind::None => unreachable!(),
            }
        }
    }

    let head_rd = gguf_dequant_f32(g, "hc_head_read.weight")?;
    let out_nw = f32_to_bf16_vec(gguf_dequant_f32(g, "output_norm.weight")?);
    let final_h = cpu_hc_read_rmsnorm_gguf(&streams, &head_rd, &out_nw, cfg.norm_eps, n_tok, cfg.dim);
    let last_h = final_h[(n_tok - 1) * cfg.dim..n_tok * cfg.dim].to_vec();
    let out_name = if cfg.tied_embeddings { "token_embd.weight" } else { "output.weight" };
    let out_w = gguf_dequant_f32(g, out_name)?;
    let mut logits = vec![0.0f32; cfg.vocab_size];
    for v in 0..cfg.vocab_size {
        let mut acc = 0.0f32;
        let wr = &out_w[v * cfg.dim..(v + 1) * cfg.dim];
        for c in 0..cfg.dim {
            acc += wr[c] * last_h[c].to_f32();
        }
        logits[v] = acc;
    }
    Ok((logits, last_h))
}

pub fn cpu_nemochonk_gguf_forward_logits(g: &gguf::Gguf, tokens: &[u32]) -> Result<Vec<f32>> {
    Ok(cpu_nemochonk_gguf_forward_full(g, tokens)?.0)
}

/// Write a compact mixed-quantization `general.architecture == "nemochonk"` GGUF checkpoint
/// exercising `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4`, `F32`,
/// `tekken-num3`, `GDP`, `DSA`, `Dense` FFN, and `Shortcut-MoE` (both full-resident & NVMe streaming).
pub fn write_toy_nemochonk_gguf(path: &Path) -> Result<NemoChonkConfig> {
    write_toy_nemochonk_gguf_sized(path, 256, 256)
}

/// Toy `nemochonk` GGUF with 256-aligned dense FFN / expert hidden sizes (`512`), so `TP=2`
/// column slices (`local = 256`) stay block-aligned for the 256-element K-quant / IQ formats.
pub fn write_toy_nemochonk_gguf_tp(path: &Path) -> Result<NemoChonkConfig> {
    write_toy_nemochonk_gguf_sized(path, 512, 512)
}

fn write_toy_nemochonk_gguf_sized(path: &Path, ffn_hidden: usize, exp_hidden: usize) -> Result<NemoChonkConfig> {
    use half::f16;
    use quant::Canonical;

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    let dim = 256usize;
    let hidden_dim = ffn_hidden;
    let head_dim = 256usize;
    let n_heads = 2usize;
    let dsa_n_heads = 4usize;
    let dsa_head_dim = 128usize;
    let dsa_topk = 8usize;
    let gdp_heads = 4usize;
    let gdp_qk_hd = 128usize;
    let gdp_v_hd = 64usize;
    let gdp_u = 3usize;
    let gdp_kw = 4usize;
    let n_exp = 8usize;
    let top_k = 3usize;
    let lat_dim = 256usize;
    let exp_hid = exp_hidden;
    let vocab_size = 64usize;

    // 4 blocks:
    //   blk.0: GDP + Dense
    //   blk.1: GDP + None
    //   blk.2: DSA + Shortcut-MoE (IQ2_XXS / IQ2_S experts)
    //   blk.3: GDP + Shortcut-MoE (MXFP4 / IQ2_XS experts)
    let kv_arr: [i32; 4] = [0, 0, 1, 0];
    let ff_arr: [i32; 4] = [hidden_dim as i32, 0, 0, 0];
    let exp_ff_arr: [i32; 4] = [0, 0, exp_hid as i32, exp_hid as i32];

    fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
    fn put_i32(v: &mut Vec<u8>, x: i32) { v.extend_from_slice(&x.to_le_bytes()); }
    fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
    fn put_f32(v: &mut Vec<u8>, x: f32) { v.extend_from_slice(&x.to_le_bytes()); }
    fn put_str(v: &mut Vec<u8>, s: &str) {
        put_u64(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv_s { ($k:expr, $val:expr) => { put_str(&mut kv, $k); put_u32(&mut kv, 8); put_str(&mut kv, $val); n_kv += 1; }; }
    macro_rules! kv_u32 { ($k:expr, $val:expr) => { put_str(&mut kv, $k); put_u32(&mut kv, 4); put_u32(&mut kv, $val); n_kv += 1; }; }
    macro_rules! kv_f32 { ($k:expr, $val:expr) => { put_str(&mut kv, $k); put_u32(&mut kv, 6); put_f32(&mut kv, $val); n_kv += 1; }; }
    macro_rules! kv_bool { ($k:expr, $val:expr) => { put_str(&mut kv, $k); put_u32(&mut kv, 7); kv.push(u8::from($val)); n_kv += 1; }; }
    macro_rules! kv_i32_arr { ($k:expr, $arr:expr) => {
        put_str(&mut kv, $k);
        put_u32(&mut kv, 9);
        put_u32(&mut kv, 5);
        put_u64(&mut kv, $arr.len() as u64);
        for &x in $arr { put_i32(&mut kv, x); }
        n_kv += 1;
    }; }

    kv_s!("general.architecture", "nemochonk");
    kv_s!("general.name", "NemoChonk-Toy-GGUF");
    kv_u32!("nemochonk.block_count", 4);
    kv_u32!("nemochonk.context_length", 4096);
    kv_u32!("nemochonk.embedding_length", dim as u32);
    kv_i32_arr!("nemochonk.feed_forward_length", &ff_arr);
    kv_u32!("nemochonk.attention.head_count", n_heads as u32);
    kv_i32_arr!("nemochonk.attention.head_count_kv", &kv_arr);
    kv_u32!("nemochonk.attention.key_length", head_dim as u32);
    kv_u32!("nemochonk.attention.value_length", head_dim as u32);
    kv_f32!("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    kv_f32!("nemochonk.attention.layer_norm_epsilon", 1e-6);
    kv_u32!("nemochonk.attention.indexer.head_count", dsa_n_heads as u32);
    kv_u32!("nemochonk.attention.indexer.key_length", dsa_head_dim as u32);
    kv_u32!("nemochonk.attention.indexer.top_k", dsa_topk as u32);
    kv_u32!("nemochonk.expert_count", n_exp as u32);
    kv_u32!("nemochonk.expert_used_count", top_k as u32);
    kv_u32!("nemochonk.expert_shared_count", 1);
    kv_i32_arr!("nemochonk.expert_feed_forward_length", &exp_ff_arr);
    kv_f32!("nemochonk.expert_weights_scale", 3.16);
    kv_bool!("nemochonk.expert_weights_norm", true);
    kv_u32!("nemochonk.expert_gating_func", 2);
    kv_u32!("nemochonk.moe_latent_size", lat_dim as u32);
    kv_u32!("nemochonk.ssm.conv_kernel", gdp_kw as u32);
    kv_u32!("nemochonk.ssm.group_count", gdp_heads as u32);
    kv_u32!("nemochonk.ssm.state_size", gdp_qk_hd as u32);
    kv_u32!("nemochonk.ssm.time_step_rank", gdp_heads as u32);
    kv_u32!("nemochonk.ssm.inner_size", (gdp_heads * gdp_v_hd) as u32);
    kv_s!("nemochonk.router_bias_space", "score");
    kv_u32!("nemochonk.hyper_connection.count", 3);
    kv_u32!("nemochonk.vocab_size", vocab_size as u32);
    kv_s!("tokenizer.ggml.model", "gpt2");
    kv_s!("tokenizer.ggml.pre", "tekken-num3");
    kv_u32!("tokenizer.ggml.bos_token_id", 1);
    kv_u32!("tokenizer.ggml.eos_token_id", 2);

    put_str(&mut kv, "tokenizer.ggml.tokens");
    put_u32(&mut kv, 9);
    put_u32(&mut kv, 8);
    put_u64(&mut kv, vocab_size as u64);
    let mut tok_types = vec![1i32; vocab_size];
    for i in 0..vocab_size {
        let s = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            3 => "[INST]".to_string(),
            4 => "[/INST]".to_string(),
            5 => "[THINK]".to_string(),
            6 => "[/THINK]".to_string(),
            _ => format!("{}", ((b'a' + ((i - 7) as u8 % 26)) as char)),
        };
        if i <= 6 {
            tok_types[i] = 3;
        }
        put_str(&mut kv, &s);
    }
    n_kv += 1;
    kv_i32_arr!("tokenizer.ggml.token_type", &tok_types);

    struct TDef {
        name: String,
        dims: Vec<u64>,
        ty: u32,
        bytes: Vec<u8>,
    }

    fn synth_canon(canon: Canonical, rows: usize, k: usize, seed: &mut u64) -> (u32, Vec<u8>) {
        let mut next_u8 = || -> u8 {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*seed >> 56) as u8
        };
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let nb = (rows * k) / be;
        let mut raw = vec![0u8; nb * bb];
        for b in 0..nb {
            let off = b * bb;
            let sc_f16 = f16::from_f32(0.002 + 0.0004 * ((b % 5) as f32)).to_le_bytes();
            match canon {
                Canonical::Q8 => {
                    raw[off..off + 2].copy_from_slice(&sc_f16);
                    for j in 2..bb { raw[off + j] = (next_u8() % 31).wrapping_sub(15); }
                }
                Canonical::Q4K | Canonical::Q5K => {
                    raw[off..off + 2].copy_from_slice(&sc_f16);
                    raw[off + 2..off + 4].copy_from_slice(&f16::from_f32(0.001).to_le_bytes());
                    for j in 4..bb { raw[off + j] = next_u8(); }
                }
                Canonical::Q6K => {
                    for j in 0..208 { raw[off + j] = next_u8(); }
                    raw[off + 208..off + 210].copy_from_slice(&sc_f16);
                }
                Canonical::Iq2Xxs | Canonical::Iq2Xs | Canonical::Iq2S => {
                    raw[off..off + 2].copy_from_slice(&sc_f16);
                    for j in 2..bb { raw[off + j] = next_u8(); }
                }
                Canonical::Mxfp4 => {
                    raw[off] = 121u8 + ((b as u8) & 3u8);
                    for j in 1..bb { raw[off + j] = next_u8(); }
                }
                _ => unreachable!(),
            }
        }
        let ty = match canon {
            Canonical::Q8 => 8,
            Canonical::Q4K => 12,
            Canonical::Q5K => 13,
            Canonical::Q6K => 14,
            Canonical::Iq2Xxs => 16,
            Canonical::Iq2Xs => 17,
            Canonical::Iq2S => 22,
            Canonical::Mxfp4 => 39,
            _ => unreachable!(),
        };
        (ty, raw)
    }

    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let next_f32 = |s: &mut u64, scale: f32| -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*s >> 40) as i32) - (1 << 23);
        bf16::from_f32(((u as f32) / ((1 << 23) as f32)) * scale).to_f32()
    };

    let mut tensors: Vec<TDef> = Vec::new();
    fn add_f32(tensors: &mut Vec<TDef>, name: String, dims: Vec<u64>, vals: &[f32]) {
        tensors.push(TDef {
            name,
            dims,
            ty: 0,
            bytes: bytemuck::cast_slice(vals).to_vec(),
        });
    }
    fn add_q(tensors: &mut Vec<TDef>, name: String, dims: Vec<u64>, canon: Canonical, sd: &mut u64) {
        let k = dims[0] as usize;
        let rows: usize = dims[1..].iter().product::<u64>() as usize;
        let (ty, bytes) = synth_canon(canon, rows, k, sd);
        tensors.push(TDef { name, dims, ty, bytes });
    }

    add_q(&mut tensors, "token_embd.weight".into(), vec![dim as u64, vocab_size as u64], Canonical::Q4K, &mut seed);
    add_q(&mut tensors, "output.weight".into(), vec![dim as u64, vocab_size as u64], Canonical::Q5K, &mut seed);
    add_f32(&mut tensors, "output_norm.weight".into(), vec![dim as u64], &vec![1.0f32; dim]);
    add_f32(&mut tensors, "hc_head_read.weight".into(), vec![3], &[0.55, 0.25, 0.45]);

    let gdp_q = gdp_heads * gdp_qk_hd;
    let gdp_k = gdp_heads * gdp_u * gdp_qk_hd;
    let gdp_v = gdp_heads * gdp_u * gdp_v_hd;
    let gdp_o = gdp_heads * gdp_v_hd;
    let gdp_conv = gdp_q + gdp_k + gdp_v;

    for il in 0..4usize {
        let pfx = format!("blk.{il}");
        add_f32(&mut tensors, format!("{pfx}.attn_norm.weight"), vec![dim as u64], &vec![1.0f32; dim]);
        add_f32(&mut tensors, format!("{pfx}.hc_attn_read.weight"), vec![3], &[0.45, 0.35, 0.50]);
        add_f32(&mut tensors, format!("{pfx}.hc_attn_write.weight"), vec![3], &[0.30, 0.20, 0.40]);
        add_f32(
            &mut tensors,
            format!("{pfx}.hc_attn_mix.weight"),
            vec![3, 3],
            &[0.94, 0.0, 0.0, 0.0, 0.95, 0.0, 0.0, 0.0, 0.96],
        );

        if kv_arr[il] == 0 {
            add_q(&mut tensors, format!("{pfx}.attn_q.weight"), vec![dim as u64, gdp_q as u64], Canonical::Q5K, &mut seed);
            add_q(&mut tensors, format!("{pfx}.attn_k.weight"), vec![dim as u64, gdp_k as u64], Canonical::Q4K, &mut seed);
            add_q(&mut tensors, format!("{pfx}.attn_v.weight"), vec![dim as u64, gdp_v as u64], Canonical::Q5K, &mut seed);
            add_q(&mut tensors, format!("{pfx}.attn_gate.weight"), vec![dim as u64, gdp_o as u64], Canonical::Q6K, &mut seed);
            add_q(&mut tensors, format!("{pfx}.attn_output.weight"), vec![gdp_o as u64, dim as u64], Canonical::Q6K, &mut seed);
            add_q(&mut tensors, format!("{pfx}.ssm_alpha.weight"), vec![dim as u64, gdp_heads as u64], Canonical::Q8, &mut seed);
            add_q(
                &mut tensors,
                format!("{pfx}.ssm_beta.weight"),
                vec![dim as u64, (gdp_heads * gdp_u) as u64],
                Canonical::Q8,
                &mut seed,
            );
            let cw: Vec<f32> = (0..gdp_conv * gdp_kw).map(|_| next_f32(&mut seed, 0.15)).collect();
            add_f32(&mut tensors, format!("{pfx}.ssm_conv1d.weight"), vec![gdp_kw as u64, gdp_conv as u64], &cw);
            add_f32(&mut tensors, format!("{pfx}.ssm_a.weight"), vec![gdp_heads as u64], &[-1.1, -0.8, -1.4, -0.6]);
            add_f32(&mut tensors, format!("{pfx}.ssm_dt.bias"), vec![gdp_heads as u64], &[-2.0, -1.5, -2.5, -1.0]);
            add_f32(&mut tensors, format!("{pfx}.ssm_norm.weight"), vec![gdp_o as u64], &vec![1.0f32; gdp_o]);
        } else {
            add_q(
                &mut tensors,
                format!("{pfx}.attn_q.weight"),
                vec![dim as u64, (n_heads * head_dim) as u64],
                Canonical::Q5K,
                &mut seed,
            );
            add_q(&mut tensors, format!("{pfx}.attn_k.weight"), vec![dim as u64, head_dim as u64], Canonical::Q8, &mut seed);
            add_q(&mut tensors, format!("{pfx}.attn_v.weight"), vec![dim as u64, head_dim as u64], Canonical::Q8, &mut seed);
            add_q(
                &mut tensors,
                format!("{pfx}.attn_output.weight"),
                vec![(n_heads * head_dim) as u64, dim as u64],
                Canonical::Q5K,
                &mut seed,
            );
            add_f32(&mut tensors, format!("{pfx}.indexer.q_norm.weight"), vec![dim as u64], &vec![1.0f32; dim]);
            add_f32(&mut tensors, format!("{pfx}.indexer.q_norm.bias"), vec![dim as u64], &vec![0.0f32; dim]);
            add_f32(&mut tensors, format!("{pfx}.indexer.k_norm.weight"), vec![dsa_head_dim as u64], &vec![1.0f32; dsa_head_dim]);
            add_f32(&mut tensors, format!("{pfx}.indexer.k_norm.bias"), vec![dsa_head_dim as u64], &vec![0.0f32; dsa_head_dim]);
            add_q(
                &mut tensors,
                format!("{pfx}.indexer.attn_q_b.weight"),
                vec![dim as u64, (dsa_n_heads * dsa_head_dim) as u64],
                Canonical::Q6K,
                &mut seed,
            );
            add_q(
                &mut tensors,
                format!("{pfx}.indexer.attn_k.weight"),
                vec![dim as u64, dsa_head_dim as u64],
                Canonical::Q8,
                &mut seed,
            );
            let pw: Vec<f32> = (0..dsa_n_heads * dim).map(|_| next_f32(&mut seed, 0.15)).collect();
            add_f32(&mut tensors, format!("{pfx}.indexer.proj.weight"), vec![dim as u64, dsa_n_heads as u64], &pw);
        }

        if ff_arr[il] > 0 || exp_ff_arr[il] > 0 {
            add_f32(&mut tensors, format!("{pfx}.ffn_norm.weight"), vec![dim as u64], &vec![1.0f32; dim]);
            add_f32(&mut tensors, format!("{pfx}.hc_ffn_read.weight"), vec![3], &[0.50, 0.30, 0.40]);
            add_f32(&mut tensors, format!("{pfx}.hc_ffn_write.weight"), vec![3], &[0.25, 0.35, 0.30]);
            add_f32(
                &mut tensors,
                format!("{pfx}.hc_ffn_mix.weight"),
                vec![3, 3],
                &[0.95, 0.0, 0.0, 0.0, 0.93, 0.0, 0.0, 0.0, 0.97],
            );
        }
        if ff_arr[il] > 0 {
            add_q(&mut tensors, format!("{pfx}.ffn_up.weight"), vec![dim as u64, hidden_dim as u64], Canonical::Q4K, &mut seed);
            add_q(&mut tensors, format!("{pfx}.ffn_down.weight"), vec![hidden_dim as u64, dim as u64], Canonical::Q5K, &mut seed);
        } else if exp_ff_arr[il] > 0 {
            add_f32(&mut tensors, format!("{pfx}.hc_moe_read.weight"), vec![3], &[0.65, 0.15, 0.25]);
            add_f32(&mut tensors, format!("{pfx}.ffn_pre_exp_norm.weight"), vec![dim as u64], &vec![1.0f32; dim]);
            let gw: Vec<f32> = (0..n_exp * dim).map(|_| next_f32(&mut seed, 0.25)).collect();
            add_f32(&mut tensors, format!("{pfx}.ffn_gate_inp.weight"), vec![dim as u64, n_exp as u64], &gw);
            let rb: Vec<f32> = (0..n_exp).map(|e| (e as f32) * 0.015).collect();
            add_f32(&mut tensors, format!("{pfx}.exp_probs_b.bias"), vec![n_exp as u64], &rb);
            add_q(&mut tensors, format!("{pfx}.ffn_latent_down.weight"), vec![dim as u64, lat_dim as u64], Canonical::Q8, &mut seed);
            add_q(&mut tensors, format!("{pfx}.ffn_latent_up.weight"), vec![lat_dim as u64, dim as u64], Canonical::Q8, &mut seed);
            add_f32(&mut tensors, format!("{pfx}.ffn_routed_norm.weight"), vec![lat_dim as u64], &vec![1.0f32; lat_dim]);
            add_q(&mut tensors, format!("{pfx}.ffn_up_shexp.weight"), vec![dim as u64, exp_hid as u64], Canonical::Q5K, &mut seed);
            add_q(&mut tensors, format!("{pfx}.ffn_down_shexp.weight"), vec![exp_hid as u64, dim as u64], Canonical::Q5K, &mut seed);
            let (up_c, dn_c) = if il == 2 {
                (Canonical::Iq2Xxs, Canonical::Iq2S)
            } else {
                (Canonical::Mxfp4, Canonical::Iq2Xs)
            };
            add_q(
                &mut tensors,
                format!("{pfx}.ffn_up_exps.weight"),
                vec![lat_dim as u64, exp_hid as u64, n_exp as u64],
                up_c,
                &mut seed,
            );
            add_q(
                &mut tensors,
                format!("{pfx}.ffn_down_exps.weight"),
                vec![exp_hid as u64, lat_dim as u64, n_exp as u64],
                dn_c,
                &mut seed,
            );
        }
    }

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, tensors.len() as u64);
    put_u64(&mut hdr, n_kv);
    hdr.extend_from_slice(&kv);

    let mut data_off = 0u64;
    for t in &tensors {
        put_str(&mut hdr, &t.name);
        put_u32(&mut hdr, t.dims.len() as u32);
        for &d in &t.dims {
            put_u64(&mut hdr, d);
        }
        put_u32(&mut hdr, t.ty);
        put_u64(&mut hdr, data_off);
        data_off = (data_off + (t.bytes.len() as u64)).div_ceil(32) * 32;
    }
    while hdr.len() % 32 != 0 {
        hdr.push(0);
    }
    let data_start = hdr.len();
    hdr.resize(data_start + (data_off as usize), 0);
    let mut cur = data_start;
    for t in &tensors {
        hdr[cur..cur + t.bytes.len()].copy_from_slice(&t.bytes);
        cur = data_start + (((cur - data_start + t.bytes.len()).div_ceil(32)) * 32);
    }
    std::fs::write(path, &hdr)?;
    let g = gguf::Gguf::open(path)?;
    NemoChonkConfig::from_gguf(&g)
}

/// Default Apple Silicon Metal prefill chunk size for NemoChonk: `1024` when full-resident
/// (~18–21% faster prefill on 512-expert MoE by halving routed-expert weight passes per chunk;
/// issue #239) and `512` when NVMe-streaming experts so `ExpertSlotPool` keeps ~196 MiB more
/// wired expert cache on `16–36 GiB` Macs.
pub const fn default_metal_chunk(streaming: bool) -> usize {
    if streaming { 512 } else { 1024 }
}

#[cfg(test)]
mod default_chunk_tests {
    use super::default_metal_chunk;

    #[test]
    fn metal_default_chunk_splits_resident_and_streaming() {
        assert_eq!(default_metal_chunk(false), 1024);
        assert_eq!(default_metal_chunk(true), 512);
    }
}
