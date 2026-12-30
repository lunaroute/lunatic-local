//! NVIDIA Nemotron 3 / 3.5 Hybrid Mamba-2 + NoPE Attention + ReLU² MLP / MoE (`nemotron_h`, `nemotron_h_moe`)
//! configuration, MTP sidecar discovery, and streaming F32 CPU reference oracle.

use crate::flint::{read_expert_scales, read_weight_scale_scalar};
use anyhow::{bail, Context, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronHLayerKind {
    Mamba2,
    Attention,
    DenseMlp,
    Moe,
}

/// Configuration for `nemotron_h` (Nano 4B dense) and `nemotron_h_moe` (Lightning 30B-A3B, Super 120B-A12B LatentMoE).
#[derive(Debug, Clone)]
pub struct NemotronHConfig {
    pub arch: String,
    pub n_trunk_layers: u32,
    pub layers: Vec<NemotronHLayerKind>,
    pub has_inline_mtp: bool,
    pub mtp_layer_idx: Option<u32>,
    pub n_embd: u32,
    pub vocab_size: u32,
    pub ctx_len: u32,
    pub rms_eps: f32,
    pub layer_norm_eps: f32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub attn_scale: f32,
    pub n_attn_layers: u32,
    pub ssm_d_inner: u32,
    pub ssm_d_state: u32,
    pub ssm_n_group: u32,
    pub ssm_n_head: u32,
    pub ssm_head_dim: u32,
    pub ssm_d_conv: u32,
    pub n_mamba_layers: u32,
    pub n_ff_dense: u32,
    pub n_expert: u32,
    pub k_exp: u32,
    pub n_ff_exp: u32,
    pub n_ff_sh: u32,
    pub moe_latent_size: u32,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
}

pub fn is_nemotron_h_gguf(g: &Gguf) -> bool {
    matches!(
        g.meta.get_str("general.architecture"),
        Some("nemotron_h" | "nemotron_h_moe")
    )
}

impl NemotronHConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g
            .meta
            .get_str("general.architecture")
            .context("missing general.architecture")?
            .to_string();
        if arch != "nemotron_h" && arch != "nemotron_h_moe" {
            bail!("expected general.architecture nemotron_h or nemotron_h_moe, got {arch:?}");
        }
        let m = &g.meta;
        let has_t = |name: &str| g.tensors.iter().any(|t| t.name == name);

        let block_count = m
            .get_u32(&format!("{arch}.block_count"))
            .with_context(|| format!("missing {arch}.block_count"))?;
        let n_embd = m
            .get_u32(&format!("{arch}.embedding_length"))
            .with_context(|| format!("missing {arch}.embedding_length"))?;
        let vocab_size = m
            .get_u32(&format!("{arch}.vocab_size"))
            .or_else(|| {
                g.tensors
                    .iter()
                    .find(|t| t.name == "token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as u32)
            })
            .context("missing vocab_size")?;
        let ctx_len = m.get_u32(&format!("{arch}.context_length")).unwrap_or(262_144);
        let rms_eps = m
            .get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let layer_norm_eps = m
            .get_f32(&format!("{arch}.attention.layer_norm_epsilon"))
            .unwrap_or(rms_eps);

        let n_head = m.get_u32(&format!("{arch}.attention.head_count")).unwrap_or(0);
        let n_kv = m
            .get_u32(&format!("{arch}.attention.head_count_kv"))
            .or_else(|| {
                m.get_u32_array(&format!("{arch}.attention.head_count_kv"))
                    .and_then(|a| a.into_iter().max())
            })
            .unwrap_or(0);
        let head_dim = m
            .get_u32(&format!("{arch}.attention.key_length"))
            .unwrap_or(128);
        let attn_scale = m
            .get_f32(&format!("{arch}.attention.scale"))
            .filter(|&s| s > 0.0)
            .unwrap_or_else(|| 1.0 / (head_dim.max(1) as f32).sqrt());

        let ssm_d_inner = m.get_u32(&format!("{arch}.ssm.inner_size")).unwrap_or(0);
        let ssm_d_state = m.get_u32(&format!("{arch}.ssm.state_size")).unwrap_or(128);
        let ssm_n_group = m.get_u32(&format!("{arch}.ssm.group_count")).unwrap_or(8);
        let ssm_n_head = m.get_u32(&format!("{arch}.ssm.time_step_rank")).unwrap_or(64);
        let ssm_d_conv = m.get_u32(&format!("{arch}.ssm.conv_kernel")).unwrap_or(4);
        let ssm_head_dim = if ssm_n_head > 0 {
            ssm_d_inner / ssm_n_head
        } else {
            0
        };

        let n_ff_dense = m
            .get_u32(&format!("{arch}.feed_forward_length"))
            .or_else(|| {
                m.get_u32_array(&format!("{arch}.feed_forward_length"))
                    .and_then(|a| a.into_iter().max())
            })
            .unwrap_or(0);

        let n_expert = m.get_u32(&format!("{arch}.expert_count")).unwrap_or(0);
        let k_exp = m.get_u32(&format!("{arch}.expert_used_count")).unwrap_or(0);
        let n_ff_exp = m
            .get_u32(&format!("{arch}.expert_feed_forward_length"))
            .unwrap_or(n_ff_dense);
        let n_ff_sh = m
            .get_u32(&format!("{arch}.expert_shared_feed_forward_length"))
            .or_else(|| {
                g.tensors
                    .iter()
                    .find(|t| t.name.ends_with(".ffn_up_shexp.weight"))
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as u32)
            })
            .unwrap_or(0);
        let mut moe_latent_size = m
            .get_u32(&format!("{arch}.moe_latent_size"))
            .or_else(|| m.get_u32(&format!("{arch}.expert_latent_size")))
            .unwrap_or(0);
        let expert_weights_norm = m
            .get_bool(&format!("{arch}.expert_weights_norm"))
            .unwrap_or(true);
        let expert_weights_scale = m
            .get_f32(&format!("{arch}.expert_weights_scale"))
            .unwrap_or(1.0);

        let mut layers = Vec::with_capacity(block_count as usize);
        let mut has_inline_mtp = false;
        let mut mtp_layer_idx = None;
        let mut n_attn_layers = 0u32;
        let mut n_mamba_layers = 0u32;

        for il in 0..block_count {
            if has_t(&format!("blk.{il}.nextn.eh_proj.weight")) {
                has_inline_mtp = true;
                mtp_layer_idx = Some(il);
                if moe_latent_size == 0 {
                    if let Some(t) = g
                        .tensors
                        .iter()
                        .find(|t| t.name == format!("blk.{il}.ffn_latent_down.weight"))
                    {
                        if let Some(&lat) = t.dims.get(1) {
                            moe_latent_size = lat as u32;
                        }
                    }
                }
                continue;
            }
            if has_t(&format!("blk.{il}.ssm_in.weight")) {
                layers.push(NemotronHLayerKind::Mamba2);
                n_mamba_layers += 1;
            } else if has_t(&format!("blk.{il}.attn_q.weight")) {
                layers.push(NemotronHLayerKind::Attention);
                n_attn_layers += 1;
            } else if has_t(&format!("blk.{il}.ffn_up_exps.weight")) {
                layers.push(NemotronHLayerKind::Moe);
                if moe_latent_size == 0 {
                    if let Some(t) = g
                        .tensors
                        .iter()
                        .find(|t| t.name == format!("blk.{il}.ffn_latent_down.weight"))
                    {
                        if let Some(&lat) = t.dims.get(1) {
                            moe_latent_size = lat as u32;
                        }
                    }
                }
            } else if has_t(&format!("blk.{il}.ffn_up.weight")) {
                layers.push(NemotronHLayerKind::DenseMlp);
            } else {
                bail!("blk.{il} in {arch} has no recognized Mamba-2, Attention, DenseMLP, MoE, or nextn tensors");
            }
        }

        if ssm_d_inner > 0 && ssm_n_head > 0 {
            anyhow::ensure!(
                ssm_d_inner == ssm_n_head * ssm_head_dim && ssm_n_head % ssm_n_group.max(1) == 0,
                "invalid Mamba-2 geometry: inner={ssm_d_inner}, n_head={ssm_n_head}, n_group={ssm_n_group}"
            );
        }

        Ok(Self {
            arch,
            n_trunk_layers: layers.len() as u32,
            layers,
            has_inline_mtp,
            mtp_layer_idx,
            n_embd,
            vocab_size,
            ctx_len,
            rms_eps,
            layer_norm_eps,
            n_head,
            n_kv,
            head_dim,
            attn_scale,
            n_attn_layers,
            ssm_d_inner,
            ssm_d_state,
            ssm_n_group,
            ssm_n_head,
            ssm_head_dim,
            ssm_d_conv,
            n_mamba_layers,
            n_ff_dense,
            n_expert,
            k_exp,
            n_ff_exp,
            n_ff_sh,
            moe_latent_size,
            expert_weights_norm,
            expert_weights_scale,
        })
    }

    pub fn is_moe(&self) -> bool {
        self.n_expert > 0 && self.k_exp > 0
    }

    pub fn moe_inp_dim(&self) -> u32 {
        if self.moe_latent_size > 0 {
            self.moe_latent_size
        } else {
            self.n_embd
        }
    }

    pub fn ssm_xbc_dim(&self) -> u32 {
        self.ssm_d_inner + 2 * self.ssm_n_group * self.ssm_d_state
    }

    pub fn ssm_in_proj_dim(&self) -> u32 {
        self.ssm_d_inner + self.ssm_xbc_dim() + self.ssm_n_head
    }

    pub fn q_dim(&self) -> u32 {
        self.n_head * self.head_dim
    }

    pub fn kv_dim(&self) -> u32 {
        self.n_kv * self.head_dim
    }
}

/// Auto-discover an external `mtp-*.gguf` sidecar model when the trunk GGUF does not embed `nextn`.
pub fn discover_mtp_gguf(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let stem = model_path.file_stem()?.to_str()?;
    let norm = |s: &str| -> String {
        let mut base = s;
        for marker in [
            "-00001-of-",
            "-UD-",
            "-IQ",
            "-Q2_",
            "-Q3_",
            "-Q4_",
            "-Q5_",
            "-Q6_",
            "-Q8_",
            "-BF16",
            "-F16",
            "-NVFP4",
        ] {
            if let Some(i) = base.find(marker) {
                base = &base[..i];
            }
        }
        base.to_ascii_lowercase().replace('.', "")
    };
    let model_base = norm(stem);
    let mut dirs = vec![dir.to_path_buf(), dir.join("MTP"), dir.join("mtp")];
    if let Some(p) = dir.parent() {
        dirs.push(p.join("MTP"));
    }

    let mut candidates = Vec::new();
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("gguf") || p == model_path {
                continue;
            }
            let Some(fnm) = p.file_stem().and_then(|s| s.to_str()) else { continue };
            let low = fnm.to_ascii_lowercase();
            if !low.contains("mtp") {
                continue;
            }
            let stem_match = norm(fnm).contains(&model_base);
            if !stem_match {
                continue;
            }
            let match_score = 10
                + usize::from(low.contains("q8_0")) * 3
                + usize::from(low.contains("q4_k")) * 2
                + usize::from(low.contains("q4_0"));
            candidates.push((match_score, p));
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.into_iter().next().map(|(_, p)| p)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub fn rmsnorm_slice(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

/// Mean-subtracted LayerNorm (used by `nextn.shared_head_norm.weight` in `nemotron_h_moe`).
#[inline]
pub fn layernorm_slice(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i];
    }
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    let sc = read_weight_scale_scalar(g, name)?;
    if sc != 1.0 {
        for v in out.iter_mut() {
            *v *= sc;
        }
    }
    Ok(out)
}

fn dequant_gguf_row_f32(g: &Gguf, name: &str, row: usize, cols: usize, out: &mut [f32]) -> Result<()> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let bytes = g.tensor_bytes(name)?;
    dequant_row(canon, &bytes[row * row_bytes..(row + 1) * row_bytes], out);
    let sc = read_weight_scale_scalar(g, name)?;
    if sc != 1.0 {
        for v in out.iter_mut() {
            *v *= sc;
        }
    }
    Ok(())
}

fn matmul_t(x: &[f32], w: &[f32], n_tok: usize, rows: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tok * rows];
    for t in 0..n_tok {
        let xr = &x[t * k..(t + 1) * k];
        for r in 0..rows {
            let wr = &w[r * k..(r + 1) * k];
            let mut acc = 0.0f32;
            for c in 0..k {
                acc += xr[c] * wr[c];
            }
            out[t * rows + r] = acc;
        }
    }
    out
}

fn moe_topk_weights(
    cfg: &NemotronHConfig,
    logits: &[f32],
    exp_bias: Option<&[f32]>,
) -> Vec<(usize, f32)> {
    let n_exp = cfg.n_expert as usize;
    let k = cfg.k_exp as usize;
    let sig: Vec<f32> = logits.iter().map(|&r| 1.0 / (1.0 + (-r).exp())).collect();
    let mut order: Vec<usize> = (0..n_exp).collect();
    order.sort_by(|&a, &b| {
        let sa = sig[a] + exp_bias.map_or(0.0, |bs| bs[a]);
        let sb = sig[b] + exp_bias.map_or(0.0, |bs| bs[b]);
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });
    order.truncate(k);
    let sum_w: f32 = if cfg.expert_weights_norm {
        let s: f32 = order.iter().map(|&e| sig[e]).sum();
        if s > 0.0 { s } else { 1.0 }
    } else {
        1.0
    };
    order
        .into_iter()
        .map(|e| (e, (sig[e] / sum_w) * cfg.expert_weights_scale))
        .collect()
}

fn run_moe_ffn_cpu(
    cfg: &NemotronHConfig,
    src_g: &Gguf,
    il: u32,
    xn: &[f32],
    n_tok: usize,
) -> Result<Vec<f32>> {
    let e = cfg.n_embd as usize;
    let inp_dim = cfg.moe_inp_dim() as usize;
    let n_exp = cfg.n_expert as usize;
    let n_ff_exp = cfg.n_ff_exp as usize;
    let n_ff_sh = cfg.n_ff_sh as usize;

    let mut out = vec![0.0f32; n_tok * e];

    // 1. Shared expert takes un-compressed normalized residual `xn`.
    if n_ff_sh > 0 && src_g.tensors.iter().any(|t| t.name == format!("blk.{il}.ffn_up_shexp.weight")) {
        let w_su = dequant_gguf_f32(src_g, &format!("blk.{il}.ffn_up_shexp.weight"))?;
        let w_sd = dequant_gguf_f32(src_g, &format!("blk.{il}.ffn_down_shexp.weight"))?;
        let mut up = matmul_t(xn, &w_su, n_tok, n_ff_sh, e);
        for v in up.iter_mut() {
            let r = v.max(0.0);
            *v = r * r;
        }
        let sh_out = matmul_t(&up, &w_sd, n_tok, e, n_ff_sh);
        for i in 0..out.len() {
            out[i] += sh_out[i];
        }
    }

    // 2. Router + routed experts (+ optional LatentMoE down/up).
    let w_router = dequant_gguf_f32(src_g, &format!("blk.{il}.ffn_gate_inp.weight"))?;
    let router_all = matmul_t(xn, &w_router, n_tok, n_exp, e);
    let exp_bias = src_g
        .tensors
        .iter()
        .find(|t| t.name == format!("blk.{il}.exp_probs_b.bias"))
        .map(|t| dequant_gguf_f32(src_g, &t.name))
        .transpose()?;

    let lat_down = if cfg.moe_latent_size > 0 {
        Some(dequant_gguf_f32(src_g, &format!("blk.{il}.ffn_latent_down.weight"))?)
    } else {
        None
    };
    let lat_up = if cfg.moe_latent_size > 0 {
        Some(dequant_gguf_f32(src_g, &format!("blk.{il}.ffn_latent_up.weight"))?)
    } else {
        None
    };

    let inp_lat = match &lat_down {
        Some(wd) => matmul_t(xn, wd, n_tok, inp_dim, e),
        None => xn.to_vec(),
    };

    let up_name = format!("blk.{il}.ffn_up_exps.weight");
    let dn_name = format!("blk.{il}.ffn_down_exps.weight");
    let up_t = src_g.tensors.iter().find(|t| t.name == up_name).context("missing ffn_up_exps.weight")?;
    let dn_t = src_g.tensors.iter().find(|t| t.name == dn_name).context("missing ffn_down_exps.weight")?;
    let up_canon = Canonical::from_ggml(up_t.ty.context("up ty")?).context("up canon")?;
    let dn_canon = Canonical::from_ggml(dn_t.ty.context("dn ty")?).context("dn canon")?;
    let up_bytes = src_g.tensor_bytes(&up_name)?;
    let dn_bytes = src_g.tensor_bytes(&dn_name)?;
    let up_exp_bytes = up_bytes.len() / n_exp;
    let dn_exp_bytes = dn_bytes.len() / n_exp;
    let up_scales = read_expert_scales(src_g, &up_name, n_exp)?;
    let dn_scales = read_expert_scales(src_g, &dn_name, n_exp)?;

    let mut moe_acc = vec![0.0f32; n_tok * inp_dim];
    let mut wu = vec![0.0f32; n_ff_exp * inp_dim];
    let mut wd = vec![0.0f32; inp_dim * n_ff_exp];

    for t in 0..n_tok {
        let xt = &inp_lat[t * inp_dim..(t + 1) * inp_dim];
        let picked = moe_topk_weights(
            cfg,
            &router_all[t * n_exp..(t + 1) * n_exp],
            exp_bias.as_deref(),
        );
        for (eid, rw) in picked {
            dequant_row(up_canon, &up_bytes[eid * up_exp_bytes..(eid + 1) * up_exp_bytes], &mut wu);
            dequant_row(dn_canon, &dn_bytes[eid * dn_exp_bytes..(eid + 1) * dn_exp_bytes], &mut wd);
            let su = up_scales[eid];
            let sd = dn_scales[eid];
            let mut mid = vec![0.0f32; n_ff_exp];
            for r in 0..n_ff_exp {
                let row = &wu[r * inp_dim..(r + 1) * inp_dim];
                let mut acc = 0.0f32;
                for c in 0..inp_dim {
                    acc += xt[c] * row[c] * su;
                }
                let g = acc.max(0.0);
                mid[r] = g * g;
            }
            for r in 0..inp_dim {
                let row = &wd[r * n_ff_exp..(r + 1) * n_ff_exp];
                let mut acc = 0.0f32;
                for c in 0..n_ff_exp {
                    acc += mid[c] * row[c] * sd;
                }
                moe_acc[t * inp_dim + r] += acc * rw;
            }
        }
    }

    let routed_full = match &lat_up {
        Some(wu_lat) => matmul_t(&moe_acc, wu_lat, n_tok, e, inp_dim),
        None => moe_acc,
    };
    for i in 0..out.len() {
        out[i] += routed_full[i];
    }
    Ok(out)
}

/// Streaming F32 CPU reference oracle for `nemotron_h`, `nemotron_h_moe`, and optional `nextn` MTP.
pub struct NemotronHCpu {
    pub cfg: NemotronHConfig,
}

impl NemotronHCpu {
    pub fn new(cfg: NemotronHConfig) -> Self {
        Self { cfg }
    }

    /// Run a token sequence `tokens` cleanly from zero state, and optionally run the MTP (`nextn`)
    /// layer given `mtp_next_tokens` (one token per step predicting token `t + 2` from trunk post-block hidden states `h_trunk[t]`!).
    ///
    /// Returns `(trunk_last_logits, trunk_pre_norm_all, optional_mtp_last_logits)`.
    pub fn eval_sequence(
        &self,
        g: &Gguf,
        mtp_g: Option<&Gguf>,
        tokens: &[u32],
        mtp_next_tokens: Option<&[u32]>,
    ) -> Result<(Vec<f32>, Vec<f32>, Option<Vec<f32>>)> {
        let n = tokens.len();
        anyhow::ensure!(n > 0, "tokens must not be empty");
        let e = self.cfg.n_embd as usize;
        let vocab = self.cfg.vocab_size as usize;

        let mut x = vec![0.0f32; n * e];
        for (t, &tok) in tokens.iter().enumerate() {
            dequant_gguf_row_f32(g, "token_embd.weight", tok as usize, e, &mut x[t * e..(t + 1) * e])?;
        }

        let mut xn = vec![0.0f32; n * e];
        for (il, kind) in self.cfg.layers.iter().enumerate() {
            let il_u = il as u32;
            let an = dequant_gguf_f32(g, &format!("blk.{il}.attn_norm.weight"))?;
            for t in 0..n {
                rmsnorm_slice(&x[t * e..(t + 1) * e], &an, self.cfg.rms_eps, &mut xn[t * e..(t + 1) * e]);
            }

            let delta = match kind {
                NemotronHLayerKind::Mamba2 => self.eval_mamba2_cpu(g, il_u, &xn, n)?,
                NemotronHLayerKind::Attention => self.eval_nope_attn_cpu(g, il_u, &xn, n)?,
                NemotronHLayerKind::DenseMlp => {
                    let n_ff = self.cfg.n_ff_dense as usize;
                    let wu = dequant_gguf_f32(g, &format!("blk.{il}.ffn_up.weight"))?;
                    let wd = dequant_gguf_f32(g, &format!("blk.{il}.ffn_down.weight"))?;
                    let mut up = matmul_t(&xn, &wu, n, n_ff, e);
                    for v in up.iter_mut() {
                        let r = v.max(0.0);
                        *v = r * r;
                    }
                    matmul_t(&up, &wd, n, e, n_ff)
                }
                NemotronHLayerKind::Moe => run_moe_ffn_cpu(&self.cfg, g, il_u, &xn, n)?,
            };

            for i in 0..n * e {
                x[i] += delta[i];
            }
        }

        let h_trunk_all = x.clone();
        let out_norm = dequant_gguf_f32(g, "output_norm.weight")?;
        let mut h_last = vec![0.0f32; e];
        rmsnorm_slice(&x[(n - 1) * e..n * e], &out_norm, self.cfg.rms_eps, &mut h_last);
        let out_name = if g.tensors.iter().any(|t| t.name == "output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut trunk_logits = vec![0.0f32; vocab];
        let mut w_row = vec![0.0f32; e];
        for r in 0..vocab {
            dequant_gguf_row_f32(g, out_name, r, e, &mut w_row)?;
            trunk_logits[r] = h_last.iter().zip(&w_row).map(|(&a, &b)| a * b).sum();
        }

        let mtp_logits = if let Some(mtp_toks) = mtp_next_tokens {
            anyhow::ensure!(mtp_toks.len() == n, "mtp_next_tokens length must match tokens length");
            let src_g = mtp_g.unwrap_or(g);
            let mtp_il = if mtp_g.is_some() {
                src_g
                    .tensors
                    .iter()
                    .find_map(|t| {
                        t.name
                            .strip_prefix("blk.")
                            .and_then(|s| s.strip_suffix(".nextn.eh_proj.weight"))
                            .and_then(|n| n.parse::<u32>().ok())
                    })
                    .or(self.cfg.mtp_layer_idx)
                    .context("missing nextn.eh_proj.weight in MTP GGUF")?
            } else {
                self.cfg
                    .mtp_layer_idx
                    .context("model has no inline nextn block and no external MTP GGUF was provided")?
            };
            Some(self.eval_mtp_cpu(g, src_g, mtp_il, &h_trunk_all, mtp_toks)?)
        } else {
            None
        };

        Ok((trunk_logits, h_trunk_all, mtp_logits))
    }

    fn eval_mamba2_cpu(&self, g: &Gguf, il: u32, xn: &[f32], n: usize) -> Result<Vec<f32>> {
        let e = self.cfg.n_embd as usize;
        let d_inner = self.cfg.ssm_d_inner as usize;
        let d_state = self.cfg.ssm_d_state as usize;
        let n_group = self.cfg.ssm_n_group as usize;
        let n_head = self.cfg.ssm_n_head as usize;
        let hd = self.cfg.ssm_head_dim as usize;
        let conv_k = self.cfg.ssm_d_conv as usize;
        let d_xbc = d_inner + 2 * n_group * d_state;
        let d_in = d_inner + d_xbc + n_head;

        let w_in = dequant_gguf_f32(g, &format!("blk.{il}.ssm_in.weight"))?;
        let conv_w = dequant_gguf_f32(g, &format!("blk.{il}.ssm_conv1d.weight"))?;
        let conv_b = dequant_gguf_f32(g, &format!("blk.{il}.ssm_conv1d.bias"))?;
        let dt_b = dequant_gguf_f32(g, &format!("blk.{il}.ssm_dt.bias"))?;
        let ssm_a = dequant_gguf_f32(g, &format!("blk.{il}.ssm_a"))?;
        let ssm_d = dequant_gguf_f32(g, &format!("blk.{il}.ssm_d"))?;
        let ssm_norm = dequant_gguf_f32(g, &format!("blk.{il}.ssm_norm.weight"))?;
        let w_out = dequant_gguf_f32(g, &format!("blk.{il}.ssm_out.weight"))?;

        let zxbc_dt = matmul_t(xn, &w_in, n, d_in, e);

        // Causal Conv1D (GGUF dims=(conv_k, d_xbc) => [d_xbc, conv_k] row-major) + bias + SiLU.
        let mut xbc_conv = vec![0.0f32; n * d_xbc];
        for t in 0..n {
            for c in 0..d_xbc {
                let mut acc = conv_b[c];
                for k in 0..conv_k {
                    let src_t = t as isize - (conv_k as isize - 1 - k as isize);
                    if src_t >= 0 {
                        let x_val = zxbc_dt[src_t as usize * d_in + d_inner + c];
                        acc += x_val * conv_w[c * conv_k + k];
                    }
                }
                xbc_conv[t * d_xbc + c] = silu(acc);
            }
        }

        // Recurrent SSM scan + z gate + grouped RMSNorm.
        let grp_heads = n_head / n_group;
        let grp_dim = d_inner / n_group;
        let mut ssm_state = vec![0.0f32; n_head * hd * d_state];
        let mut y_full = vec![0.0f32; n * d_inner];

        for t in 0..n {
            let z_t = &zxbc_dt[t * d_in..t * d_in + d_inner];
            let dt_raw = &zxbc_dt[t * d_in + d_inner + d_xbc..t * d_in + d_in];
            let x_t = &xbc_conv[t * d_xbc..t * d_xbc + d_inner];
            let b_t = &xbc_conv[t * d_xbc + d_inner..t * d_xbc + d_inner + n_group * d_state];
            let c_t = &xbc_conv[t * d_xbc + d_inner + n_group * d_state..t * d_xbc + d_xbc];

            let mut y_gated = vec![0.0f32; d_inner];
            for h in 0..n_head {
                let g_idx = h / grp_heads;
                let dt = softplus(dt_raw[h] + dt_b[h]);
                let d_a = (dt * ssm_a[h]).exp();
                let d_skip = ssm_d[h];
                let bg = &b_t[g_idx * d_state..(g_idx + 1) * d_state];
                let cg = &c_t[g_idx * d_state..(g_idx + 1) * d_state];
                for p in 0..hd {
                    let hp = h * hd + p;
                    let xp = x_t[hp];
                    let st = &mut ssm_state[hp * d_state..(hp + 1) * d_state];
                    let mut y_ssm = d_skip * xp;
                    for s in 0..d_state {
                        let ns = d_a * st[s] + (dt * bg[s]) * xp;
                        st[s] = ns;
                        y_ssm += ns * cg[s];
                    }
                    y_gated[hp] = silu(z_t[hp]) * y_ssm;
                }
            }

            for grp in 0..n_group {
                let r = grp * grp_dim..(grp + 1) * grp_dim;
                rmsnorm_slice(&y_gated[r.clone()], &ssm_norm[r.clone()], self.cfg.rms_eps, &mut y_full[t * d_inner + grp * grp_dim..t * d_inner + (grp + 1) * grp_dim]);
            }
        }
        let d_out = matmul_t(&y_full, &w_out, n, e, d_inner);
        Ok(d_out)
    }

    fn eval_nope_attn_cpu(&self, src_g: &Gguf, il: u32, xn: &[f32], n: usize) -> Result<Vec<f32>> {
        let e = self.cfg.n_embd as usize;
        let nh = self.cfg.n_head as usize;
        let nkv = self.cfg.n_kv as usize;
        let hd = self.cfg.head_dim as usize;
        let qd = nh * hd;
        let kvd = nkv * hd;
        let gqa = nh / nkv;

        let wq = dequant_gguf_f32(src_g, &format!("blk.{il}.attn_q.weight"))?;
        let wk = dequant_gguf_f32(src_g, &format!("blk.{il}.attn_k.weight"))?;
        let wv = dequant_gguf_f32(src_g, &format!("blk.{il}.attn_v.weight"))?;
        let wo = dequant_gguf_f32(src_g, &format!("blk.{il}.attn_output.weight"))?;

        let q = matmul_t(xn, &wq, n, qd, e);
        let k = matmul_t(xn, &wk, n, kvd, e);
        let v = matmul_t(xn, &wv, n, kvd, e);

        let mut attn = vec![0.0f32; n * qd];
        for t in 0..n {
            for h in 0..nh {
                let kvh = h / gqa;
                let qv = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                let mut scores = Vec::with_capacity(t + 1);
                for kt in 0..=t {
                    let kv = &k[(kt * nkv + kvh) * hd..(kt * nkv + kvh + 1) * hd];
                    let sc: f32 = qv.iter().zip(kv).map(|(&a, &b)| a * b).sum::<f32>() * self.cfg.attn_scale;
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let mut denom = 0.0f32;
                let out_h = &mut attn[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                for kt in 0..=t {
                    let p = (scores[kt] - mx).exp();
                    denom += p;
                    let vv = &v[(kt * nkv + kvh) * hd..(kt * nkv + kvh + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += p * vv[d];
                    }
                }
                let inv = 1.0 / denom;
                for d in 0..hd {
                    out_h[d] *= inv;
                }
            }
        }
        Ok(matmul_t(&attn, &wo, n, e, qd))
    }

    fn eval_mtp_cpu(
        &self,
        trunk_g: &Gguf,
        mtp_g: &Gguf,
        il: u32,
        h_trunk_all: &[f32],
        mtp_tokens: &[u32],
    ) -> Result<Vec<f32>> {
        let n = mtp_tokens.len();
        let e = self.cfg.n_embd as usize;
        let vocab = self.cfg.vocab_size as usize;

        let emb_g = if mtp_g.tensors.iter().any(|t| t.name == "token_embd.weight") {
            mtp_g
        } else {
            trunk_g
        };
        let enorm = dequant_gguf_f32(mtp_g, &format!("blk.{il}.nextn.enorm.weight"))?;
        let hnorm = dequant_gguf_f32(mtp_g, &format!("blk.{il}.nextn.hnorm.weight"))?;
        let eh_proj = dequant_gguf_f32(mtp_g, &format!("blk.{il}.nextn.eh_proj.weight"))?;

        let mut concat = vec![0.0f32; n * 2 * e];
        let mut tok_emb = vec![0.0f32; e];
        for (t, &tok) in mtp_tokens.iter().enumerate() {
            dequant_gguf_row_f32(emb_g, "token_embd.weight", tok as usize, e, &mut tok_emb)?;
            rmsnorm_slice(&tok_emb, &enorm, self.cfg.rms_eps, &mut concat[t * 2 * e..t * 2 * e + e]);
            rmsnorm_slice(
                &h_trunk_all[t * e..(t + 1) * e],
                &hnorm,
                self.cfg.rms_eps,
                &mut concat[t * 2 * e + e..t * 2 * e + 2 * e],
            );
        }

        let mut cur = matmul_t(&concat, &eh_proj, n, e, 2 * e);

        let an = dequant_gguf_f32(mtp_g, &format!("blk.{il}.attn_norm.weight"))?;
        let mut xn = vec![0.0f32; n * e];
        for t in 0..n {
            rmsnorm_slice(&cur[t * e..(t + 1) * e], &an, self.cfg.rms_eps, &mut xn[t * e..(t + 1) * e]);
        }
        let attn_delta = self.eval_nope_attn_cpu(mtp_g, il, &xn, n)?;
        for i in 0..n * e {
            cur[i] += attn_delta[i];
        }

        let post_norm = dequant_gguf_f32(mtp_g, &format!("blk.{il}.post_attention_norm.weight"))?;
        for t in 0..n {
            rmsnorm_slice(&cur[t * e..(t + 1) * e], &post_norm, self.cfg.rms_eps, &mut xn[t * e..(t + 1) * e]);
        }
        let ffn_delta = if mtp_g.tensors.iter().any(|t| t.name == format!("blk.{il}.ffn_up_exps.weight")) {
            run_moe_ffn_cpu(&self.cfg, mtp_g, il, &xn, n)?
        } else {
            let n_ff = self.cfg.n_ff_dense as usize;
            let wu = dequant_gguf_f32(mtp_g, &format!("blk.{il}.ffn_up.weight"))?;
            let wd = dequant_gguf_f32(mtp_g, &format!("blk.{il}.ffn_down.weight"))?;
            let mut up = matmul_t(&xn, &wu, n, n_ff, e);
            for v in up.iter_mut() {
                let r = v.max(0.0);
                *v = r * r;
            }
            matmul_t(&up, &wd, n, e, n_ff)
        };
        for i in 0..n * e {
            cur[i] += ffn_delta[i];
        }

        let sh_norm = dequant_gguf_f32(mtp_g, &format!("blk.{il}.nextn.shared_head_norm.weight"))?;
        let mut h_nextn = vec![0.0f32; e];
        // CRITICAL: `shared_head_norm` is mean-subtracted LayerNorm, NOT RMSNorm!
        layernorm_slice(&cur[(n - 1) * e..n * e], &sh_norm, self.cfg.layer_norm_eps, &mut h_nextn);

        let head_name = if mtp_g
            .tensors
            .iter()
            .any(|t| t.name == format!("blk.{il}.nextn.shared_head.output.weight"))
        {
            format!("blk.{il}.nextn.shared_head.output.weight")
        } else if mtp_g.tensors.iter().any(|t| t.name == "output.weight") {
            "output.weight".to_string()
        } else {
            "output.weight".to_string()
        };
        let out_g = if mtp_g.tensors.iter().any(|t| t.name == head_name) {
            mtp_g
        } else if trunk_g.tensors.iter().any(|t| t.name == "output.weight") {
            trunk_g
        } else {
            trunk_g
        };
        let actual_name = if out_g.tensors.iter().any(|t| t.name == head_name) {
            head_name.as_str()
        } else if out_g.tensors.iter().any(|t| t.name == "output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };

        let mut logits = vec![0.0f32; vocab];
        let mut w_row = vec![0.0f32; e];
        for r in 0..vocab {
            dequant_gguf_row_f32(out_g, actual_name, r, e, &mut w_row)?;
            logits[r] = h_nextn.iter().zip(&w_row).map(|(&a, &b)| a * b).sum();
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layernorm_vs_rmsnorm_subtracts_mean() {
        // Constant shifted vector [10, 12, 10, 12]: mean=11, centered=[-1, 1, -1, 1], std=1
        let x = [10.0f32, 12.0, 10.0, 12.0];
        let w = [1.0f32; 4];
        let mut ln = [0.0f32; 4];
        let mut rms = [0.0f32; 4];
        layernorm_slice(&x, &w, 1e-5, &mut ln);
        rmsnorm_slice(&x, &w, 1e-5, &mut rms);
        assert!((ln[0] + 1.0).abs() < 1e-4);
        assert!((ln[1] - 1.0).abs() < 1e-4);
        assert!(rms[0] > 0.8 && rms[1] > 0.9);
    }

    #[test]
    fn parse_real_nano_and_lightning_gguf_configs_if_present() {
        if let Ok(nano_p) = std::env::var("NEMOTRON_H_NANO_GGUF") {
            let nano = Path::new(&nano_p);
            if nano.exists() {
                let g = Gguf::open(nano).unwrap();
                let cfg = NemotronHConfig::from_gguf(&g).unwrap();
                assert_eq!(cfg.arch, "nemotron_h");
                assert_eq!(cfg.n_trunk_layers, 42);
                assert_eq!(cfg.n_embd, 3136);
                assert_eq!(cfg.n_attn_layers, 4);
                assert_eq!(cfg.n_mamba_layers, 21);
                assert!(!cfg.is_moe());
            }
        }
        if let Ok(light_p) = std::env::var("NEMOTRON_H_LIGHTNING_GGUF") {
            let light = Path::new(&light_p);
            if light.exists() {
                let g = Gguf::open(light).unwrap();
                let cfg = NemotronHConfig::from_gguf(&g).unwrap();
                assert_eq!(cfg.arch, "nemotron_h_moe");
                assert_eq!(cfg.n_trunk_layers, 52);
                assert!(cfg.has_inline_mtp);
                assert_eq!(cfg.mtp_layer_idx, Some(52));
                assert_eq!(cfg.n_embd, 2688);
                assert_eq!(cfg.n_expert, 128);
                assert_eq!(cfg.k_exp, 6);
                assert_eq!(cfg.n_ff_exp, 1856);
                assert_eq!(cfg.n_ff_sh, 3712);
            }
        }
    }

    #[test]
    fn discover_mtp_gguf_skips_unrelated_model_stem() {
        let dir = std::env::temp_dir().join(format!("lunatic_nh_mtp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let nano = dir.join("NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf");
        let light = dir.join("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf");
        let light_mtp = dir.join("mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf");
        std::fs::write(&nano, b"").unwrap();
        std::fs::write(&light, b"").unwrap();
        std::fs::write(&light_mtp, b"").unwrap();
        assert_eq!(discover_mtp_gguf(&nano), None);
        assert_eq!(discover_mtp_gguf(&light), Some(light_mtp));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
