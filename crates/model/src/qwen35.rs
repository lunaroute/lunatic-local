//! Unified Qwen 3.5 & Qwen 3.6 configuration (`qwen35` dense + `qwen35moe` MoE)
//! and pure-Rust F32 CPU reference oracle for verifying Vulkan kernels and GPU decode graphs.

use anyhow::{bail, Context, Result};
use gguf::{Gguf, GgufType, Value};
use quant::{dequant_row, fp8_e4m3_to_f32, Canonical};

#[derive(Debug, Clone, PartialEq)]
pub enum Qwen35Ffn {
    Dense {
        n_ff: u32,
    },
    Moe {
        n_expert: u32,
        n_expert_used: u32,
        n_ff_exp: u32,
        n_ff_shexp: u32,
        expert_weights_scale: f32,
        fused_gate_up: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    pub arch: String,          // "qwen35" or "qwen35moe"
    pub n_embd: u32,
    pub block_count: u32,      // trunk + nextn
    pub nextn_layers: u32,     // 0 or 1
    pub ffn: Qwen35Ffn,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    pub rope_dims: u32,
    pub rope_base: f32,
    pub rope_sections: [i32; 4],
    pub d_inner: u32,
    pub d_state: u32,
    pub conv_kernel: u32,
    pub n_group: u32,          // n_k_heads
    pub dt_rank: u32,          // n_v_heads
    pub is_recr: Vec<bool>,    // len = block_count
    pub vocab_size: u32,
    pub ctx_len: u32,
    pub tie_word_embeddings: bool,
}

impl Qwen35Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g
            .meta
            .get_str("general.architecture")
            .context("missing general.architecture")?;
        if arch != "qwen35" && arch != "qwen35moe" {
            bail!("unsupported architecture {arch:?}: expected qwen35 or qwen35moe");
        }
        let m = &g.meta;
        let key = |k: &str| format!("{arch}.{k}");
        let req = |k: &str| -> Result<u32> {
            m.get_u32(&key(k))
                .with_context(|| format!("missing {}", key(k)))
        };
        let has_tensor = |name: &str| g.tensors.iter().any(|t| t.name == name);

        let block_count = req("block_count")?;
        let nextn_layers = m.get_u32(&key("nextn_predict_layers")).unwrap_or(0);
        if block_count < nextn_layers {
            bail!("block_count {block_count} < nextn_layers {nextn_layers}");
        }
        let n_layer = block_count - nextn_layers;

        let head_dim = req("attention.key_length")?;
        let value_len = m.get_u32(&key("attention.value_length")).unwrap_or(head_dim);
        if head_dim != value_len {
            bail!("head_dim {head_dim} != value_len {value_len}");
        }

        let mut rope_sections = [11i32, 11, 10, 0];
        if let Some(Value::Arr(items)) = m.get(&key("rope.dimension_sections")) {
            for (i, v) in items.iter().take(4).enumerate() {
                rope_sections[i] = match v {
                    Value::I32(x) => *x,
                    Value::U32(x) => *x as i32,
                    Value::I64(x) => *x as i32,
                    Value::U64(x) => *x as i32,
                    _ => bail!("{}.rope.dimension_sections non-integer", arch),
                };
            }
        }

        let d_inner = req("ssm.inner_size")?;
        let d_state = req("ssm.state_size")?;
        let conv_kernel = req("ssm.conv_kernel")?;
        let n_group = req("ssm.group_count")?;
        let dt_rank = req("ssm.time_step_rank")?;
        if d_inner != dt_rank * d_state {
            bail!("ssm.inner_size {d_inner} != dt_rank {dt_rank} * d_state {d_state}");
        }

        // Explicit `attention.recurrent_layers` mask if present; else `(i < n_layer) && (i+1) % interval != 0`.
        let is_recr = if let Some(mut v) = m.get_bool_array(&key("attention.recurrent_layers")) {
            v.resize(block_count as usize, false);
            for i in n_layer as usize..block_count as usize {
                v[i] = false;
            }
            v
        } else {
            let interval = m.get_u32(&key("full_attention_interval")).unwrap_or(4).max(1);
            (0..block_count)
                .map(|i| i < n_layer && (i + 1) % interval != 0)
                .collect()
        };

        let ffn = if arch == "qwen35moe" {
            let n_expert = req("expert_count")?;
            let n_expert_used = req("expert_used_count")?;
            let n_ff_exp = m
                .get_u32(&key("expert_feed_forward_length"))
                .or_else(|| m.get_u32_array(&key("expert_feed_forward_length")).and_then(|v| v.first().copied()))
                .with_context(|| format!("missing {}", key("expert_feed_forward_length")))?;
            let n_ff_shexp = m
                .get_u32(&key("expert_shared_feed_forward_length"))
                .unwrap_or(n_ff_exp);
            let expert_weights_scale = m.get_f32(&key("expert_weights_scale")).unwrap_or(1.0);
            let fused_gate_up = has_tensor("blk.0.ffn_gate_up_exps.weight")
                && !has_tensor("blk.0.ffn_gate_exps.weight");
            Qwen35Ffn::Moe {
                n_expert,
                n_expert_used,
                n_ff_exp,
                n_ff_shexp,
                expert_weights_scale,
                fused_gate_up,
            }
        } else {
            Qwen35Ffn::Dense {
                n_ff: req("feed_forward_length")?,
            }
        };

        let tie_word_embeddings = !has_tensor("output.weight");
        let vocab_size = g
            .tensors
            .iter()
            .find(|t| t.name == "output.weight" || t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as u32)
            .context("cannot determine vocab_size")?;

        Ok(Self {
            arch: arch.to_string(),
            n_embd: req("embedding_length")?,
            block_count,
            nextn_layers,
            ffn,
            head_count: req("attention.head_count")?,
            head_count_kv: req("attention.head_count_kv")?,
            head_dim,
            rms_eps: m.get_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6),
            rope_dims: req("rope.dimension_count")?,
            rope_base: m.get_f32(&key("rope.freq_base")).unwrap_or(10_000_000.0),
            rope_sections,
            d_inner,
            d_state,
            conv_kernel,
            n_group,
            dt_rank,
            is_recr,
            vocab_size,
            ctx_len: m.get_u32(&key("context_length")).unwrap_or(262_144),
            tie_word_embeddings,
        })
    }

    pub fn n_layer(&self) -> u32 {
        self.block_count - self.nextn_layers
    }

    pub fn is_moe(&self) -> bool {
        matches!(self.ffn, Qwen35Ffn::Moe { .. })
    }

    pub fn has_mtp_block(&self) -> bool {
        self.nextn_layers > 0
    }

    pub fn n_gdn(&self) -> u32 {
        self.is_recr[..self.n_layer() as usize]
            .iter()
            .filter(|&&b| b)
            .count() as u32
    }

    pub fn n_attn(&self) -> u32 {
        self.n_layer() - self.n_gdn()
    }

    pub fn key_dim(&self) -> u32 {
        self.d_state * self.n_group
    }

    pub fn val_dim(&self) -> u32 {
        self.d_inner
    }

    pub fn conv_dim(&self) -> u32 {
        2 * self.key_dim() + self.val_dim()
    }

    pub fn output_weight_name(&self) -> &'static str {
        if self.tie_word_embeddings {
            "token_embd.weight"
        } else {
            "output.weight"
        }
    }
}

// ---- Pure-Rust F32 CPU reference oracle (both dense `qwen35` and MoE `qwen35moe`) ----

pub struct Qwen35CpuState {
    pub gdn_state: Vec<Vec<f32>>,  // [n_gdn][nv * d_state * d_state], st[j * d_state + i] = S[i][j]
    pub gdn_conv: Vec<Vec<f32>>,   // [n_gdn][(conv_kernel - 1) * conv_dim]
    pub kv_k: Vec<Vec<Vec<f32>>>,  // [n_attn][pos][n_kv * hd]
    pub kv_v: Vec<Vec<Vec<f32>>>,  // [n_attn][pos][n_kv * hd]
}

impl Qwen35CpuState {
    pub fn new(cfg: &Qwen35Config) -> Self {
        let n_gdn = cfg.n_gdn() as usize;
        let n_attn = cfg.n_attn() as usize;
        let nv = cfg.dt_rank as usize;
        let ds = cfg.d_state as usize;
        let cd = cfg.conv_dim() as usize;
        let ck = cfg.conv_kernel as usize;
        Self {
            gdn_state: vec![vec![0.0f32; nv * ds * ds]; n_gdn],
            gdn_conv: vec![vec![0.0f32; (ck - 1) * cd]; n_gdn],
            kv_k: vec![Vec::new(); n_attn],
            kv_v: vec![Vec::new(); n_attn],
        }
    }
}

fn find_tensor<'a>(g: &'a Gguf, name: &str) -> Result<&'a gguf::TensorInfo> {
    g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing tensor {name}"))
}

/// Scalar companion `<stem>.scale` for an `NVFP4` GGUF weight (`None` for other types / no companion).
pub fn nvfp4_weight_scale(g: &Gguf, weight_name: &str) -> Result<Option<f32>> {
    let Some(t) = g.tensors.iter().find(|t| t.name == weight_name) else {
        return Ok(None);
    };
    if t.ty != Some(GgufType::Nvfp4) {
        return Ok(None);
    }
    let scale = companion_scales(g, weight_name, GgufType::Nvfp4)?.and_then(|v| v.first().copied());
    if let Some(s) = scale {
        anyhow::ensure!(s.is_finite(), "{weight_name}: non-finite NVFP4 scale {s}");
    }
    Ok(scale)
}

/// Per-expert `[n_expert]` F32 companion `<stem>.scale` values for an `NVFP4` 3D expert tensor.
/// Returns `Ok(None)` when the tensor is not `NVFP4`, has no companion `.scale`, or all scales are `1.0`.
pub fn nvfp4_expert_scales(g: &Gguf, weight_name: &str, n_expert: usize) -> Result<Option<Vec<f32>>> {
    let Some(t) = g.tensors.iter().find(|t| t.name == weight_name) else {
        return Ok(None);
    };
    if t.ty != Some(GgufType::Nvfp4) {
        return Ok(None);
    }
    let Some(mut v) = companion_scales(g, weight_name, GgufType::Nvfp4)? else {
        return Ok(None);
    };
    if v.is_empty() {
        return Ok(None);
    }
    for &s in &v {
        anyhow::ensure!(s.is_finite(), "{weight_name}: non-finite NVFP4 expert scale {s}");
    }
    if v.len() == 1 {
        v.resize(n_expert, v[0]);
    } else {
        anyhow::ensure!(
            v.len() == n_expert,
            "{weight_name}: NVFP4 companion .scale length {} does not match n_expert={n_expert}",
            v.len()
        );
    }
    if v.iter().all(|&s| s == 1.0) {
        return Ok(None);
    }
    Ok(Some(v))
}

/// F32 companion `<stem>.scale` values for `NVFP4` / `F8_E4M3` GGUF tensors (`None` for other types).
fn companion_scales(g: &Gguf, weight_name: &str, ty: GgufType) -> Result<Option<Vec<f32>>> {
    if ty != GgufType::Nvfp4 && ty != GgufType::F8E4m3 {
        return Ok(None);
    }
    let mut sname = weight_name.strip_suffix(".weight").map(|s| format!("{s}.scale"));
    if !sname.as_deref().is_some_and(|s| g.tensors.iter().any(|t| t.name == s)) {
        let alt = format!("{weight_name}.scale");
        sname = g.tensors.iter().any(|t| t.name == alt).then_some(alt);
    }
    let Some(sname) = sname else { return Ok(None) };
    let b = g.tensor_bytes(&sname)?;
    Ok(Some((0..b.len() / 4).map(|i| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap())).collect()))
}

/// Row byte stride and optional canonical decoder (`None` = raw `F8_E4M3`, one byte per element).
fn row_layout(ty: GgufType, k: usize, name: &str) -> Result<(Option<Canonical>, usize)> {
    if ty == GgufType::F8E4m3 {
        return Ok((None, k));
    }
    let canon = Canonical::from_ggml(ty).with_context(|| format!("non-canonical ty for {name}"))?;
    Ok((Some(canon), (k / canon.block_elems() as usize) * canon.block_bytes() as usize))
}

fn decode_row(canon: Option<Canonical>, src: &[u8], scale: f32, out: &mut [f32]) -> Result<()> {
    match canon {
        Some(c) => {
            dequant_row(c, src, out);
            if scale != 1.0 {
                for v in out.iter_mut() {
                    *v *= scale;
                }
            }
        }
        None => {
            if src.len() < out.len() {
                bail!("truncated F8_E4M3 row: {} < {}", src.len(), out.len());
            }
            for (o, &b) in out.iter_mut().zip(src) {
                *o = fp8_e4m3_to_f32(b) * scale;
            }
        }
    }
    Ok(())
}

fn read_1d_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = find_tensor(g, name)?;
    let ty = t.ty.with_context(|| format!("unsupported ty for {name}"))?;
    let n: usize = t.dims.iter().map(|&d| d as usize).product();
    let (canon, _) = row_layout(ty, n, name)?;
    let scale = companion_scales(g, name, ty)?.and_then(|v| v.first().copied()).unwrap_or(1.0);
    let mut out = vec![0.0f32; n];
    decode_row(canon, g.tensor_bytes(name)?, scale, &mut out)?;
    Ok(out)
}

fn matvec_2d(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let t = find_tensor(g, name)?;
    let ty = t.ty.with_context(|| format!("unsupported ty for {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let (canon, row_bytes) = row_layout(ty, k, name)?;
    let scale = companion_scales(g, name, ty)?.and_then(|v| v.first().copied()).unwrap_or(1.0);
    let raw = g.tensor_bytes(name)?;
    let mut row_f32 = vec![0.0f32; k];
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        decode_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], scale, &mut row_f32)?;
        let mut s = 0.0f64;
        for j in 0..k {
            s += row_f32[j] as f64 * x[j] as f64;
        }
        out[r] = s as f32;
    }
    Ok(out)
}

fn matvec_expert(g: &Gguf, name: &str, eid: usize, x: &[f32]) -> Result<Vec<f32>> {
    let t = find_tensor(g, name)?;
    let ty = t.ty.with_context(|| format!("unsupported ty for {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let (canon, row_bytes) = row_layout(ty, k, name)?;
    let scales = companion_scales(g, name, ty)?;
    let scale = scales
        .as_ref()
        .map(|v| if v.len() == 1 { v[0] } else { v.get(eid).copied().unwrap_or(1.0) })
        .unwrap_or(1.0);
    let raw = g.tensor_bytes(name)?;
    let exp_off = eid * rows * row_bytes;
    let mut row_f32 = vec![0.0f32; k];
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let off = exp_off + r * row_bytes;
        decode_row(canon, &raw[off..off + row_bytes], scale, &mut row_f32)?;
        let mut s = 0.0f64;
        for j in 0..k {
            s += row_f32[j] as f64 * x[j] as f64;
        }
        out[r] = s as f32;
    }
    Ok(out)
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = ((ss / x.len() as f64) + eps as f64).sqrt().recip() as f32;
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn softplus(v: f32) -> f32 {
    if v > 20.0 { v } else { (1.0 + v.exp()).ln() }
}

fn apply_partial_neox_rope(v: &mut [f32], pos: u32, n_rot: usize, base: f32) {
    let half = n_rot / 2;
    for pair in 0..half {
        let freq = (base as f64).powf(-2.0 * pair as f64 / n_rot as f64);
        let ang = pos as f64 * freq;
        let (s, c) = (ang.sin(), ang.cos());
        let x0 = v[pair] as f64;
        let x1 = v[pair + half] as f64;
        v[pair] = (x0 * c - x1 * s) as f32;
        v[pair + half] = (x0 * s + x1 * c) as f32;
    }
}

/// Pure-Rust F32 single-token forward oracle matching `llama.cpp` `qwen35.cpp` / `qwen35moe.cpp`.
pub fn qwen35_cpu_step(
    g: &Gguf,
    cfg: &Qwen35Config,
    st: &mut Qwen35CpuState,
    tok: u32,
    pos: u32,
) -> Result<Vec<f32>> {
    let e = cfg.n_embd as usize;
    let te = find_tensor(g, "token_embd.weight")?;
    let te_ty = te.ty.context("emb ty")?;
    let (canon, row_bytes) = row_layout(te_ty, e, "token_embd.weight")?;
    let te_scale = companion_scales(g, "token_embd.weight", te_ty)?.and_then(|v| v.first().copied()).unwrap_or(1.0);
    let raw = g.tensor_bytes("token_embd.weight")?;
    let mut h = vec![0.0f32; e];
    decode_row(canon, &raw[tok as usize * row_bytes..(tok as usize + 1) * row_bytes], te_scale, &mut h)?;

    let mut gdn_idx = 0usize;
    let mut attn_idx = 0usize;
    let ds = cfg.d_state as usize;
    let nk = cfg.n_group as usize;
    let nv = cfg.dt_rank as usize;
    let kd = cfg.key_dim() as usize;
    let cd = cfg.conv_dim() as usize;
    let ck = cfg.conv_kernel as usize;
    let hd = cfg.head_dim as usize;
    let nh = cfg.head_count as usize;
    let nkv = cfg.head_count_kv as usize;

    for il in 0..cfg.n_layer() as usize {
        let pfx = |s: &str| format!("blk.{il}.{s}");
        let an_w = read_1d_f32(g, &pfx("attn_norm.weight"))?;
        let xn = rms_norm(&h, &an_w, cfg.rms_eps);

        let sub = if cfg.is_recr[il] {
            let gi = gdn_idx;
            gdn_idx += 1;
            let (qkv_raw, z) = if find_tensor(g, &pfx("attn_qkv_gate.weight")).is_ok() {
                let mut qz = matvec_2d(g, &pfx("attn_qkv_gate.weight"), &xn)?;
                let z = qz.split_off(cd);
                (qz, z)
            } else {
                (matvec_2d(g, &pfx("attn_qkv.weight"), &xn)?, matvec_2d(g, &pfx("attn_gate.weight"), &xn)?)
            };
            let (beta_raw, alpha) = if find_tensor(g, &pfx("ssm_beta_alpha.weight")).is_ok() {
                let mut ba = matvec_2d(g, &pfx("ssm_beta_alpha.weight"), &xn)?;
                let alpha = ba.split_off(nv);
                (ba, alpha)
            } else {
                (matvec_2d(g, &pfx("ssm_beta.weight"), &xn)?, matvec_2d(g, &pfx("ssm_alpha.weight"), &xn)?)
            };
            let dt = read_1d_f32(g, &pfx("ssm_dt.bias"))?;
            let ssm_a = read_1d_f32(g, &pfx("ssm_a"))?;
            let conv_w = read_1d_f32(g, &pfx("ssm_conv1d.weight"))?;
            let ssm_norm = read_1d_f32(g, &pfx("ssm_norm.weight"))?;

            // Depthwise causal conv1d + SiLU (GGUF ssm_conv1d.weight is [ck, cd])
            let mut conv_out = vec![0.0f32; cd];
            let hist = &mut st.gdn_conv[gi];
            for ch in 0..cd {
                let mut acc = 0.0f32;
                for k in 0..ck - 1 {
                    acc += hist[k * cd + ch] * conv_w[ch * ck + k];
                }
                acc += qkv_raw[ch] * conv_w[ch * ck + (ck - 1)];
                conv_out[ch] = silu(acc);
            }
            for k in 0..ck - 2 {
                let (dst, src) = hist.split_at_mut((k + 1) * cd);
                dst[k * cd..(k + 1) * cd].copy_from_slice(&src[..cd]);
            }
            hist[(ck - 2) * cd..(ck - 1) * cd].copy_from_slice(&qkv_raw);

            // L2-norm Q and K per head
            for hk in 0..nk {
                for base in [hk * ds, kd + hk * ds] {
                    let ss: f64 = conv_out[base..base + ds].iter().map(|&v| (v as f64) * (v as f64)).sum();
                    let inv = (ss + cfg.rms_eps as f64).sqrt().recip() as f32;
                    for d in 0..ds {
                        conv_out[base + d] *= inv;
                    }
                }
            }

            // DeltaNet recurrence
            let scale = (ds as f32).sqrt().recip();
            let mut gdn_out = vec![0.0f32; nv * ds];
            let state = &mut st.gdn_state[gi];
            for hv in 0..nv {
                let hk = hv % nk;
                let decay = (ssm_a[hv] * softplus(alpha[hv] + dt[hv])).exp();
                let beta = 1.0 / (1.0 + (-beta_raw[hv]).exp());
                let qh = &conv_out[hk * ds..(hk + 1) * ds];
                let kh = &conv_out[kd + hk * ds..kd + (hk + 1) * ds];
                let vh = &conv_out[2 * kd + hv * ds..2 * kd + (hv + 1) * ds];
                let sb = hv * ds * ds;
                for j in 0..ds {
                    let row = &mut state[sb + j * ds..sb + (j + 1) * ds];
                    let mut dot_k = 0.0f64;
                    for i in 0..ds {
                        row[i] *= decay;
                        dot_k += row[i] as f64 * kh[i] as f64;
                    }
                    let delta = (vh[j] - dot_k as f32) * beta;
                    let mut dot_q = 0.0f64;
                    for i in 0..ds {
                        row[i] += kh[i] * delta;
                        dot_q += row[i] as f64 * qh[i] as f64;
                    }
                    gdn_out[hv * ds + j] = (dot_q as f32) * scale;
                }
                // Gated RMSNorm per value head
                let normed = rms_norm(&gdn_out[hv * ds..(hv + 1) * ds], &ssm_norm, cfg.rms_eps);
                for j in 0..ds {
                    gdn_out[hv * ds + j] = normed[j] * silu(z[hv * ds + j]);
                }
            }
            matvec_2d(g, &pfx("ssm_out.weight"), &gdn_out)?
        } else {
            let ai = attn_idx;
            attn_idx += 1;
            let qg = matvec_2d(g, &pfx("attn_q.weight"), &xn)?;
            let mut k = matvec_2d(g, &pfx("attn_k.weight"), &xn)?;
            let v = matvec_2d(g, &pfx("attn_v.weight"), &xn)?;
            let qnw = read_1d_f32(g, &pfx("attn_q_norm.weight"))?;
            let knw = read_1d_f32(g, &pfx("attn_k_norm.weight"))?;
            let mut q = vec![0.0f32; nh * hd];
            let mut gate = vec![0.0f32; nh * hd];
            for h_i in 0..nh {
                let qn = rms_norm(&qg[h_i * 2 * hd..h_i * 2 * hd + hd], &qnw, cfg.rms_eps);
                q[h_i * hd..(h_i + 1) * hd].copy_from_slice(&qn);
                apply_partial_neox_rope(&mut q[h_i * hd..(h_i + 1) * hd], pos, cfg.rope_dims as usize, cfg.rope_base);
                gate[h_i * hd..(h_i + 1) * hd].copy_from_slice(&qg[h_i * 2 * hd + hd..(h_i + 1) * 2 * hd]);
            }
            for kh in 0..nkv {
                let kn = rms_norm(&k[kh * hd..(kh + 1) * hd], &knw, cfg.rms_eps);
                k[kh * hd..(kh + 1) * hd].copy_from_slice(&kn);
                apply_partial_neox_rope(&mut k[kh * hd..(kh + 1) * hd], pos, cfg.rope_dims as usize, cfg.rope_base);
            }
            st.kv_k[ai].push(k);
            st.kv_v[ai].push(v);
            let t_len = st.kv_k[ai].len();
            let gqa = nh / nkv;
            let scale = (hd as f64).sqrt().recip();
            let mut attn_out = vec![0.0f32; nh * hd];
            for h_i in 0..nh {
                let kh = h_i / gqa;
                let mut scores = vec![0.0f64; t_len];
                let mut mx = f64::NEG_INFINITY;
                for p in 0..t_len {
                    let mut d = 0.0f64;
                    for j in 0..hd {
                        d += q[h_i * hd + j] as f64 * st.kv_k[ai][p][kh * hd + j] as f64;
                    }
                    scores[p] = d * scale;
                    mx = mx.max(scores[p]);
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    denom += *s;
                }
                for j in 0..hd {
                    let mut acc = 0.0f64;
                    for p in 0..t_len {
                        acc += (scores[p] / denom) * st.kv_v[ai][p][kh * hd + j] as f64;
                    }
                    let gsig = 1.0 / (1.0 + (-gate[h_i * hd + j]).exp());
                    attn_out[h_i * hd + j] = acc as f32 * gsig;
                }
            }
            matvec_2d(g, &pfx("attn_output.weight"), &attn_out)?
        };

        for i in 0..e {
            h[i] += sub[i];
        }
        let pn_w = read_1d_f32(g, &pfx("post_attention_norm.weight"))?;
        let fn_x = rms_norm(&h, &pn_w, cfg.rms_eps);

        let ffn_out = match cfg.ffn {
            Qwen35Ffn::Dense { .. } => {
                let fg = matvec_2d(g, &pfx("ffn_gate.weight"), &fn_x)?;
                let fu = matvec_2d(g, &pfx("ffn_up.weight"), &fn_x)?;
                let mid: Vec<f32> = fg.iter().zip(fu.iter()).map(|(&a, &b)| silu(a) * b).collect();
                matvec_2d(g, &pfx("ffn_down.weight"), &mid)?
            }
            Qwen35Ffn::Moe { n_expert_used, n_ff_exp, expert_weights_scale, fused_gate_up, .. } => {
                let logits = matvec_2d(g, &pfx("ffn_gate_inp.weight"), &fn_x)?;
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f64> = logits.iter().map(|&v| ((v - mx) as f64).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                let mut pairs: Vec<(usize, f64)> = exps.iter().enumerate().map(|(i, &v)| (i, v / sum_e)).collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                pairs.truncate(n_expert_used as usize);
                let top_sum: f64 = pairs.iter().map(|p| p.1).sum();

                let mut acc = vec![0.0f32; e];
                for &(eid, pw) in &pairs {
                    let rw = (pw / top_sum) as f32 * expert_weights_scale;
                    let mid: Vec<f32> = if fused_gate_up {
                        let gu = matvec_expert(g, &pfx("ffn_gate_up_exps.weight"), eid, &fn_x)?;
                        let nf = n_ff_exp as usize;
                        (0..nf).map(|i| silu(gu[i]) * gu[nf + i]).collect()
                    } else {
                        let fg = matvec_expert(g, &pfx("ffn_gate_exps.weight"), eid, &fn_x)?;
                        let fu = matvec_expert(g, &pfx("ffn_up_exps.weight"), eid, &fn_x)?;
                        fg.iter().zip(fu.iter()).map(|(&a, &b)| silu(a) * b).collect()
                    };
                    let dn = matvec_expert(g, &pfx("ffn_down_exps.weight"), eid, &mid)?;
                    for i in 0..e {
                        acc[i] += dn[i] * rw;
                    }
                }
                if find_tensor(g, &pfx("ffn_up_shexp.weight")).is_ok() {
                    let sg = matvec_2d(g, &pfx("ffn_gate_shexp.weight"), &fn_x)?;
                    let su = matvec_2d(g, &pfx("ffn_up_shexp.weight"), &fn_x)?;
                    let smid: Vec<f32> = sg.iter().zip(su.iter()).map(|(&a, &b)| silu(a) * b).collect();
                    let sdn = matvec_2d(g, &pfx("ffn_down_shexp.weight"), &smid)?;
                    let g_w = read_1d_f32(g, &pfx("ffn_gate_inp_shexp.weight"))?;
                    let dot: f32 = fn_x.iter().zip(g_w.iter()).map(|(&a, &b)| a * b).sum();
                    let sh_gate = 1.0 / (1.0 + (-dot).exp());
                    for i in 0..e {
                        acc[i] += sdn[i] * sh_gate;
                    }
                }
                acc
            }
        };

        for i in 0..e {
            h[i] += ffn_out[i];
        }
    }

    let on_w = read_1d_f32(g, "output_norm.weight")?;
    let hn = rms_norm(&h, &on_w, cfg.rms_eps);
    matvec_2d(g, cfg.output_weight_name(), &hn)
}

/// Index `i` of a `blk.{i}.nextn.eh_proj.weight` tensor with hidden dims `[2 * embd, embd]`
/// (the MTP block signature used by both inline trunks and external `mtp-*.gguf` donors).
fn find_qwen35_mtp_block_in(tensors: &[gguf::TensorInfo], embd: u32) -> Option<usize> {
    let want = [2 * embd as u64, embd as u64];
    tensors.iter().find_map(|t| {
        let rest = t.name.strip_prefix("blk.")?;
        let (idx, tail) = rest.split_once('.')?;
        if tail != "nextn.eh_proj.weight" || t.dims.len() != 2 || t.dims[0] != want[0] || t.dims[1] != want[1] {
            return None;
        }
        idx.parse::<usize>().ok()
    })
}

/// [`find_qwen35_mtp_block_in`] for an opened GGUF.
pub fn find_qwen35_mtp_block(g: &Gguf, embd: u32) -> Option<usize> {
    find_qwen35_mtp_block_in(&g.tensors, embd)
}

/// All external Qwen3.5 MTP donor candidates (`*mtp*.gguf` sibling or `MTP/`, sorted) whose header
/// carries a `blk.*.nextn.eh_proj.weight` matching `embd` (header-only check). The Vulkan engine
/// tries them in order and skips one that fails to open / is not a dense FFN block.
pub fn discover_qwen35_external_mtp_candidates(
    model_path: &std::path::Path,
    embd: u32,
) -> Vec<std::path::PathBuf> {
    let Some(dir) = model_path.parent() else { return Vec::new() };
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    for sd in [dir.to_path_buf(), dir.join("MTP")] {
        let Ok(rd) = std::fs::read_dir(&sd) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if p == model_path {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else { continue };
            if name.starts_with(".lunatic-") {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            if lower.contains("mtp") && lower.ends_with(".gguf") {
                cands.push(p);
            }
        }
    }
    cands.sort();
    cands
        .into_iter()
        .filter(|p| {
            Gguf::open_header_only(p)
                .map(|(_, ts, _)| find_qwen35_mtp_block_in(&ts, embd).is_some())
                .unwrap_or(false)
        })
        .collect()
}

/// First of [`discover_qwen35_external_mtp_candidates`] (CUDA rule in `crates/cuda/src/qwen35.rs`).
pub fn discover_qwen35_external_mtp(model_path: &std::path::Path, embd: u32) -> Option<std::path::PathBuf> {
    discover_qwen35_external_mtp_candidates(model_path, embd).into_iter().next()
}

/// Footprint of the auto-discovered external Qwen3.5/3.8 MTP donor: `(path, block index, bytes)`
/// where `bytes` is the donor's `blk.{mi}.*` nextn block — what the Vulkan engine uploads into
/// VRAM (the donor's `token_embd`/`output` are never uploaded).
pub fn external_mtp_footprint(
    model_path: &std::path::Path,
    embd: u32,
) -> Option<(std::path::PathBuf, usize, u64)> {
    for p in discover_qwen35_external_mtp_candidates(model_path, embd) {
        let Ok((_, tensors, _)) = Gguf::open_header_only(&p) else { continue };
        let Some(mi) = find_qwen35_mtp_block_in(&tensors, embd) else { continue };
        let pfx = format!("blk.{mi}.");
        // Same dense-FFN check the engine makes before it takes a donor.
        if !tensors.iter().any(|t| t.name == format!("{pfx}ffn_gate.weight")) {
            continue;
        }
        let bytes = tensors
            .iter()
            .filter(|t| t.name.starts_with(&pfx))
            .map(|t| t.nbytes)
            .sum();
        return Some((p, mi, bytes));
    }
    None
}

#[cfg(test)]
mod external_mtp_tests {
    use super::*;

    /// Minimal GGUF v3 header + tensor table (header-only reads need no data section).
    fn write_gguf(path: &std::path::Path, tensors: &[(&str, Vec<u64>, u32)]) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
        for (name, dims, ty) in tensors {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn find_mtp_block_matches_dims() {
        let dir = std::env::temp_dir().join(format!("q35_mtp_block_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.gguf");
        write_gguf(&p, &[("blk.64.nextn.eh_proj.weight", vec![2048, 1024], 0)]);
        let (_, ts, _) = Gguf::open_header_only(&p).unwrap();
        assert_eq!(find_qwen35_mtp_block_in(&ts, 1024), Some(64));
        assert_eq!(find_qwen35_mtp_block_in(&ts, 512), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discover_picks_matching_donor() {
        let dir = std::env::temp_dir().join(format!("q35_mtp_disc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let trunk = dir.join("Qwen3.8-27B-NVFP4.gguf");
        write_gguf(&trunk, &[("blk.0.attn_q.weight", vec![5120, 5120], 0)]);
        write_gguf(&dir.join("mtp-a-bogus.gguf"), &[("blk.64.nextn.eh_proj.weight", vec![10, 10], 0)]);
        write_gguf(&dir.join("mtp-b-good.gguf"), &[("blk.64.nextn.eh_proj.weight", vec![10240, 5120], 0)]);
        assert_eq!(discover_qwen35_external_mtp(&trunk, 5120), Some(dir.join("mtp-b-good.gguf")));
        assert_eq!(discover_qwen35_external_mtp(&trunk, 998), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn candidates_try_next_and_footprint_skips_a_non_dense_donor() {
        let dir = std::env::temp_dir().join(format!("q35_mtp_cands_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let trunk = dir.join("Qwen3.8-27B-NVFP4.gguf");
        write_gguf(&trunk, &[("blk.0.attn_q.weight", vec![5120, 5120], 0)]);
        // Header-matching eh_proj but no dense FFN tensors: the engine must skip it.
        write_gguf(
            &dir.join("mtp-a-bogus.gguf"),
            &[("blk.64.nextn.eh_proj.weight", vec![10240, 5120], 0)],
        );
        write_gguf(
            &dir.join("mtp-b-good.gguf"),
            &[
                ("blk.64.nextn.eh_proj.weight", vec![10240, 5120], 0),
                ("blk.64.ffn_gate.weight", vec![5120, 1024], 0),
            ],
        );
        let cands = discover_qwen35_external_mtp_candidates(&trunk, 5120);
        assert_eq!(cands, vec![dir.join("mtp-a-bogus.gguf"), dir.join("mtp-b-good.gguf")]);
        let (p, mi, bytes) = external_mtp_footprint(&trunk, 5120).unwrap();
        assert_eq!((p, mi), (dir.join("mtp-b-good.gguf"), 64));
        assert_eq!(bytes, (10240u64 * 5120 + 5120 * 1024) * 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn footprint_counts_only_the_donor_block() {
        let dir = std::env::temp_dir().join(format!("q35_mtp_fp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let trunk = dir.join("Qwen3.8-27B-NVFP4.gguf");
        write_gguf(&trunk, &[("blk.0.attn_q.weight", vec![5120, 5120], 0)]);
        let donor = dir.join("mtp-donor.gguf");
        write_gguf(
            &donor,
            &[
                ("blk.64.nextn.eh_proj.weight", vec![10240, 5120], 0),
                ("blk.64.attn_q.weight", vec![5120, 5120], 0),
                ("blk.64.ffn_gate.weight", vec![5120, 1024], 0),
                ("token_embd.weight", vec![100, 100], 0),
                ("output.weight", vec![100, 100], 0),
            ],
        );
        let (p, mi, bytes) = external_mtp_footprint(&trunk, 5120).unwrap();
        assert_eq!((p, mi), (donor, 64));
        assert_eq!(bytes, (10240u64 * 5120 + 5120 * 5120 + 5120 * 1024) * 4);
        assert_eq!(external_mtp_footprint(&trunk, 998), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
