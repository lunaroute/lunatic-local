//! Configuration parser and verified Mamba-2 SSM kernel foundation for
//! `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (`nemo_speechlm`: `nemotron_h` 52L Hybrid
//! Mamba-2 + MoE + Attention backbone + 32L Transformer ASR audio encoder + Diarization).

use anyhow::{bail, Context, Result};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronHBlock {
    Mamba,
    Moe,
    Attention,
    Mlp,
}

#[derive(Debug, Clone)]
pub struct Nemotron35TranscribeConfig {
    // 32-layer Transformer ASR audio encoder
    pub audio_layers: usize,
    pub audio_dim: usize,
    pub audio_heads: usize,
    pub audio_inter: usize,
    pub num_mel_bins: usize,
    pub audio_subsampling_factor: usize,

    // 52-layer `nemotron_h` hybrid Mamba-2 + MoE + Attention LLM backbone
    pub hidden_size: usize,
    pub num_layers: usize,
    pub block_types: Vec<NemotronHBlock>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_intermediate_size: usize,
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state_size: usize,
    pub mamba_n_groups: usize,
    pub conv_kernel: usize,
    pub vocab_size: usize,
    pub audio_token_id: u32,
}

impl Nemotron35TranscribeConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        Self::from_json_str(&txt)
    }

    pub fn from_json_str(txt: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(txt).context("parse config.json")?;
        let mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        if mt != "nemo_speechlm" && mt != "nemotron3_5_transcribe" {
            bail!("expected model_type=\"nemo_speechlm\", got \"{mt}\"");
        }
        let tc = root
            .get("text_config")
            .or_else(|| root.get("llm_config"))
            .context("missing text_config / llm_config")?;
        let ac = root
            .get("audio_config")
            .and_then(|a| a.get("asr_config"))
            .context("missing audio_config.asr_config")?;

        let u = |v: &serde_json::Value, k: &str, def: usize| {
            v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(def)
        };

        let mut block_types = Vec::new();
        if let Some(arr) = tc.get("layers_block_type").and_then(|v| v.as_array()) {
            for item in arr {
                let s = item.as_str().unwrap_or("");
                block_types.push(match s {
                    "mamba" => NemotronHBlock::Mamba,
                    "moe" => NemotronHBlock::Moe,
                    "attention" => NemotronHBlock::Attention,
                    _ => NemotronHBlock::Mlp,
                });
            }
        }

        Ok(Self {
            audio_layers: u(ac, "num_hidden_layers", 32),
            audio_dim: u(ac, "hidden_size", 1280),
            audio_heads: u(ac, "num_attention_heads", 10),
            audio_inter: u(ac, "intermediate_size", 5120),
            num_mel_bins: u(ac, "num_mel_bins", 128),
            audio_subsampling_factor: u(ac, "subsampling_factor", 8),

            hidden_size: u(tc, "hidden_size", 2688),
            num_layers: if block_types.is_empty() { u(tc, "num_hidden_layers", 52) } else { block_types.len() },
            block_types,
            num_attention_heads: u(tc, "num_attention_heads", 32),
            num_key_value_heads: u(tc, "num_key_value_heads", 2),
            n_routed_experts: u(tc, "n_routed_experts", 128),
            num_experts_per_tok: u(tc, "num_experts_per_tok", 6),
            moe_intermediate_size: u(tc, "moe_intermediate_size", 1856),
            moe_shared_intermediate_size: u(tc, "moe_shared_expert_intermediate_size", 3712),
            mamba_num_heads: u(tc, "mamba_num_heads", 64),
            mamba_head_dim: u(tc, "mamba_head_dim", 64),
            ssm_state_size: u(tc, "ssm_state_size", 128),
            mamba_n_groups: u(tc, "n_groups", 8),
            conv_kernel: u(tc, "conv_kernel", 4),
            vocab_size: u(tc, "vocab_size", 131_072),
            audio_token_id: u(&root, "audio_token_id", 131_072) as u32,
        })
    }
}

/// CPU reference Mamba-2 single-token SSM step (`y = C @ s_new + D * x`, `s_new = exp(dt*A)*s + dt*B*x`).
pub fn mamba2_step_cpu(
    x: &[f32],
    b_vec: &[f32],
    c_vec: &[f32],
    dt: &[f32],
    a: &[f32],
    d_skip: &[f32],
    state: &mut [f32],
    h_heads: usize,
    p_dim: usize,
    n_state: usize,
    n_groups: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; h_heads * p_dim];
    let heads_per_group = h_heads / n_groups;
    for h in 0..h_heads {
        let g = h / heads_per_group;
        let da = (dt[h] * a[h]).exp();
        for p in 0..p_dim {
            let xp = x[h * p_dim + p];
            let st = &mut state[(h * p_dim + p) * n_state..(h * p_dim + p + 1) * n_state];
            let mut y = d_skip[h] * xp;
            for n in 0..n_state {
                let s = da * st[n] + (dt[h] * b_vec[g * n_state + n]) * xp;
                st[n] = s;
                y += s * c_vec[g * n_state + n];
            }
            out[h * p_dim + p] = y;
        }
    }
    out
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;
    use kernels::nemotron_asr::{nem_push, pipe_nem_op, NEM_OP_MAMBA2_STEP};
    use vk::{Gpu, Item};

    #[test]
    fn mamba2_gpu_step_matches_cpu_reference() -> Result<()> {
        let gpu = match Gpu::new() {
            Ok(g) => g,
            Err(e) if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() => return Err(e),
            Err(_) => return Ok(()),
        };
        #[cfg(not(target_os = "macos"))]
        if crate::cohere_asr_gpu::check_asr_device(&gpu).is_err() { return Ok(()); }
        let (h_heads, p_dim, n_state, n_groups) = (64usize, 64usize, 128usize, 8usize);
        let r#gen = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| ((((i + seed) * 2654435761) >> 16) as i16 as f32 / 32768.0) * scale).collect()
        };
        let x = r#gen(h_heads * p_dim, 1, 0.5);
        let b_vec = r#gen(n_groups * n_state, 2, 0.2);
        let c_vec = r#gen(n_groups * n_state, 3, 0.2);
        let dt: Vec<f32> = (0..h_heads).map(|i| 0.02 + 0.001 * i as f32).collect();
        let a: Vec<f32> = (0..h_heads).map(|i| -0.5 - 0.02 * i as f32).collect();
        let d_skip = r#gen(h_heads, 4, 1.0);
        let mut st_cpu = r#gen(h_heads * p_dim * n_state, 5, 0.1);
        let st_init = st_cpu.clone();

        let ref_y = mamba2_step_cpu(&x, &b_vec, &c_vec, &dt, &a, &d_skip, &mut st_cpu, h_heads, p_dim, n_state, n_groups);

        let mut dt_a_d = Vec::with_capacity(h_heads * 3);
        dt_a_d.extend_from_slice(&dt);
        dt_a_d.extend_from_slice(&a);
        dt_a_d.extend_from_slice(&d_skip);

        let b_x = gpu.alloc((x.len() * 4) as u64)?; gpu.write_buf(&b_x, bytemuck::cast_slice(&x))?;
        let b_b = gpu.alloc((b_vec.len() * 4) as u64)?; gpu.write_buf(&b_b, bytemuck::cast_slice(&b_vec))?;
        let b_c = gpu.alloc((c_vec.len() * 4) as u64)?; gpu.write_buf(&b_c, bytemuck::cast_slice(&c_vec))?;
        let b_p = gpu.alloc((dt_a_d.len() * 4) as u64)?; gpu.write_buf(&b_p, bytemuck::cast_slice(&dt_a_d))?;
        let b_s = gpu.alloc((st_init.len() * 4) as u64)?; gpu.write_buf(&b_s, bytemuck::cast_slice(&st_init))?;
        let b_o = gpu.alloc((ref_y.len() * 4) as u64)?;
        let b_d = gpu.alloc(64)?;

        let pipe = pipe_nem_op(&gpu, NEM_OP_MAMBA2_STEP, 64, &b_x, &b_b, &b_c, &b_p, &b_s, &b_o, &b_d)?;
        let pc = nem_push(h_heads as u32, p_dim as u32, n_state as u32, n_groups as u32, 0, 0, 0.0, 0.0);
        let cmd = gpu.record_items(&[Item::Dispatch3(&pipe, &pc, h_heads as u32, 1, 1, false)])?;
        let _ = gpu.submit_recorded(&cmd)?;

        let mut got_y = vec![0.0f32; ref_y.len()];
        gpu.read_buf(&b_o, bytemuck::cast_slice_mut(&mut got_y))?;
        let max_err = got_y.iter().zip(&ref_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "Mamba-2 GPU step max_err={max_err}");
        Ok(())
    }
}
