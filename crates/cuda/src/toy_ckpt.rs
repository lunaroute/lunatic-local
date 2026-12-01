//! Deterministic synthetic `Inkling2` / `Inkling2Loop` checkpoint generator for fast CPU & GPU tests.

use crate::config::{Inkling2Config, Inkling2LoopConfig, Inkling2MtpConfig, Inkling2TextConfig};
use crate::safetensors::write_safetensors;
use anyhow::Result;
use half::bf16;
use serde_json::json;
use std::path::Path;

pub fn e2m1_from_f32(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7;
    }
    let s = if x.is_sign_negative() { 0x8 } else { 0 };
    let a = x.abs();
    let m = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    s | m
}

pub fn e2m1_to_f32(c: u8) -> f32 {
    const TAB: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = TAB[(c & 7) as usize];
    if (c & 8) != 0 { -v } else { v }
}

pub fn e4m3_from_f32(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let bits = x.to_bits();
    let s = if (bits >> 31) != 0 { 0x80u8 } else { 0u8 };
    let a = x.abs();
    if a >= 448.0 {
        return s | 0x7e;
    }
    if a < 0.015625 {
        return s | ((a * 512.0).round_ties_even() as u8);
    }
    let mut e = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
    let sc = f32::from_bits(((127 + 3 - e) as u32) << 23);
    let mut q = (a * sc).round_ties_even() as i32;
    if q == 16 {
        e += 1;
        q = 8;
    }
    s | ((((e + 7) as u8) << 3) | ((q - 8) as u8))
}

pub fn e4m3_to_f32(c: u8) -> f32 {
    let e = ((c >> 3) & 15) as i32;
    let m = (c & 7) as u32;
    let sign = if (c & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    if e == 15 && m == 7 {
        return f32::NAN;
    }
    if e == 0 {
        return sign * (m as f32) * (1.0 / 512.0);
    }
    sign * f32::from_bits((((e - 7 + 127) as u32) << 23) | (m << 20))
}

pub fn pow2ceil(v: f32) -> f32 {
    let bits = v.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    if (bits & 0x007f_ffff) != 0 {
        e += 1;
    }
    if e >= 128 {
        return f32::INFINITY;
    }
    if e < -126 {
        return f32::MIN_POSITIVE;
    }
    f32::from_bits(((e + 127) as u32) << 23)
}

pub fn e8m0_from_pow2(s: f32) -> u8 {
    ((s.to_bits() >> 23) & 0xff) as u8
}

pub fn e8m0_to_f32(c: u8) -> f32 {
    if c == 0 {
        f32::from_bits(0x0040_0000)
    } else if c == 255 {
        f32::NAN
    } else {
        f32::from_bits((c as u32) << 23)
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / (1u32 << 24) as f32);
        (2.0 * u - 1.0) * scale
    }

    fn bf16_bytes(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&bf16::from_f32(self.next_f32(scale)).to_bits().to_le_bytes());
        }
        out
    }

    fn bf16_ones_jitter(&mut self, n: usize, jitter: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&bf16::from_f32(1.0 + self.next_f32(jitter)).to_bits().to_le_bytes());
        }
        out
    }

    fn f32_bytes(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&self.next_f32(scale).to_le_bytes());
        }
        out
    }
}

pub fn toy_inkling2_config(looped: bool, with_mtp: bool) -> Inkling2Config {
    let loop_config = looped.then_some(Inkling2LoopConfig {
        core_start: 2,
        core_end: 4,
        num_passes: 2,
        gate_rank: 16,
        is_varloop: false,
    });
    let num_visits = if looped { 8 } else { 6 };
    Inkling2Config {
        model_type: if looped { "inkling2_loop".into() } else { "inkling2".into() },
        eos_token_id: 250,
        image_token_id: 254,
        text: Inkling2TextConfig {
            model_max_length: 4096,
            hidden_size: 256,
            num_hidden_layers: 6,
            vocab_size: 320,
            unpadded_vocab_size: 260,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 128,
            q_bias: false,
            o_bias: false,
            log_scaling_n_floor: Some(64),
            log_scaling_alpha: 0.1,
            rms_norm_eps: 1e-6,
            pre_norm_pre_affine: false,
            final_norm_pre_affine: false,
            use_value_norm_no_gamma: true,
            qk_l2_clip_threshold: 22.627417,
            rel_l2_clip_threshold: 8.0,
            local_layer_ids: vec![0, 1, 2, 4],
            sconv_kernel_size: 4,
            final_logit_softcapping: 30.0,
            swa_head_dim: 128,
            swa_num_attention_heads: 4,
            swa_num_key_value_heads: 2,
            sliding_window_size: 64,
            n_layers_per_attn_res_block: 2,
            attn_res_normalize_values: true,
            n_routed_experts: 16,
            num_experts_per_tok: 8,
            n_shared_experts: 0,
            intermediate_size: 128,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            loop_config,
        },
        mtp: with_mtp.then_some(Inkling2MtpConfig {
            hidden_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 128,
            intermediate_size: 512,
            q_bias: false,
            o_bias: false,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            local_layer_ids: vec![0],
            sliding_window_size: 64,
            block_size: 8,
            markov_rank: 32,
            markov_head_type: "rnn_hidden".into(),
            target_layer_ids: vec![1, 3, 5, num_visits],
        }),
    }
}

fn make_nvfp4_expert_tensors(
    rng: &mut SplitMix64,
    experts: usize,
    rows: usize,
    cols: usize,
    scale: f32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut packed = Vec::with_capacity(experts * rows * (cols / 2));
    let mut scales = Vec::with_capacity(experts * rows * (cols / 16));
    let mut amaxes = Vec::with_capacity(experts * 4);
    let denom = 1536.0_f32;

    for _ in 0..experts {
        let mut raw = vec![0.0_f32; rows * cols];
        let mut amax = 1e-4_f32;
        for v in &mut raw {
            *v = rng.next_f32(scale);
            amax = amax.max(v.abs());
        }
        amaxes.extend_from_slice(&amax.to_le_bytes());
        let enc = 1536.0 / amax;
        for block in raw.chunks_exact(16) {
            let bmax = block.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
            let sb = e4m3_from_f32((bmax * enc / 6.0).min(448.0));
            scales.push(sb);
            let sv = e4m3_to_f32(sb) * (amax / 1536.0);
            let inv = if sv > 0.0 { 1.0 / sv } else { 0.0 };
            for pair in block.chunks_exact(2) {
                let lo = e2m1_from_f32(pair[0] * inv) & 0xF;
                let hi = e2m1_from_f32(pair[1] * inv) & 0xF;
                packed.push(lo | (hi << 4));
            }
        }
    }
    (packed, scales, amaxes, denom.to_le_bytes().to_vec())
}

fn make_mxfp8_expert_tensors(
    rng: &mut SplitMix64,
    experts: usize,
    rows: usize,
    cols: usize,
    scale: f32,
) -> (Vec<u8>, Vec<u8>) {
    let mut weights = Vec::with_capacity(experts * rows * cols);
    let mut scales = Vec::with_capacity(experts * rows * (cols / 32));
    for _ in 0..(experts * rows) {
        for _ in 0..(cols / 32) {
            let mut blk = [0.0_f32; 32];
            let mut bmax = 1e-6_f32;
            for v in &mut blk {
                *v = rng.next_f32(scale);
                bmax = bmax.max(v.abs());
            }
            let p2 = pow2ceil((bmax / 448.0).max(2.0_f32.powi(-120)));
            let ue = e8m0_from_pow2(p2);
            scales.push(ue);
            let inv = 1.0 / p2;
            for &v in &blk {
                weights.push(e4m3_from_f32(v * inv));
            }
        }
    }
    (weights, scales)
}

pub fn write_toy_checkpoint(dir: &Path, looped: bool, with_mtp: bool) -> Result<Inkling2Config> {
    let cfg = toy_inkling2_config(looped, with_mtp);
    write_toy_checkpoint_with_cfg(dir, &cfg)?;
    Ok(cfg)
}

pub fn write_toy_checkpoint_with_cfg(dir: &Path, cfg: &Inkling2Config) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(cfg)?)?;

    let mut f32_names = vec!["model.llm.attn_res.output_query".to_string()];
    for l in 1..cfg.text.num_hidden_layers {
        f32_names.push(format!("model.llm.attn_res.attn_queries.{}", l - 1));
    }
    for l in 0..cfg.text.num_hidden_layers {
        f32_names.push(format!("model.llm.attn_res.mlp_queries.{l}"));
        f32_names.push(format!("model.llm.layers.{l}.mlp.gate.bias"));
    }
    if cfg.text.loop_config.is_some() {
        f32_names.push("model.llm.middle_cycle_cross_pass_queries".into());
        f32_names.push("model.llm.middle_cycle_cross_pass_kv_queries".into());
    }
    let mut nvfp4_names = Vec::new();
    let mut mxfp8_names = Vec::new();
    for l in 0..4 {
        nvfp4_names.push(format!("model.llm.layers.{l}.mlp.experts.w13_weight"));
        nvfp4_names.push(format!("model.llm.layers.{l}.mlp.experts.w2_weight"));
    }
    for l in 4..6 {
        mxfp8_names.push(format!("model.llm.layers.{l}.mlp.experts.w13_weight"));
        mxfp8_names.push(format!("model.llm.layers.{l}.mlp.experts.w2_weight"));
    }
    let quant_json = json!({
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "float32",
                    "output_dtype": "float32",
                    "required_activation_quantization": null,
                    "tensors": f32_names
                },
                {
                    "compute_dtype": "nvfp4",
                    "output_dtype": "uint8",
                    "weight_scale_format": "amax_denominator",
                    "required_activation_quantization": {
                        "format": "nvfp4_e2m1",
                        "block_size": 16,
                        "scale_dtype": "float8_e4m3fn",
                        "rounding": "nearest",
                        "amax_type": "per_token",
                        "scale_selection_rule": "fouroversix_mae"
                    },
                    "tensors": nvfp4_names
                },
                {
                    "compute_dtype": "mxfp8",
                    "output_dtype": "float8_e4m3fn",
                    "required_activation_quantization": {
                        "format": "mxfp8_e4m3",
                        "block_size": 32,
                        "scale_dtype": "ue8m0",
                        "rounding": "nearest"
                    },
                    "tensors": mxfp8_names
                },
                {
                    "compute_dtype": "bfloat16",
                    "output_dtype": "bfloat16",
                    "fwd_output_dtype": "float32",
                    "required_activation_quantization": null,
                    "tensors": ["model.llm.unembed.weight"]
                }
            ]
        }
    });
    std::fs::write(dir.join("hf_quant_config.json"), serde_json::to_string_pretty(&quant_json)?)?;

    let mut rng = SplitMix64(0x5EE1_2026_1122_0001);
    let mut main_items: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push = |name: String, dt: &'static str, shape: Vec<usize>, bytes: Vec<u8>| {
        main_items.push((name, dt, shape, bytes));
    };

    let t = &cfg.text;
    let h = t.hidden_size;
    let q_dim = t.num_attention_heads * t.head_dim;
    let kv_dim = t.num_key_value_heads * t.head_dim;
    let r_dim = t.num_attention_heads * t.d_rel;
    let sc = t.sconv_kernel_size;

    push("model.llm.embed.weight".into(), "BF16", vec![t.vocab_size, h], rng.bf16_bytes(t.vocab_size * h, 0.08));
    push("model.llm.embed_norm.weight".into(), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
    push("model.llm.norm.weight".into(), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
    push("model.llm.unembed.weight".into(), "BF16", vec![t.vocab_size, h], rng.bf16_bytes(t.vocab_size * h, 0.08));

    push("model.llm.attn_res.output_query".into(), "F32", vec![h], rng.f32_bytes(h, 0.1));
    for l in 1..t.num_hidden_layers {
        let shape = if t.is_local_layer(l) { vec![h] } else { vec![3, h] };
        let n: usize = shape.iter().product();
        push(format!("model.llm.attn_res.attn_queries.{}", l - 1), "F32", shape, rng.f32_bytes(n, 0.1));
    }
    for l in 0..t.num_hidden_layers {
        push(format!("model.llm.attn_res.mlp_queries.{l}"), "F32", vec![h], rng.f32_bytes(h, 0.1));
    }
    if let Some(lc) = &t.loop_config {
        let core = lc.core_end - lc.core_start;
        push("model.llm.middle_cycle_cross_pass_queries".into(), "F32", vec![2 * core, h], rng.f32_bytes(2 * core * h, 0.1));
        push("model.llm.middle_cycle_cross_pass_kv_queries".into(), "F32", vec![2 * core, h], rng.f32_bytes(2 * core * h, 0.1));
    }

    for l in 0..t.num_hidden_layers {
        let p = format!("model.llm.layers.{l}");
        let local = t.is_local_layer(l);
        if local {
            push(format!("{p}.attn_norm.weight"), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
            push(format!("{p}.attn.k_sconv.weight"), "BF16", vec![kv_dim, 1, sc], rng.bf16_bytes(kv_dim * sc, 0.1));
            push(format!("{p}.attn.v_sconv.weight"), "BF16", vec![kv_dim, 1, sc], rng.bf16_bytes(kv_dim * sc, 0.1));
        } else {
            push(format!("{p}.q_input_norm.weight"), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
            push(format!("{p}.k_input_norm.weight"), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
            push(format!("{p}.v_input_norm.weight"), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
            push(format!("{p}.attn.k_sconv.static_w"), "BF16", vec![sc, kv_dim], rng.bf16_bytes(sc * kv_dim, 0.1));
            push(format!("{p}.attn.k_sconv.weight_proj"), "BF16", vec![t.num_key_value_heads * sc, h], rng.bf16_bytes(t.num_key_value_heads * sc * h, 0.05));
            push(format!("{p}.attn.v_sconv.static_w"), "BF16", vec![sc, kv_dim], rng.bf16_bytes(sc * kv_dim, 0.1));
            push(format!("{p}.attn.v_sconv.weight_proj"), "BF16", vec![t.num_key_value_heads * sc, h], rng.bf16_bytes(t.num_key_value_heads * sc * h, 0.05));
        }
        push(format!("{p}.mlp_norm.weight"), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
        push(format!("{p}.attn_sconv.weight"), "BF16", vec![h, 1, sc], rng.bf16_bytes(h * sc, 0.1));
        push(format!("{p}.mlp_sconv.weight"), "BF16", vec![h, 1, sc], rng.bf16_bytes(h * sc, 0.1));

        push(format!("{p}.attn.wq_du.weight"), "BF16", vec![q_dim, h], rng.bf16_bytes(q_dim * h, 0.06));
        push(format!("{p}.attn.wk_dv.weight"), "BF16", vec![kv_dim, h], rng.bf16_bytes(kv_dim * h, 0.06));
        push(format!("{p}.attn.wv_dv.weight"), "BF16", vec![kv_dim, h], rng.bf16_bytes(kv_dim * h, 0.06));
        push(format!("{p}.attn.wr_du.weight"), "BF16", vec![r_dim, h], rng.bf16_bytes(r_dim * h, 0.06));
        push(format!("{p}.attn.gate_attn.weight"), "BF16", vec![q_dim, h], rng.bf16_bytes(q_dim * h, 0.06));
        push(format!("{p}.attn.attn_sink_proj.weight"), "BF16", vec![t.num_attention_heads, h], rng.bf16_bytes(t.num_attention_heads * h, 0.06));
        push(format!("{p}.attn.wo_ud.weight"), "BF16", vec![h, q_dim], rng.bf16_bytes(h * q_dim, 0.06));
        push(format!("{p}.attn.q_l2_clip.scale"), "BF16", vec![t.num_attention_heads, t.head_dim], rng.bf16_ones_jitter(t.num_attention_heads * t.head_dim, 0.05));
        push(format!("{p}.attn.rel_l2_clip.scale"), "BF16", vec![t.num_attention_heads, t.d_rel], rng.bf16_ones_jitter(t.num_attention_heads * t.d_rel, 0.05));
        let ext = if local { t.sliding_window_size } else { t.rel_extent };
        push(format!("{p}.attn.rel_logits_proj.proj"), "BF16", vec![t.d_rel, ext], rng.bf16_bytes(t.d_rel * ext, 0.1));

        if let Some(lc) = &t.loop_config {
            if t.is_core_layer(l) {
                for m in ["attn", "k", "v", "mlp"] {
                    push(format!("{p}.controllers.{m}.down_weight"), "BF16", vec![lc.gate_rank, 2 * h], rng.bf16_bytes(lc.gate_rank * 2 * h, 0.05));
                    push(format!("{p}.controllers.{m}.gain_weight"), "BF16", vec![h, lc.gate_rank], rng.bf16_bytes(h * lc.gate_rank, 0.05));
                    push(format!("{p}.controllers.{m}.forget_weight"), "BF16", vec![h, lc.gate_rank], rng.bf16_bytes(h * lc.gate_rank, 0.05));
                }
            }
        }

        push(format!("{p}.mlp.gate.weight"), "BF16", vec![t.n_routed_experts, h], rng.bf16_bytes(t.n_routed_experts * h, 0.04));
        let mut gbias = Vec::with_capacity(t.n_routed_experts * 4);
        for ei in 0..t.n_routed_experts {
            let perm = (ei * 7 + l * 3) % t.n_routed_experts;
            let val = (perm as f32 - 8.0) * 0.25 + rng.next_f32(0.01);
            gbias.extend_from_slice(&val.to_le_bytes());
        }
        push(format!("{p}.mlp.gate.bias"), "F32", vec![t.n_routed_experts], gbias);
        let e = t.n_routed_experts;
        let inter = t.intermediate_size;
        if l < 4 {
            let (w13, s13, a13, d13) = make_nvfp4_expert_tensors(&mut rng, e, 2 * inter, h, 0.06);
            push(format!("{p}.mlp.experts.w13_weight"), "U8", vec![e, 2 * inter, h / 2], w13);
            push(format!("{p}.mlp.experts.w13_weight_scale"), "F8_E4M3", vec![e, 2 * inter, h / 16], s13);
            push(format!("{p}.mlp.experts.w13_weight_amax"), "F32", vec![e], a13);
            push(format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"), "F32", vec![1], d13);

            let (w2, s2, a2, d2) = make_nvfp4_expert_tensors(&mut rng, e, h, inter, 0.06);
            push(format!("{p}.mlp.experts.w2_weight"), "U8", vec![e, h, inter / 2], w2);
            push(format!("{p}.mlp.experts.w2_weight_scale"), "F8_E4M3", vec![e, h, inter / 16], s2);
            push(format!("{p}.mlp.experts.w2_weight_amax"), "F32", vec![e], a2);
            push(format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"), "F32", vec![1], d2);
        } else {
            let (w13, s13) = make_mxfp8_expert_tensors(&mut rng, e, 2 * inter, h, 0.06);
            push(format!("{p}.mlp.experts.w13_weight"), "F8_E4M3", vec![e, 2 * inter, h], w13);
            push(format!("{p}.mlp.experts.w13_weight_scale"), "U8", vec![e, 2 * inter, h / 32], s13);

            let (w2, s2) = make_mxfp8_expert_tensors(&mut rng, e, h, inter, 0.06);
            push(format!("{p}.mlp.experts.w2_weight"), "F8_E4M3", vec![e, h, inter], w2);
            push(format!("{p}.mlp.experts.w2_weight_scale"), "U8", vec![e, h, inter / 32], s2);
        }
    }

    // Include one dummy visual.* tensor to verify text-only loader ignores visual.* cleanly!
    push("model.visual.dummy".into(), "BF16", vec![8], rng.bf16_bytes(8, 0.05));

    let refs: Vec<(&str, &str, &[usize], &[u8])> = main_items
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    write_safetensors(&dir.join("model-00001-of-00001.safetensors"), &refs)?;

    if let Some(m) = &cfg.mtp {
        let mut mtp_items: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut mpush = |name: String, dt: &'static str, shape: Vec<usize>, bytes: Vec<u8>| {
            mtp_items.push((name, dt, shape, bytes));
        };
        let qd = m.num_attention_heads * m.head_dim;
        let kvd = m.num_key_value_heads * m.head_dim;
        let n_taps = m.target_layer_ids.len();
        mpush("fuse_weight".into(), "BF16", vec![m.num_hidden_layers + 1, n_taps], rng.bf16_bytes((m.num_hidden_layers + 1) * n_taps, 0.2));
        mpush("mask_embed".into(), "BF16", vec![h], rng.bf16_bytes(h, 0.08));
        mpush("norm.weight".into(), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
        for l in 0..m.num_hidden_layers {
            let lp = format!("layers.{l}");
            mpush(format!("{lp}.dflare_norm.weight"), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
            mpush(format!("{lp}.input_layernorm.weight"), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
            mpush(format!("{lp}.post_attention_layernorm.weight"), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
            mpush(format!("{lp}.self_attn.q_proj.weight"), "BF16", vec![qd, h], rng.bf16_bytes(qd * h, 0.06));
            mpush(format!("{lp}.self_attn.k_proj.weight"), "BF16", vec![kvd, h], rng.bf16_bytes(kvd * h, 0.06));
            mpush(format!("{lp}.self_attn.v_proj.weight"), "BF16", vec![kvd, h], rng.bf16_bytes(kvd * h, 0.06));
            mpush(format!("{lp}.self_attn.k_proj_ctx.weight"), "BF16", vec![kvd, h], rng.bf16_bytes(kvd * h, 0.06));
            mpush(format!("{lp}.self_attn.v_proj_ctx.weight"), "BF16", vec![kvd, h], rng.bf16_bytes(kvd * h, 0.06));
            mpush(format!("{lp}.self_attn.o_proj.weight"), "BF16", vec![h, qd], rng.bf16_bytes(h * qd, 0.06));
            mpush(format!("{lp}.self_attn.q_norm.weight"), "BF16", vec![m.head_dim], rng.bf16_ones_jitter(m.head_dim, 0.05));
            mpush(format!("{lp}.self_attn.k_norm.weight"), "BF16", vec![m.head_dim], rng.bf16_ones_jitter(m.head_dim, 0.05));
            mpush(format!("{lp}.self_attn.k_norm_ctx.weight"), "BF16", vec![m.head_dim], rng.bf16_ones_jitter(m.head_dim, 0.05));
            mpush(format!("{lp}.mlp.gate_proj.weight"), "BF16", vec![m.intermediate_size, h], rng.bf16_bytes(m.intermediate_size * h, 0.06));
            mpush(format!("{lp}.mlp.up_proj.weight"), "BF16", vec![m.intermediate_size, h], rng.bf16_bytes(m.intermediate_size * h, 0.06));
            mpush(format!("{lp}.mlp.down_proj.weight"), "BF16", vec![h, m.intermediate_size], rng.bf16_bytes(h * m.intermediate_size, 0.06));
        }
        mpush("markov_head.dflare_norm.weight".into(), "BF16", vec![h], rng.bf16_ones_jitter(h, 0.05));
        mpush("markov_head.markov_w1.weight".into(), "BF16", vec![t.vocab_size, m.markov_rank], rng.bf16_bytes(t.vocab_size * m.markov_rank, 0.08));
        mpush("markov_head.rnn_proj.weight".into(), "BF16", vec![3 * m.markov_rank, 2 * m.markov_rank + 2 * h], rng.bf16_bytes(3 * m.markov_rank * (2 * m.markov_rank + 2 * h), 0.05));
        mpush("markov_head.rnn_proj.bias".into(), "BF16", vec![3 * m.markov_rank], rng.bf16_bytes(3 * m.markov_rank, 0.02));
        mpush("markov_head.hidden_out.weight".into(), "BF16", vec![h, m.markov_rank], rng.bf16_bytes(h * m.markov_rank, 0.05));
        mpush("markov_head.hidden_out.bias".into(), "BF16", vec![h], rng.bf16_bytes(h, 0.02));

        let mrefs: Vec<(&str, &str, &[usize], &[u8])> = mtp_items
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        write_safetensors(&dir.join("mtp.safetensors"), &mrefs)?;
    }

    // Write a minimal valid byte-level BPE tokenizer.json covering toy vocab 0..320 so Engine::open works on toy dirs!
    let mut vocab = serde_json::Map::new();
    for b in 0u32..256 {
        let ch = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
            char::from_u32(b).unwrap()
        } else {
            let mut n = 0u32;
            for k in 0..b {
                if !((33..=126).contains(&k) || (161..=172).contains(&k) || (174..=255).contains(&k)) {
                    n += 1;
                }
            }
            char::from_u32(256 + n).unwrap()
        };
        vocab.insert(ch.to_string(), json!(b));
    }
    let added = json!([
        { "id": 250, "content": "<|content_model_end_sampling|>", "special": true },
        { "id": 251, "content": "<|message_system|>", "special": true },
        { "id": 252, "content": "<|message_user|>", "special": true },
        { "id": 253, "content": "<|message_model|>", "special": true },
        { "id": 254, "content": "<|unused_200054|>", "special": true },
        { "id": 255, "content": "<|content_text|>", "special": true },
        { "id": 256, "content": "<|end_message|>", "special": true }
    ]);
    for id in 257u32..320 {
        vocab.insert(format!("<|pad_{id}|>"), json!(id));
    }
    let tok_json = json!({
        "model": { "type": "BPE", "ignore_merges": true, "vocab": vocab, "merges": [] },
        "added_tokens": added
    });
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok_json)?)?;

    Ok(())
}
