//! Host sharding unit tests + `TP=1` vs `TP=2` GPU parity tests for HF `Qwen4` (`qwen4_runner.rs`).
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::engine::Tp2Qwen4Hf;
use cuda::qwen4_config::Qwen4HfConfig;
use cuda::qwen4_runner::Qwen4Cuda;
use cuda::runner::CudaOpts;
use cuda::runtime::{init, Device};
use half::bf16;
use serde_json::{json, Map, Value};
use std::path::Path;

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Result<()> {
    let mut header = Map::new();
    let mut offset = 0usize;
    let mut body = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = offset;
        let end = start + bytes.len();
        header.insert(
            (*name).to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        body.extend_from_slice(bytes);
        offset = end;
    }
    let hdr_bytes = serde_json::to_vec(&Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + body.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&body);
    std::fs::write(path, out)?;
    Ok(())
}

fn gen_bf16(n: usize, seed: &mut u64, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0)) - 1.0;
        out.extend_from_slice(&bf16::from_f32(u * scale).to_le_bytes());
    }
    out
}

fn gen_nvfp4(rows: usize, cols: usize, seed: &mut u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut codes = Vec::with_capacity(rows * (cols / 2));
    let mut scales = Vec::with_capacity(rows * (cols / 16));
    let e4m3_pool: [u8; 4] = [0x38, 0x3C, 0x40, 0x34]; // 1.0, 1.5, 2.0, 0.75
    for _ in 0..(rows * (cols / 2)) {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let lo = ((*seed >> 32) & 0xF) as u8;
        let hi = ((*seed >> 40) & 0xF) as u8;
        codes.push(lo | (hi << 4));
    }
    for _ in 0..(rows * (cols / 16)) {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        scales.push(e4m3_pool[((*seed >> 48) as usize) & 3]);
    }
    let scale2 = (0.015f32).to_le_bytes().to_vec();
    (codes, scales, scale2)
}

fn build_synthetic_qwen4_hf_dir(dir: &Path, fp8: bool) -> Result<()> {
    let h = 256usize;
    let hc = 4usize;
    let hc_dim = hc * h;
    let lr = 64usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let nk = 4usize;
    let nv = 8usize;
    let ds = 128usize;
    let cd = 2 * nk * ds + nv * ds;
    let vd = nv * ds;
    let e = 8usize;
    let top_k = 2usize;
    let inter = 128usize;
    let inter_sh = 128usize;
    let vocab = 260usize; // non-multiple-of-32 vocab tail!

    let cfg_json = json!({
        "model_type": "qwen4_moe",
        "hidden_size": h,
        "num_hidden_layers": 2,
        "vocab_size": vocab,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 259,
        "hc_count": hc,
        "hc_lowrank": lr,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "layer_types": ["linear_attention", "full_attention"],
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 128,
        "indexer_compress_ratio": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": ds,
        "linear_value_head_dim": ds,
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "output_gate_type": "sigmoid",
        "num_experts": e,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": inter,
        "shared_expert_intermediate_size": inter_sh,
        "tie_word_embeddings": false
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json)?)?;

    let mut seed = 4242u64;
    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_bf16 = |owned: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, seed: &mut u64, name: String, shape: Vec<usize>, scale: f32| {
        let n: usize = shape.iter().product();
        owned.push((name, "BF16", shape, gen_bf16(n, seed, scale)));
    };
    let push_f32_const = |owned: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, name: String, shape: Vec<usize>, val: f32| {
        let n: usize = shape.iter().product();
        let mut b = Vec::with_capacity(n * 4);
        for _ in 0..n {
            b.extend_from_slice(&val.to_le_bytes());
        }
        owned.push((name, "F32", shape, b));
    };

    push_bf16(&mut owned, &mut seed, "model.embed_tokens.weight".into(), vec![vocab, h], 0.25);
    push_bf16(&mut owned, &mut seed, "lm_head.weight".into(), vec![vocab, h], 0.12);
    push_bf16(&mut owned, &mut seed, "model.hyper_connection_mixer.hc_norm.weight".into(), vec![hc_dim], 0.05);
    push_bf16(&mut owned, &mut seed, "model.hyper_connection_mixer.input_mix_weight_down.weight".into(), vec![lr, hc_dim], 0.05);
    push_bf16(&mut owned, &mut seed, "model.hyper_connection_mixer.input_mix_weight_up.weight".into(), vec![hc_dim, lr], 0.05);

    for l in 0..2usize {
        let p = format!("model.layers.{l}");
        for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
            push_bf16(&mut owned, &mut seed, format!("{p}.{hc_name}.hc_norm.weight"), vec![hc_dim], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{p}.{hc_name}.input_mix_weight_down.weight"), vec![lr, hc_dim], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{p}.{hc_name}.block_inject_weight.weight"), vec![hc, hc_dim], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{p}.{hc_name}.input_mix_weight_up.weight"), vec![hc_dim, lr], 0.05);
        }
        if l == 0 {
            let lb = format!("{p}.linear_attn");
            push_bf16(&mut owned, &mut seed, format!("{lb}.in_proj_qkv.weight"), vec![cd, h], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{lb}.in_proj_z.weight"), vec![vd, h], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{lb}.in_proj_b.weight"), vec![nv, h], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{lb}.in_proj_a.weight"), vec![nv, h], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{lb}.conv1d.weight"), vec![cd, 1, 4], 0.1);
            push_f32_const(&mut owned, format!("{lb}.dt_bias"), vec![nv], -1.0);
            push_f32_const(&mut owned, format!("{lb}.A_log"), vec![nv], -0.5);
            push_f32_const(&mut owned, format!("{lb}.norm.weight"), vec![ds], 1.0);
            push_bf16(&mut owned, &mut seed, format!("{lb}.out_proj.weight"), vec![h, vd], 0.05);
        } else {
            let sb = format!("{p}.self_attn");
            push_bf16(&mut owned, &mut seed, format!("{sb}.q_proj.weight"), vec![nh * 2 * hd, h], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{sb}.k_proj.weight"), vec![nkv * hd, h], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{sb}.v_proj.weight"), vec![nkv * hd, h], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{sb}.indexer.index_qk_proj.weight"), vec![(4 + 1) * 128, h], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{sb}.q_norm.weight"), vec![hd], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{sb}.k_norm.weight"), vec![hd], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{sb}.indexer.q_layernorm.weight"), vec![128], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{sb}.indexer.k_layernorm.weight"), vec![128], 0.05);
            push_bf16(&mut owned, &mut seed, format!("{sb}.o_proj.weight"), vec![h, nh * hd], 0.05);
        }

        push_bf16(&mut owned, &mut seed, format!("{p}.mlp.gate.weight"), vec![e, h], 0.4);
        for ei in 0..e {
            let ep = format!("{p}.mlp.experts.{ei}");
            for (proj, r, c) in [("gate_proj", inter, h), ("up_proj", inter, h), ("down_proj", h, inter)] {
                if fp8 {
                    // TP=2 splits the 128-wide expert in the middle of a scale block.
                    let codes: Vec<u8> = (0..r*c).map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        ((seed >> 56) as u8 & 0x9f) + 0x40
                    }).collect();
                    let scales: Vec<u8> = [0.0013_f32, 0.0021].into_iter().flat_map(f32::to_le_bytes).collect();
                    owned.push((format!("{ep}.{proj}.weight"), "F8_E4M3", vec![r, c], codes));
                    owned.push((format!("{ep}.{proj}.weight_scale_inv"), "F32", vec![r/128, c/128], scales));
                    continue;
                }
                let (w_c, w_s, w_s2) = gen_nvfp4(r, c, &mut seed);
                owned.push((format!("{ep}.{proj}.weight"), "U8", vec![r, c / 2], w_c));
                owned.push((format!("{ep}.{proj}.weight_scale"), "F8_E4M3", vec![r, c / 16], w_s));
                owned.push((format!("{ep}.{proj}.weight_scale_2"), "F32", vec![1], w_s2));
            }
        }
        push_bf16(&mut owned, &mut seed, format!("{p}.mlp.shared_expert_gate.weight"), vec![1, h], 0.2);
        push_bf16(&mut owned, &mut seed, format!("{p}.mlp.shared_expert.gate_proj.weight"), vec![inter_sh, h], 0.05);
        push_bf16(&mut owned, &mut seed, format!("{p}.mlp.shared_expert.up_proj.weight"), vec![inter_sh, h], 0.05);
        push_bf16(&mut owned, &mut seed, format!("{p}.mlp.shared_expert.down_proj.weight"), vec![h, inter_sh], 0.05);
    }

    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
        .into_iter()
        .map(|(n, dt, sh, b)| (Box::leak(n.into_boxed_str()) as &str, dt, sh, b))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs)?;
    Ok(())
}

#[test]
fn qwen4_hf_config_sharded_checks_divisibility() -> Result<()> {
    let v = json!({
        "model_type": "qwen4_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "vocab_size": 248320,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts": 256,
        "num_experts_per_tok": 8
    });
    let cfg = Qwen4HfConfig::from_json(&v)?;
    let s2 = cfg.sharded(2)?;
    assert_eq!(s2.num_attention_heads, 8);
    assert_eq!(s2.num_key_value_heads, 1);
    assert_eq!(s2.linear_num_key_heads, 8);
    assert_eq!(s2.linear_num_value_heads, 16);
    assert_eq!(s2.moe_intermediate_size, 256);
    assert_eq!(s2.shared_expert_intermediate_size, 256);

    let mut bad = cfg.clone();
    bad.moe_intermediate_size = 48; // 48 / 2 = 24, not multiple of 16!
    assert!(bad.sharded(2).is_err());
    let mut bad_kv = cfg;
    bad_kv.num_key_value_heads = 1; // odd!
    assert!(bad_kv.sharded(2).is_err());
    Ok(())
}

#[test]
fn tp2_qwen4_hf_matches_tp1_on_synthetic_ckpt() -> Result<()> {
    compare_tp(false)
}

#[test]
fn tp2_qwen4_hf_mxfp8_matches_tp1() -> Result<()> {
    compare_tp(true)
}

fn compare_tp(fp8: bool) -> Result<()> {
    if init().is_err() {
        return Ok(());
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    build_synthetic_qwen4_hf_dir(tmp.path(), fp8)?;

    let mut opts = CudaOpts::fast(false);
    opts.qwen4_nvfp4_moe = false;
    let chunk = if fp8 { 128 } else { 64 };
    let mut tp1 = Qwen4Cuda::open_with_device(tmp.path(), None, 256, chunk, opts, Some("0"))?;
    let mut tp2 = if count >= 2 {
        Tp2Qwen4Hf::open(tmp.path(), None, 256, chunk, opts, None)?
    } else {
        Tp2Qwen4Hf::open_simulated_on_single_gpu(tmp.path(), None, Device::get(0)?, 256, chunk, opts)?
    };

    let label = if fp8 { "mxfp8" } else { "nvfp4(native)" };
    assert_eq!(tp1.experts_precision().label(), label);
    assert_eq!(tp2.experts_precision().label(), label);
    let len = if fp8 { 81 } else { 19 };
    let prompt: Vec<u32> = (0..len).map(|i| ((i * 7 + 5) % 250 + 1) as u32).collect();

    // 1. Prefill logits parity (sharded GDN + QSA + MoE + vocab-parallel head with 260-vocab tail).
    let l1 = tp1.eval_logits(&prompt)?;
    let l2 = tp2.eval_logits(&prompt)?;
    assert_eq!(l1.len(), 260);
    assert_eq!(l2.len(), 260);
    let dot: f64 = l1.iter().zip(&l2).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let n1: f64 = l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let n2: f64 = l2.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    let cos = dot / (n1 * n2).max(1e-12);
    assert!(cos >= 0.9995, "HF Qwen4 TP1 vs TP2 prefill logits cos={cos:.6}");

    // 2. Greedy multi-step generation parity across captured M=1 CUDA Graphs
    tp1.reset()?;
    let mut out1 = Vec::new();
    tp1.generate_stream(&prompt, 8, None, &mut |t| {
        out1.push(t);
        true
    })?;

    tp2.reset()?;
    let mut out2 = Vec::new();
    tp2.generate_stream(&prompt, 8, None, &mut |t| {
        out2.push(t);
        true
    })?;
    assert_eq!(out1, out2, "HF Qwen4 TP1 vs TP2 greedy decode sequence mismatch");

    // 3. Multi-turn `chat_stream_with_prediction` prefix cache + prediction parity across TP=2
    let p_len = chunk + 2;
    let mut long_p: Vec<u32> = (0..p_len).map(|i| ((i * 3 + 1) % 250 + 1) as u32).collect();
    tp1.reset()?;
    tp2.reset()?;
    let mut c1_a = Vec::new();
    let mut c2_a = Vec::new();
    let st1_a = tp1.chat_stream_with_prediction(&long_p, 4, None, Some(&out1), &mut |t| { c1_a.push(t); true })?;
    let st2_a = tp2.chat_stream_with_prediction(&long_p, 4, None, Some(&out1), &mut |t| { c2_a.push(t); true })?;
    assert_eq!(c1_a, c2_a, "HF Qwen4 TP1 vs TP2 turn-1 chat_stream_with_prediction mismatch");
    assert_eq!(st1_a.cached_tokens, 0);
    assert_eq!(st2_a.cached_tokens, 0);
    long_p[p_len - 1] = (long_p[p_len - 1] % 250) + 1;
    let mut c1_b = Vec::new();
    let mut c2_b = Vec::new();
    let st1_b = tp1.chat_stream_with_prediction(&long_p, 4, None, Some(&out1), &mut |t| { c1_b.push(t); true })?;
    let st2_b = tp2.chat_stream_with_prediction(&long_p, 4, None, Some(&out1), &mut |t| { c2_b.push(t); true })?;
    assert_eq!(c1_b, c2_b, "HF Qwen4 TP1 vs TP2 turn-2 cached chat_stream_with_prediction mismatch");
    assert!(st2_b.cached_tokens >= chunk, "expected TP2 cached_tokens >= {chunk}, got {}", st2_b.cached_tokens);
    assert_eq!(st1_b.cached_tokens, st2_b.cached_tokens);
    Ok(())
}

#[test]
fn native_prompt_restore() -> Result<()> {
    check_prompt_restore(false)
}

#[test]
fn mxfp8_prompt_restore() -> Result<()> {
    check_prompt_restore(true)
}

fn check_prompt_restore(fp8: bool) -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    build_synthetic_qwen4_hf_dir(tmp.path(), fp8)?;
    let mut opts = CudaOpts::fast(false);
    opts.qwen4_nvfp4_moe = false;
    let mut model = Qwen4Cuda::open_with_device(tmp.path(), None, 256, 64, opts, Some("0"))?;
    // This fixture routes two experts, not the eight assumed by the fused merge.
    assert_eq!(model.cfg.num_experts_per_tok, 2);
    let mut prompt: Vec<u32> = (0..65).map(|i| i + 1).collect();
    let chat = |runner: &mut Qwen4Cuda, ids: &[u32]| -> Result<_> {
        let mut tokens = Vec::new();
        let stats = runner.chat_stream(ids, 3, None, &mut |t| {
            tokens.push(t);
            true
        })?;
        Ok((tokens, stats.cached_tokens))
    };
    let (first, hit) = chat(&mut model, &prompt)?;
    assert_eq!(hit, 0);
    assert_eq!(chat(&mut model, &prompt)?, (first, 65));
    prompt[64] += 1;
    let (branch, hit) = chat(&mut model, &prompt)?;
    assert_eq!(hit, 64);
    model.reset()?;
    assert_eq!(chat(&mut model, &prompt)?, (branch, 0));
    let cold = model.eval_logits(&prompt)?;
    assert_eq!(model.last_prefix_hit(), 0);
    assert_eq!(model.eval_logits(&prompt)?, cold);
    assert_eq!(model.last_prefix_hit(), 65);
    model.reset()?;
    let reference = model.eval_logits(&prompt)?;
    assert_eq!(reference, cold, "cold prefill must not depend on stale MoE partials");
    model.reset()?;
    model.prime_prefix(&prompt[..64])?;
    assert_eq!(model.eval_logits(&prompt)?, reference);
    assert_eq!(model.last_prefix_hit(), 64);
    Ok(())
}
