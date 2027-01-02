//! Loader, TP=1, and TP=2 parity tests for GLM-5.3-Flash (`glm5_next`).
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::glm5_config::Glm5Config;
use cuda::glm5_runner::Glm5Runner;
use cuda::glm5_weights::{Glm5TpShard, Glm5Weights};
use cuda::runner::{CudaOpts, CudaSampleCfg};
use cuda::runtime::{Context, Device, Kernels, Sm, Stream};
use half::bf16;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Result<()> {
    let mut header = BTreeMap::new();
    let mut offset = 0usize;
    let mut payload = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let start = offset;
        let end = offset + data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        payload.extend_from_slice(data);
        offset = end;
    }
    let mut hbytes = serde_json::to_vec(&header)?;
    while hbytes.len() % 8 != 0 {
        hbytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hbytes.len() + payload.len());
    out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hbytes);
    out.extend_from_slice(&payload);
    fs::write(path, out)?;
    Ok(())
}

fn bf16_det(n: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        let v = (u * 2.0 - 1.0) * scale;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn bf16_zeros(n: usize) -> Vec<u8> {
    vec![0u8; n * 2]
}

fn bf16_ones(n: usize) -> Vec<u8> {
    let b = bf16::from_f32(1.0).to_le_bytes();
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        out.extend_from_slice(&b);
    }
    out
}

fn f32_vals(vals: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(vals).to_vec()
}

fn add_nvfp4_proj(
    tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    rows: usize,
    cols: usize,
    scale_2: f32,
) {
    // ModelOpt NVFP4: weight [rows, cols/2] U8, weight_scale [rows, cols/16] F8_E4M3, weight_scale_2 [1] F32
    tensors.push((
        format!("{prefix}.weight"),
        "U8",
        vec![rows, cols / 2],
        vec![0x11u8; rows * (cols / 2)],
    ));
    tensors.push((
        format!("{prefix}.weight_scale"),
        "F8_E4M3",
        vec![rows, cols / 16],
        vec![0x38u8; rows * (cols / 16)], // 1.0 in FP8 E4M3
    ));
    tensors.push((
        format!("{prefix}.weight_scale_2"),
        "F32",
        vec![1],
        scale_2.to_le_bytes().to_vec(),
    ));
    tensors.push((
        format!("{prefix}.input_scale"),
        "F32",
        vec![1],
        1.0f32.to_le_bytes().to_vec(),
    ));
}

fn build_synthetic_glm5_dir(dir: &Path, bad_scale: bool) -> Result<()> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir)?;

    let d = 128usize;
    let vocab = 256usize;
    let inter = 128usize;
    let moe_inter = 128usize;
    let n_exp = 4usize;
    let nh = 4usize;
    let lhd = 128usize;
    let qkv = nh * lhd;
    let ql = 64usize;
    let kvl = 64usize;
    let qk = 32usize;
    let vd = 32usize;
    let idx_nh = 4usize;
    let idx_hd = 128usize;

    let cfg_json = format!(
        r#"{{
  "architectures": ["Glm5NextForConditionalGeneration"],
  "model_type": "glm5_next",
  "text_config": {{
    "eos_token_id": [1],
    "first_k_dense_replace": 1,
    "hc_eps": 1e-6,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hidden_size": {d},
    "index_head_dim": {idx_hd},
    "index_kpool": 4,
    "index_kpool_always_select_tail": true,
    "index_n_heads": {idx_nh},
    "index_topk": 16,
    "intermediate_size": {inter},
    "kv_lora_rank": {kvl},
    "layer_types": ["linear_attention", "deepseek_sparse_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_head_dim": {lhd},
    "linear_lower_bound": -5.0,
    "linear_num_heads": {nh},
    "max_position_embeddings": 1024,
    "mlp_layer_types": ["dense", "sparse"],
    "moe_intermediate_size": {moe_inter},
    "n_routed_experts": {n_exp},
    "n_shared_experts": 1,
    "norm_topk_prob": true,
    "num_attention_heads": {nh},
    "num_experts_per_tok": 2,
    "num_hidden_layers": 2,
    "q_lora_rank": {ql},
    "qk_nope_head_dim": {qk},
    "qk_rope_head_dim": 0,
    "rms_norm_eps": 1e-5,
    "routed_scaling_factor": 2.5,
    "swiglu_limit": 10.0,
    "v_head_dim": {vd},
    "vocab_size": {vocab}
  }}
}}"#
    );
    fs::write(dir.join("config.json"), cfg_json)?;
    fs::write(
        dir.join("hf_quant_config.json"),
        r#"{"producer":{"name":"modelopt"},"quantization":{"quant_algo":"NVFP4","group_size":16}}"#,
    )?;

    let mut t0: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    t0.push(("model.language_model.embed_tokens.weight".into(), "BF16", vec![vocab, d], bf16_det(vocab * d, 1, 0.2)));
    t0.push(("model.language_model.norm.weight".into(), "BF16", vec![d], bf16_ones(d)));
    t0.push(("lm_head.weight".into(), "BF16", vec![vocab, d], bf16_det(vocab * d, 2, 0.2)));
    // Dummy visual and layer 45 MTP tensors that MUST be skipped cleanly
    t0.push(("model.visual.patch_embed.proj.weight".into(), "BF16", vec![4, 4], bf16_zeros(16)));
    t0.push(("model.language_model.layers.45.eh_proj.weight".into(), "BF16", vec![4, 4], bf16_zeros(16)));

    // Layer 0: KDA + Dense NVFP4
    let p0 = "model.language_model.layers.0";
    for hc in ["hc_attn", "hc_ffn"] {
        t0.push((format!("{p0}.{hc}_fn"), "F32", vec![24, 4 * d], f32_vals(&vec![0.0f32; 24 * 4 * d])));
        t0.push((format!("{p0}.{hc}_base"), "F32", vec![24], f32_vals(&vec![0.0f32; 24])));
        t0.push((format!("{p0}.{hc}_scale"), "F32", vec![3], f32_vals(&[1.0, 1.0, 1.0])));
    }
    t0.push((format!("{p0}.input_layernorm.weight"), "BF16", vec![d], bf16_ones(d)));
    t0.push((format!("{p0}.post_attention_layernorm.weight"), "BF16", vec![d], bf16_ones(d)));
    for (idx_n, nm) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
        t0.push((format!("{p0}.self_attn.{nm}.weight"), "BF16", vec![qkv, d], bf16_det(qkv * d, 10 + idx_n as u64, 0.1)));
    }
    t0.push((format!("{p0}.self_attn.o_proj.weight"), "BF16", vec![d, qkv], bf16_det(d * qkv, 13, 0.1)));
    for nm in ["q_conv1d", "k_conv1d", "v_conv1d"] {
        t0.push((format!("{p0}.self_attn.{nm}.weight"), "F32", vec![qkv, 1, 4], f32_vals(&vec![0.1f32; qkv * 4])));
    }
    t0.push((format!("{p0}.self_attn.f_a_proj.weight"), "BF16", vec![lhd, d], bf16_zeros(lhd * d)));
    t0.push((format!("{p0}.self_attn.f_b_proj.weight"), "BF16", vec![qkv, lhd], bf16_zeros(qkv * lhd)));
    t0.push((format!("{p0}.self_attn.dt_bias"), "F32", vec![qkv], f32_vals(&vec![0.0f32; qkv])));
    t0.push((format!("{p0}.self_attn.A_log"), "F32", vec![nh], f32_vals(&vec![0.0f32; nh])));
    t0.push((format!("{p0}.self_attn.b_proj.weight"), "BF16", vec![nh, d], bf16_zeros(nh * d)));
    t0.push((format!("{p0}.self_attn.g_a_proj.weight"), "BF16", vec![lhd, d], bf16_zeros(lhd * d)));
    t0.push((format!("{p0}.self_attn.g_b_proj.weight"), "BF16", vec![qkv, lhd], bf16_zeros(qkv * lhd)));
    t0.push((format!("{p0}.self_attn.o_norm.weight"), "F32", vec![lhd], f32_vals(&vec![1.0f32; lhd])));

    let s2 = if bad_scale { 0.0 } else { 0.25 };
    add_nvfp4_proj(&mut t0, &format!("{p0}.mlp.gate_proj"), inter, d, s2);
    add_nvfp4_proj(&mut t0, &format!("{p0}.mlp.up_proj"), inter, d, 0.25);
    add_nvfp4_proj(&mut t0, &format!("{p0}.mlp.down_proj"), d, inter, 0.25);

    // Layer 1 in a SECOND shard to exercise multi-shard streaming!
    let mut t1: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let p1 = "model.language_model.layers.1";
    for hc in ["hc_attn", "hc_ffn"] {
        t1.push((format!("{p1}.{hc}_fn"), "F32", vec![24, 4 * d], f32_vals(&vec![0.0f32; 24 * 4 * d])));
        t1.push((format!("{p1}.{hc}_base"), "F32", vec![24], f32_vals(&vec![0.0f32; 24])));
        t1.push((format!("{p1}.{hc}_scale"), "F32", vec![3], f32_vals(&[1.0, 1.0, 1.0])));
    }
    t1.push((format!("{p1}.input_layernorm.weight"), "BF16", vec![d], bf16_ones(d)));
    t1.push((format!("{p1}.post_attention_layernorm.weight"), "BF16", vec![d], bf16_ones(d)));
    t1.push((format!("{p1}.self_attn.q_a_proj.weight"), "BF16", vec![ql, d], bf16_det(ql * d, 20, 0.1)));
    t1.push((format!("{p1}.self_attn.q_a_layernorm.weight"), "BF16", vec![ql], bf16_ones(ql)));
    t1.push((format!("{p1}.self_attn.q_b_proj.weight"), "BF16", vec![nh * qk, ql], bf16_det(nh * qk * ql, 21, 0.1)));
    t1.push((format!("{p1}.self_attn.kv_a_proj_with_mqa.weight"), "BF16", vec![kvl, d], bf16_det(kvl * d, 22, 0.1)));
    t1.push((format!("{p1}.self_attn.kv_a_layernorm.weight"), "BF16", vec![kvl], bf16_ones(kvl)));
    t1.push((format!("{p1}.self_attn.kv_b_proj.weight"), "BF16", vec![nh * (qk + vd), kvl], bf16_det(nh * (qk + vd) * kvl, 23, 0.1)));
    t1.push((format!("{p1}.self_attn.o_proj.weight"), "BF16", vec![d, nh * vd], bf16_det(d * nh * vd, 24, 0.1)));
    t1.push((format!("{p1}.self_attn.indexer.wq_b.weight"), "BF16", vec![idx_nh * idx_hd, ql], bf16_zeros(idx_nh * idx_hd * ql)));
    t1.push((format!("{p1}.self_attn.indexer.wk.weight"), "BF16", vec![idx_hd, d], bf16_zeros(idx_hd * d)));
    t1.push((format!("{p1}.self_attn.indexer.k_norm.weight"), "BF16", vec![idx_hd], bf16_ones(idx_hd)));
    t1.push((format!("{p1}.self_attn.indexer.k_norm.bias"), "BF16", vec![idx_hd], bf16_zeros(idx_hd)));
    t1.push((format!("{p1}.self_attn.indexer.weights_proj.weight"), "BF16", vec![idx_nh, d], bf16_zeros(idx_nh * d)));
    t1.push((format!("{p1}.self_attn.indexer.index_kpool_compress_gate"), "BF16", vec![idx_hd, d], bf16_zeros(idx_hd * d)));
    t1.push((format!("{p1}.self_attn.indexer.index_kpool_compress_ape"), "F32", vec![4, idx_hd], f32_vals(&vec![0.0f32; 4 * idx_hd])));

    // MoE layer 1
    t1.push((format!("{p1}.mlp.gate.weight"), "F32", vec![n_exp, d], f32_vals(&vec![0.0f32; n_exp * d])));
    t1.push((format!("{p1}.mlp.gate.e_score_correction_bias"), "F32", vec![n_exp], f32_vals(&vec![0.0f32; n_exp])));
    t1.push((format!("{p1}.mlp.shared_experts.gate_proj.weight"), "BF16", vec![moe_inter, d], bf16_zeros(moe_inter * d)));
    t1.push((format!("{p1}.mlp.shared_experts.up_proj.weight"), "BF16", vec![moe_inter, d], bf16_zeros(moe_inter * d)));
    t1.push((format!("{p1}.mlp.shared_experts.down_proj.weight"), "BF16", vec![d, moe_inter], bf16_zeros(d * moe_inter)));
    for e in 0..n_exp {
        add_nvfp4_proj(&mut t1, &format!("{p1}.mlp.experts.{e}.gate_proj"), moe_inter, d, 0.5);
        add_nvfp4_proj(&mut t1, &format!("{p1}.mlp.experts.{e}.up_proj"), moe_inter, d, 0.5);
        add_nvfp4_proj(&mut t1, &format!("{p1}.mlp.experts.{e}.down_proj"), d, moe_inter, 0.5);
    }

    let refs0: Vec<(&str, &str, Vec<usize>, Vec<u8>)> =
        t0.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    let refs1: Vec<(&str, &str, Vec<usize>, Vec<u8>)> =
        t1.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&dir.join("model-00001-of-00002.safetensors"), &refs0)?;
    write_safetensors(&dir.join("model-00002-of-00002.safetensors"), &refs1)?;

    let mut wm = BTreeMap::new();
    for (n, _, _, _) in &t0 {
        wm.insert(n.clone(), "model-00001-of-00002.safetensors");
    }
    for (n, _, _, _) in &t1 {
        wm.insert(n.clone(), "model-00002-of-00002.safetensors");
    }
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "weight_map": wm }))?,
    )?;
    Ok(())
}

#[test]
fn glm5_weights_loader() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let dir = std::env::temp_dir().join(format!("glm5_synth_ok_{}", std::process::id()));
    build_synthetic_glm5_dir(&dir, false)?;
    let cfg = Glm5Config::from_dir(&dir)?;

    let w_tp1 = Glm5Weights::load(&ctx, &kernels, &dir, &cfg, Glm5TpShard::single(), sm, &stream)?;
    assert_eq!(w_tp1.layers.len(), 2);
    assert_eq!(w_tp1.vocab_local, 256);

    let w_r0 = Glm5Weights::load(&ctx, &kernels, &dir, &cfg, Glm5TpShard { rank: 0, world: 2 }, sm, &stream)?;
    let w_r1 = Glm5Weights::load(&ctx, &kernels, &dir, &cfg, Glm5TpShard { rank: 1, world: 2 }, sm, &stream)?;
    assert_eq!(w_r0.vocab_local, 128);
    assert_eq!(w_r1.vocab_local, 128);
    assert_eq!(w_r0.vocab_start, 0);
    assert_eq!(w_r1.vocab_start, 128);

    // Negative test: weight_scale_2 == 0.0 must fail closed
    let bad_dir = std::env::temp_dir().join(format!("glm5_synth_bad_{}", std::process::id()));
    build_synthetic_glm5_dir(&bad_dir, true)?;
    let bad_cfg = Glm5Config::from_dir(&bad_dir)?;
    assert!(Glm5Weights::load(&ctx, &kernels, &bad_dir, &bad_cfg, Glm5TpShard::single(), sm, &stream).is_err());

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&bad_dir);
    Ok(())
}

#[test]
fn glm5_tp1_parity_and_graph_and_prefix() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("glm5_synth_run_{}", std::process::id()));
    build_synthetic_glm5_dir(&dir, false)?;

    // Test 1: TP=1 prefill + 16 greedy decode steps across kpool=4 boundary (prompt len 9 + 16 = 25 > index_topk 16)
    let prompt: Vec<u32> = vec![1, 5, 12, 33, 7, 19, 42, 3, 21];
    let mut r_graph = Glm5Runner::open_rank(
        &dir,
        128,
        8,
        CudaOpts::fast(false),
        Device::get(0)?,
        Glm5TpShard::single(),
        None,
    )?;
    let logits_cold = r_graph.eval_logits(&prompt)?;
    assert_eq!(logits_cold.len(), 256);
    assert!(logits_cold.iter().all(|x| x.is_finite()), "non-finite logits");

    let mut toks_graph = Vec::new();
    r_graph.reset()?;
    r_graph.generate_stream(&prompt, 16, CudaSampleCfg::default(), |tok| {
        toks_graph.push(tok);
        true
    })?;
    assert_eq!(toks_graph.len(), 16);

    // Test 2: Ungraphed decode matches graphed decode bit-for-bit
    unsafe { std::env::set_var("GLM5_NO_GRAPH", "1") };
    let mut r_nograph = Glm5Runner::open_rank(
        &dir,
        128,
        8,
        CudaOpts::fast(false),
        Device::get(0)?,
        Glm5TpShard::single(),
        None,
    )?;
    let mut toks_nograph = Vec::new();
    r_nograph.generate_stream(&prompt, 16, CudaSampleCfg::default(), |tok| {
        toks_nograph.push(tok);
        true
    })?;
    unsafe { std::env::remove_var("GLM5_NO_GRAPH") };
    assert_eq!(toks_graph, toks_nograph, "graphed vs ungraphed decode mismatch");

    // Test 3: Prefix cache hit matches cold prefill
    r_graph.reset()?;
    let primed = r_graph.prime_prefix(&prompt[..5])?;
    assert_eq!(primed, 5);
    let logits_warm = r_graph.eval_logits(&prompt)?;
    assert_eq!(r_graph.last_prefix_hit(), 5);
    let max_diff = logits_cold
        .iter()
        .zip(logits_warm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 5e-3, "prefix warm vs cold diff {max_diff}");

    // Test 4: prefill(prompt[..9]) logits MUST match prefill(prompt[..8]) + step_decode(prompt[8])!
    r_graph.reset()?;
    let _ = r_graph.eval_logits(&prompt[..8])?;
    let _ = r_graph.step_decode(prompt[8])?;
    let logits_step = r_graph.read_local_logits()?;
    let step_diff = logits_cold
        .iter()
        .zip(logits_step.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(step_diff < 2e-2, "prefill(9) vs prefill(8)+step_decode(tok8) max_diff={step_diff}");

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn glm5_tp2_matches_tp1() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("glm5_synth_tp2_{}", std::process::id()));
    build_synthetic_glm5_dir(&dir, false)?;

    let prompt: Vec<u32> = vec![1, 5, 12, 33, 7, 19, 42, 3, 21];
    let mut e1 = cuda::Glm5Engine::open(&dir, 128, 8, CudaOpts::fast(false), 1, Some(&[0]))?;
    let logits1 = e1.eval_logits(&prompt)?;
    let mut toks1 = Vec::new();
    e1.reset()?;
    e1.generate_stream(&prompt, 16, CudaSampleCfg::default(), |t| {
        toks1.push(t);
        true
    })?;

    // TP=2 across two rank instances (using GPU 0 + GPU 0 so it runs on single-GPU GB10 too)
    let mut e2 = cuda::Glm5Engine::open(&dir, 128, 8, CudaOpts::fast(false), 2, Some(&[0, 0]))?;
    let logits2 = e2.eval_logits(&prompt)?;
    assert_eq!(logits1.len(), logits2.len());
    let max_diff = logits1
        .iter()
        .zip(logits2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 5e-3, "TP=2 vs TP=1 logit max_diff {max_diff}");

    let mut toks2 = Vec::new();
    e2.reset()?;
    e2.generate_stream(&prompt, 16, CudaSampleCfg::default(), |t| {
        toks2.push(t);
        true
    })?;
    assert_eq!(toks1, toks2, "TP=2 vs TP=1 greedy tokens diverged");
    e2.shutdown_cluster();

    // Presence penalty (T=0, presence_penalty=2.0) on TP=1 and TP=2 must match step-by-step oracle!
    let mut oracle_toks = Vec::new();
    let mut seq = prompt.clone();
    let mut pp = model::sample::PresencePenalty::new(2.0, e1.cfg().vocab_size);
    for _ in 0..10 {
        e1.reset()?;
        let mut l = e1.eval_logits(&seq)?;
        pp.apply_f32(&mut l);
        let best = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        pp.record(best);
        oracle_toks.push(best);
        seq.push(best);
    }

    let pp_cfg = CudaSampleCfg {
        temp: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        presence_penalty: 2.0,
    };
    let mut pp_tp1 = Vec::new();
    e1.reset()?;
    e1.generate_stream(&prompt, 10, pp_cfg, |t| {
        pp_tp1.push(t);
        true
    })?;
    assert_eq!(pp_tp1, oracle_toks, "Glm5 TP=1 presence_penalty diverged from step oracle");

    let mut e2_pp = cuda::Glm5Engine::open(&dir, 128, 8, CudaOpts::fast(false), 2, Some(&[0, 0]))?;
    let mut pp_tp2 = Vec::new();
    e2_pp.generate_stream(&prompt, 10, pp_cfg, |t| {
        pp_tp2.push(t);
        true
    })?;
    assert_eq!(pp_tp2, oracle_toks, "Glm5 TP=2 presence_penalty diverged from step oracle");

    // eval_logits_batch (TP=1 & TP=2): exact sequential parity + 0.000000 reverse-order invariance!
    let prefix = &prompt[..5];
    let s0 = &[11u32, 17, 23];
    let s1 = &[13u32, 19, 29, 31];
    let s2 = &[7u32, 37];
    let suffixes: [&[u32]; 3] = [s0, s1, s2];
    let rev_suffixes: [&[u32]; 3] = [s2, s1, s0];
    let (b1_fwd, c1) = e1.eval_logits_batch(prefix, &suffixes)?;
    let (b1_rev, _) = e1.eval_logits_batch(prefix, &rev_suffixes)?;
    assert_eq!(c1, suffixes.len() * prefix.len());
    for i in 0..suffixes.len() {
        let mut full = prefix.to_vec();
        full.extend_from_slice(suffixes[i]);
        e1.reset()?;
        let seq_lg = e1.eval_logits(&full)?;
        let ds = b1_fwd[i].iter().zip(&seq_lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dr = b1_fwd[i].iter().zip(&b1_rev[suffixes.len() - 1 - i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(ds < 1e-4, "Glm5 TP=1 eval_logits_batch vs seq diff {ds}");
        assert_eq!(dr, 0.0, "Glm5 TP=1 eval_logits_batch reverse-order diff {dr}");
    }
    let (b2_fwd, c2) = e2_pp.eval_logits_batch(prefix, &suffixes)?;
    let (b2_rev, _) = e2_pp.eval_logits_batch(prefix, &rev_suffixes)?;
    assert_eq!(c2, suffixes.len() * prefix.len());
    for i in 0..suffixes.len() {
        let dr = b2_fwd[i].iter().zip(&b2_rev[suffixes.len() - 1 - i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(dr, 0.0, "Glm5 TP=2 eval_logits_batch reverse-order diff {dr}");
    }
    e2_pp.shutdown_cluster();

    // Glm5Engine::Single (TP=1) KV snapshot save/restore + mismatch/corrupt guards!
    let snap = dir.join("glm5.kv");
    e1.reset()?;
    e1.set_kv_snapshot_path(Some(snap.clone()))?;
    let mut t1_out = Vec::new();
    e1.generate_stream(&prompt, 6, CudaSampleCfg::default(), |t| { t1_out.push(t); true })?;
    let saved_hist = e1.tok_hist().to_vec();
    assert!(e1.save_kv_snapshot()?);
    let _ = e1.prime_prefix(&saved_hist)?;

    let mut turn2 = saved_hist.clone();
    turn2.extend_from_slice(&[15, 21, 27]);
    let mut ref_t2 = Vec::new();
    e1.generate_stream(&turn2, 8, CudaSampleCfg::default(), |t| { ref_t2.push(t); true })?;
    assert_eq!(e1.last_prefix_hit(), saved_hist.len());

    let mut e1_restored = cuda::Glm5Engine::open(&dir, 128, 8, CudaOpts::fast(false), 1, Some(&[0]))?;
    e1_restored.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(e1_restored.restore_kv_snapshot()?);
    assert_eq!(e1_restored.tok_hist(), saved_hist.as_slice());
    let mut got_t2 = Vec::new();
    e1_restored.generate_stream(&turn2, 8, CudaSampleCfg::default(), |t| { got_t2.push(t); true })?;
    assert_eq!(e1_restored.last_prefix_hit(), saved_hist.len());
    assert_eq!(got_t2, ref_t2, "Glm5 restored Turn-2 output must be bit-exact");

    // Mismatched ctx -> ignored cleanly.
    let mut e_bad = cuda::Glm5Engine::open(&dir, 256, 8, CudaOpts::fast(false), 1, Some(&[0]))?;
    e_bad.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(!e_bad.restore_kv_snapshot()?);
    assert!(e_bad.tok_hist().is_empty());

    // Truncated/corrupt -> ignored cleanly.
    fs::write(&snap, b"QKC1short")?;
    assert!(!e1_restored.restore_kv_snapshot()?);
    assert!(e1_restored.tok_hist().is_empty());

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
