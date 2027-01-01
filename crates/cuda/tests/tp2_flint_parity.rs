#![cfg(feature = "cuda")]
//! End-to-end synthetic NVFP4 `flint` GGUF test verifying:
//! 1. Separate per-tensor & per-expert (`ffn_gate_exps.scale`, `ffn_up_exps.scale`, `ffn_down_exps.scale`) folding.
//! 2. `TP=1 == TP=2` teacher-forced logits & greedy generation across SWA-RoPE + Global-NoPE + learned `attn_sinks`.
//! 3. Multi-turn GPU SWA-ring `PrefixSlot` cache parity vs cold prefill + early client-disconnect sync on `TP=2`.

use anyhow::Result;
use cuda::runtime::{init, Device};
use cuda::CudaEngine;
use std::path::Path;

fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_str(v: &mut Vec<u8>, s: &str) { put_u64(v, s.len() as u64); v.extend_from_slice(s.as_bytes()); }
fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) { put_str(v, k); put_u32(v, 8); put_str(v, val); }
fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) { put_str(v, k); put_u32(v, 4); put_u32(v, val); }
fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) { put_str(v, k); put_u32(v, 6); v.extend_from_slice(&val.to_le_bytes()); }
fn put_kv_bool(v: &mut Vec<u8>, k: &str, val: bool) { put_str(v, k); put_u32(v, 7); v.push(u8::from(val)); }
fn put_kv_bool_arr(v: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_str(v, k); put_u32(v, 9); put_u32(v, 7); put_u64(v, vals.len() as u64);
    for &b in vals { v.push(u8::from(b)); }
}

fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

// Pack `[ne]` values (`ne % 64 == 0`) as ggml `NVFP4` (ty = 40, 36 bytes / 64 elems: 4 ue4m3 scales + 32 packed nibbles).
fn pack_nvfp4(n_elems: usize, seed: u64) -> Vec<u8> {
    assert_eq!(n_elems % 64, 0);
    let n_blks = n_elems / 64;
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut out = Vec::with_capacity(n_blks * 36);
    for _ in 0..n_blks {
        // 4 ue4m3 scales in a well-behaved finite range (0x28..0x40 -> ~0.125..1.0)
        for _ in 0..4 {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            out.push(0x28u8 + ((s >> 40) as u8 & 0x0Fu8));
        }
        // 32 bytes of 4-bit E2M1 nibble pairs
        for _ in 0..32 {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            out.push((s >> 40) as u8);
        }
    }
    out
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32, // 0 = F32, 40 = NVFP4
    bytes: Vec<u8>,
}

fn write_gguf(path: &Path, kvs: &[u8], n_kv: u64, tensors: &[TensorDef]) -> Result<()> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, tensors.len() as u64);
    put_u64(&mut hdr, n_kv);
    hdr.extend_from_slice(kvs);
    let mut cur_off = 0u64;
    for t in tensors {
        put_str(&mut hdr, &t.name);
        put_u32(&mut hdr, t.dims.len() as u32);
        for &d in &t.dims { put_u64(&mut hdr, d); }
        put_u32(&mut hdr, t.ty);
        put_u64(&mut hdr, cur_off);
        cur_off = (cur_off + t.bytes.len() as u64).next_multiple_of(32);
    }
    let data_start = hdr.len().next_multiple_of(32);
    hdr.resize(data_start, 0);
    let mut file_bytes = hdr;
    for t in tensors {
        file_bytes.extend_from_slice(&t.bytes);
        let pad = file_bytes.len().next_multiple_of(32) - file_bytes.len();
        file_bytes.resize(file_bytes.len() + pad, 0);
    }
    std::fs::write(path, file_bytes)?;
    Ok(())
}

/// Miniature 3-layer NVFP4 Flint checkpoint (`1` dense lead + `2` MoE; layers 0,1 SWA-8 RoPE, layer 2 Global NoPE).
fn build_toy_flint(path: &Path) -> Result<()> {
    let n_embd = 128usize;
    let n_ff = 256usize;
    let n_head = 8usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let n_exp = 16usize;
    let top_k = 6usize;
    let n_ff_exp = 128usize;
    let n_ff_sh = 128usize;
    let vocab = 128usize;
    let n_layer = 3usize;
    let n_dense = 1usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "flint"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Flint"));
    kv!(put_kv_u32(&mut kv, "flint.block_count", n_layer as u32));
    kv!(put_kv_u32(&mut kv, "flint.leading_dense_block_count", n_dense as u32));
    kv!(put_kv_u32(&mut kv, "flint.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "flint.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "flint.attention.head_count", n_head as u32));
    kv!(put_kv_u32(&mut kv, "flint.attention.head_count_kv", n_kv as u32));
    kv!(put_kv_u32(&mut kv, "flint.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "flint.expert_count", n_exp as u32));
    kv!(put_kv_u32(&mut kv, "flint.expert_used_count", top_k as u32));
    kv!(put_kv_u32(&mut kv, "flint.expert_feed_forward_length", n_ff_exp as u32));
    kv!(put_kv_u32(&mut kv, "flint.expert_shared_feed_forward_length", n_ff_sh as u32));
    kv!(put_kv_u32(&mut kv, "flint.expert_gating_func", 2)); // sigmoid
    kv!(put_kv_bool(&mut kv, "flint.expert_weights_norm", true));
    kv!(put_kv_f32(&mut kv, "flint.expert_weights_scale", 1.0));
    kv!(put_kv_f32(&mut kv, "flint.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_f32(&mut kv, "flint.rope.freq_base", 10_000.0));
    kv!(put_kv_u32(&mut kv, "flint.attention.sliding_window", 8));
    kv!(put_kv_bool_arr(&mut kv, "flint.attention.sliding_window_pattern", &[true, true, false]));
    kv!(put_kv_bool_arr(&mut kv, "flint.attention.rope_pattern", &[true, true, false]));
    kv!(put_kv_u32(&mut kv, "flint.context_length", 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 701u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        let vals: Vec<f32> = gen_f32(ne, *sd, scale).into_iter().map(|v| v + bias).collect();
        ts.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    };
    let push_nvfp4_with_scale = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, sc: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 40, bytes: pack_nvfp4(ne, *sd) });
        let sname = name.replace(".weight", ".scale");
        ts.push(TensorDef { name: sname, dims: vec![1], ty: 0, bytes: sc.to_le_bytes().to_vec() });
    };
    let push_exps_with_scales = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, sc_base: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        let n_e = dims[2] as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 40, bytes: pack_nvfp4(ne, *sd) });
        let scales: Vec<f32> = (0..n_e).map(|i| sc_base * (0.7 + 0.05 * i as f32)).collect();
        let sname = name.replace(".weight", ".scale");
        ts.push(TensorDef { name: sname, dims: vec![n_e as u64], ty: 0, bytes: bytemuck::cast_slice(&scales).to_vec() });
    };

    push_f32(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.3, 0.0);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_nvfp4_with_scale(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], 0.08);

    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        push_nvfp4_with_scale(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (n_head * hd) as u64], 0.04);
        push_nvfp4_with_scale(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (n_kv * hd) as u64], 0.04);
        push_nvfp4_with_scale(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (n_kv * hd) as u64], 0.04);
        push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_sinks.weight"), vec![n_head as u64], 0.5, 0.2);
        push_nvfp4_with_scale(&mut tensors, &mut seed, p("attn_output.weight"), vec![(n_head * hd) as u64, n_embd as u64], 0.03);
        push_f32(&mut tensors, &mut seed, p("ffn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);

        if il < n_dense {
            push_nvfp4_with_scale(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 0.04);
            push_nvfp4_with_scale(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 0.05);
            push_nvfp4_with_scale(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 0.03);
        } else {
            push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 1.2, 0.0);
            // Intentionally distinct gate vs up expert scales to exercise split `w13_exp_scale[2 * n_experts]`!
            push_exps_with_scales(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], 0.03);
            push_exps_with_scales(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], 0.07);
            push_exps_with_scales(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], 0.04);
            push_nvfp4_with_scale(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.04);
            push_nvfp4_with_scale(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.05);
            push_nvfp4_with_scale(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], 0.03);
        }
    }

    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

#[test]
fn tp1_and_tp2_flint_nvfp4_scales_swa_prefix_cache_and_early_stop_match() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req { panic!("CUDA required: {e}"); }
        return Ok(());
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        if req { panic!("CUDA device required"); }
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("toy-flint.gguf");
    build_toy_flint(&gg_path)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng_tp1 = CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 1, Some("0"))?;
    let mut eng_tp2 = if count >= 2 {
        CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 2, None)?
    } else {
        CudaEngine::open_flint_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32)?
    };

    // 1. Teacher-forced logits parity across 20 tokens (crosses SWA-8 boundary!)
    let prompt: Vec<u32> = (0..20).map(|i| ((i * 5 + 3) % 120 + 1) as u32).collect();
    let (l1, _) = eng_tp1.eval_logits(&prompt)?;
    let (l2, _) = eng_tp2.eval_logits(&prompt)?;
    assert_eq!(l1.len(), 128);
    assert_eq!(l2.len(), 128);
    let dot: f64 = l1.iter().zip(&l2).map(|(&a, &b)| a as f64 * b as f64).sum();
    let n1: f64 = l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let n2: f64 = l2.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    let cos = dot / (n1 * n2);
    let max_d = l1.iter().zip(&l2).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(cos > 0.9995 && max_d < 0.2, "Flint TP1 vs TP2 logits: cos={cos:.6} max_diff={max_d:.5}");

    // 1b. Single-token M=1 decode logits parity (verifies fl_attn_decode_gqa8_part + qsc_moe_*_nvfp4_m1 + qsc_gemv_bf16_m4!)
    let (_, m1_l1) = eng_tp1.step_logits(17, prompt.len())?;
    let (_, m1_l2) = eng_tp2.step_logits(17, prompt.len())?;
    let m1_dot: f64 = m1_l1.iter().zip(&m1_l2).map(|(&a, &b)| a as f64 * b as f64).sum();
    let m1_n1: f64 = m1_l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let m1_n2: f64 = m1_l2.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    let m1_cos = m1_dot / (m1_n1 * m1_n2);
    assert!(m1_cos > 0.9995, "Flint TP1 vs TP2 M=1 decode logits: cos={m1_cos:.6}");

    // 2. Greedy multi-step generation parity across captured M=1 CUDA Graphs
    eng_tp1.reset()?;
    let (out1, _) = eng_tp1.generate_stream(&prompt, 12, None, &mut |_| true)?;
    eng_tp2.reset()?;
    let (out2, _) = eng_tp2.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(out1, out2, "Flint TP1 vs TP2 greedy sequence mismatch");

    // 3. Multi-turn SWA-ring PrefixSlot restore parity vs cold run on TP=2
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&out2);
    turn2.extend_from_slice(&[7, 13, 19, 23]);
    let hit = eng_tp2.restore_prefix_or_reset(&turn2, false)?;
    assert_eq!(hit, prompt.len() + out2.len() - 1);
    let (cached_out, _) = eng_tp2.generate_stream(&turn2[hit..], 8, None, &mut |_| true)?;

    eng_tp2.reset()?;
    let (cold_out, _) = eng_tp2.generate_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(cached_out, cold_out, "Flint TP2 prefix-cache vs cold mismatch");

    // 4. Early client-disconnect synchronization check on TP=2
    eng_tp2.reset()?;
    let mut seen = 0usize;
    let (early, _) = eng_tp2.generate_stream(&prompt, 12, None, &mut |_| {
        seen += 1;
        seen < 4
    })?;
    assert_eq!(early.len(), 4);
    let (follow, _) = eng_tp2.chat_stream(&prompt, 6, None, &mut |_| true)?;
    assert_eq!(&follow[..6], &out2[..6]);

    // 5. BurstEdit (`prediction_tokens`) + SWA-8 wrap speculative verification (`m in 2..=4`)
    //    must match plain M=1 bit-for-bit even across partial rejections and Turn-2 PrefixSlot restore!
    eng_tp1.reset()?;
    let (plain_ref, _) = eng_tp1.generate_stream(&prompt, 20, None, &mut |_| true)?;

    // Build a prediction buffer whose first 5 tokens match `plain_ref[0..5]`, then diverge (forcing partial rollback
    // past SWA-8 wrap at `pos > 20`), then match `plain_ref[7..14]` (testing warm forward cursor re-lock!).
    let mut pred_buf = prompt[prompt.len() - 3..].to_vec();
    pred_buf.extend_from_slice(&plain_ref[..5]);
    pred_buf.push((plain_ref[5] + 1) % 120 + 1); // mismatch -> partial rejection!
    pred_buf.extend_from_slice(&plain_ref[6..14]);

    eng_tp1.reset()?;
    let (burst_out, burst_stats) = eng_tp1.chat_stream_with_prediction(
        &prompt,
        20,
        None,
        Some(&pred_buf),
        &[],
        &mut |_| true,
    )?;
    assert_eq!(burst_out, plain_ref, "Flint BurstEdit verification diverged from plain M=1");
    assert!(burst_stats.drafted > 0, "expected Flint ShadowBurstDrafter to draft from prediction_tokens");

    // Turn-2 PrefixSlot restore after mixed verify_batch + M=1 steps must match cold run!
    let mut turn2_b = prompt.clone();
    turn2_b.extend_from_slice(&burst_out);
    turn2_b.extend_from_slice(&[5, 11, 17, 29]);
    let (t2_burst, t2_st) = eng_tp1.chat_stream_with_prediction(
        &turn2_b,
        10,
        None,
        Some(&pred_buf),
        &[],
        &mut |_| true,
    )?;
    assert_eq!(t2_st.cached_tokens, prompt.len() + burst_out.len() - 1);
    eng_tp1.reset()?;
    let (t2_cold, _) = eng_tp1.generate_stream(&turn2_b, 10, None, &mut |_| true)?;
    assert_eq!(t2_burst, t2_cold, "Flint Turn-2 after BurstEdit diverged from cold M=1");

    Ok(())
}

fn put_kv_u32_arr(v: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 4);
    put_u64(v, vals.len() as u64);
    for &x in vals {
        put_u32(v, x);
    }
}

fn pack_q8_0_local(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for ch in vals.chunks_exact(32) {
        let amax = ch.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for &v in ch {
            out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    out
}

fn build_toy_dflash_for_flint(path: &Path, h: usize, target_layers: &[u32], block_size: usize) -> Result<()> {
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 128usize;
    let n_ff = 256usize;
    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "dflash"));
    kv!(put_kv_u32(&mut kv, "dflash.block_count", 1));
    kv!(put_kv_u32(&mut kv, "dflash.embedding_length", h as u32));
    kv!(put_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "dflash.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "dflash.rope.freq_base", 1_000_000.0));
    kv!(put_kv_u32(&mut kv, "dflash.attention.sliding_window", 64));
    kv!(put_kv_bool_arr(&mut kv, "dflash.attention.sliding_window_pattern", &[true]));
    kv!(put_kv_u32(&mut kv, "dflash.block_size", block_size as u32));
    kv!(put_kv_u32_arr(&mut kv, "dflash.target_layers", target_layers));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", 3));

    let mut ts = Vec::new();
    let mut sd = 7100u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        let vals: Vec<f32> = gen_f32(ne, *sd, scale).into_iter().map(|v| v + bias).collect();
        ts.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    };
    let push_q8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        let vals = gen_f32(ne, *sd, scale);
        ts.push(TensorDef { name, dims, ty: 8, bytes: pack_q8_0_local(&vals) });
    };

    let taps = target_layers.len() * h;
    push_q8(&mut ts, &mut sd, "fc.weight".into(), vec![taps as u64, h as u64], 0.05);
    push_f32(&mut ts, &mut sd, "enc.output_norm.weight".into(), vec![h as u64], 0.1, 1.0);
    push_f32(&mut ts, &mut sd, "output_norm.weight".into(), vec![h as u64], 0.1, 1.0);
    let pfx = |s: &str| format!("blk.0.{s}");
    push_f32(&mut ts, &mut sd, pfx("attn_norm.weight"), vec![h as u64], 0.1, 1.0);
    push_f32(&mut ts, &mut sd, pfx("ffn_norm.weight"), vec![h as u64], 0.1, 1.0);
    push_f32(&mut ts, &mut sd, pfx("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
    push_f32(&mut ts, &mut sd, pfx("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
    push_q8(&mut ts, &mut sd, pfx("attn_q.weight"), vec![h as u64, (nh * hd) as u64], 0.05);
    push_q8(&mut ts, &mut sd, pfx("attn_k.weight"), vec![h as u64, (nkv * hd) as u64], 0.05);
    push_q8(&mut ts, &mut sd, pfx("attn_v.weight"), vec![h as u64, (nkv * hd) as u64], 0.05);
    push_q8(&mut ts, &mut sd, pfx("attn_output.weight"), vec![(nh * hd) as u64, h as u64], 0.05);
    push_q8(&mut ts, &mut sd, pfx("ffn_gate.weight"), vec![h as u64, n_ff as u64], 0.05);
    push_q8(&mut ts, &mut sd, pfx("ffn_up.weight"), vec![h as u64, n_ff as u64], 0.05);
    push_q8(&mut ts, &mut sd, pfx("ffn_down.weight"), vec![n_ff as u64, h as u64], 0.05);
    write_gguf(path, &kv, n_kv, &ts)
}

#[test]
fn flint_tp2_dflash_matches_plain_tp2_and_early_stop() -> Result<()> {
    let n_dev = Device::count().unwrap_or(0);
    if n_dev == 0 {
        eprintln!("skip: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("toy-flint.gguf");
    let df_path = tmp.path().join("Flint-DFlash2-toy.gguf");
    build_toy_flint(&gg_path)?;
    build_toy_dflash_for_flint(&df_path, 128, &[0, 1], 8)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt: Vec<u32> = vec![3, 7, 11, 19, 23, 29, 31, 37];

    // 1. Plain TP=2 baseline (real 2-GPU when available, else simulated single-GPU TP=2).
    let mut plain_tp2 = if n_dev >= 2 {
        CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 2, Some("0,1"))?
    } else {
        CudaEngine::open_flint_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32)?
    };
    let (plain_out, _) = plain_tp2.generate_stream(&prompt, 20, None, &mut |_| true)?;
    drop(plain_tp2);

    // 2. TP=2 with DFlash-2 attached (rank-0 drafter + TpDraftSync).
    let mut df_tp2 = if n_dev >= 2 {
        CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 2, Some("0,1"))?
    } else {
        CudaEngine::open_flint_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32)?
    };
    assert!(df_tp2.attach_dflash(&df_path, &g, &sc)?);
    assert!(df_tp2.has_dflash());
    assert!(df_tp2.backend_summary().contains("dflash"));

    let (df_out, df_stats) = df_tp2.generate_stream(&prompt, 20, None, &mut |_| true)?;
    assert_eq!(df_out, plain_out, "Flint TP=2 DFlash diverged from plain TP=2");
    assert!(df_stats.drafted > 0, "expected Flint TP=2 DFlash to draft tokens");

    // 3. Early client disconnect (`sink` returns false after 5 tokens) must not deadlock rank 1.
    df_tp2.reset()?;
    let mut seen = 0usize;
    let (short_out, _) = df_tp2.generate_stream(&prompt, 20, None, &mut |_| {
        seen += 1;
        seen < 5
    })?;
    assert_eq!(short_out.len(), 5);
    assert_eq!(short_out, plain_out[..5]);

    // 4. Sampled (T > 0) TP=2 DFlash-2: low-temp top_k=1 matches greedy, T=0.6 is seeded-reproducible
    //    and early disconnect does not deadlock rank 1.
    let near_greedy = cuda::CudaSampleCfg { temp: 1e-5, top_k: 1, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
    df_tp2.reset()?;
    let (ng_out, ng_st) = df_tp2.chat_stream_with_prediction(&prompt, 16, Some((&near_greedy, 7)), None, &[], &mut |_| true)?;
    assert_eq!(ng_out, plain_out[..16], "Flint TP=2 sampled (top_k=1) DFlash diverged from greedy");
    assert!(ng_st.drafted > 0, "expected Flint TP=2 sampled DFlash to draft tokens");

    let scfg = cuda::CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    df_tp2.reset()?;
    let (s1, s1_st) = df_tp2.chat_stream_with_prediction(&prompt, 16, Some((&scfg, 42)), None, &[], &mut |_| true)?;
    df_tp2.reset()?;
    let (s2, _) = df_tp2.chat_stream_with_prediction(&prompt, 16, Some((&scfg, 42)), None, &[], &mut |_| true)?;
    assert_eq!(s1, s2, "Flint TP=2 sampled DFlash must be seeded-reproducible");
    assert!(s1_st.drafted > 0);
    df_tp2.reset()?;
    let mut seen_s = 0usize;
    let (s_short, _) = df_tp2.chat_stream_with_prediction(&prompt, 16, Some((&scfg, 42)), None, &[], &mut |_| {
        seen_s += 1;
        seen_s < 6
    })?;
    assert_eq!(s_short, s1[..6]);

    Ok(())
}

#[test]
fn tp2_flint_burst_edit_matches_plain_greedy() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    init()?;
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("toy_flint_tp2_burst.gguf");
    let sc_path = gguf_path.with_extension("qsc");
    build_toy_flint(&gguf_path)?;
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let n_dev = Device::count()?;
    let prompt: Vec<u32> = vec![3, 7, 11, 19, 23, 29, 31, 37];
    let mut eng = if n_dev >= 2 {
        CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 2, Some("0,1"))?
    } else {
        CudaEngine::open_flint_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32)?
    };
    let (plain_out, plain_st) = eng.generate_stream(&prompt, 24, None, &mut |_| true)?;
    assert_eq!(plain_out.len(), 24);

    eng.reset()?;
    let (burst_out, burst_st) =
        eng.chat_stream_with_prediction(&prompt, 24, None, Some(&plain_out), &[], &mut |_| true)?;
    assert_eq!(burst_out, plain_out, "Flint TP=2 BurstEdit diverged from plain TP=2");
    assert!(burst_st.accepted > 0, "expected Flint TP=2 BurstEdit to accept drafted tokens");
    assert!(burst_st.rounds < plain_st.rounds);

    // Partial mismatch + early disconnect must not deadlock rank 1.
    let mut partial = plain_out.clone();
    partial[6] = (partial[6] + 1) % 256;
    eng.reset()?;
    let mut seen = 0usize;
    let (short_out, _) = eng.chat_stream_with_prediction(&prompt, 24, None, Some(&partial), &[], &mut |_| {
        seen += 1;
        seen < 12
    })?;
    assert_eq!(short_out, plain_out[..12]);
    Ok(())
}

#[test]
fn flint_cluster_rdma_tp2_matches_tp1_plain_dflash_burst_and_sampled() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu()
        || cuda::rdma::IbvLib::load().is_err()
        || cuda::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
    {
        eprintln!("[skip] flint_cluster_rdma_tp2: no CUDA/RoCEv2");
        return Ok(());
    }
    init()?;
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("toy_flint_cluster.gguf");
    let df_path = tmp.path().join("Flint-DFlash2-cluster-toy.gguf");
    build_toy_flint(&gguf_path)?;
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &gguf_path.with_extension("qsc"), 4096)?;
    let sc = sidecar::Sidecar::open(&gguf_path.with_extension("qsc"))?;
    build_toy_dflash_for_flint(&df_path, 128, &[0, 2], 4)?;

    let prompt: Vec<u32> = vec![3, 7, 11, 19, 23, 29, 31, 37];
    let mut tp1 = CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 1, Some("0"))?;
    let (l1, _) = tp1.eval_logits(&prompt)?;
    tp1.reset()?;
    let (ref_out, _) = tp1.generate_stream(&prompt, 16, None, &mut |_| true)?;
    drop(tp1);

    // 1. Plain + BurstEdit + sampled + eval_logits over RDMA cluster TP=2.
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let worker = std::thread::spawn(move || cuda::engine::run_cluster_worker_with_listener(listener, true, 0));
        let peer = cuda::cluster::PeerSpec::Direct { addr: addr.to_string() };
        let mut eng = CudaEngine::open_flint_cluster(&gguf_path, None, 128, 32, &peer)?;

        let (l2, _) = eng.eval_logits(&prompt)?;
        let cos = {
            let dot: f64 = l1.iter().zip(&l2).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let n1: f64 = l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let n2: f64 = l2.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (n1 * n2)
        };
        assert!(cos > 0.9995, "Flint cluster eval_logits cos={cos:.6}");

        eng.reset()?;
        let (out_plain, _) = eng.generate_stream(&prompt, 16, None, &mut |_| true)?;
        assert_eq!(out_plain, ref_out, "Flint cluster plain greedy mismatch");

        eng.reset()?;
        let (out_burst, st_burst) =
            eng.chat_stream_with_prediction(&prompt, 16, None, Some(&ref_out), &[], &mut |_| true)?;
        assert_eq!(out_burst, ref_out, "Flint cluster BurstEdit mismatch");
        assert!(st_burst.accepted > 0, "Flint cluster BurstEdit should accept tokens");

        // Sampled replay determinism
        let scfg = cuda::CudaSampleCfg { temp: 0.7, top_k: 16, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        eng.reset()?;
        let (sa, _) = eng.generate_stream(&prompt, 10, Some((&scfg, 42)), &mut |_| true)?;
        eng.reset()?;
        let (sb, _) = eng.generate_stream(&prompt, 10, Some((&scfg, 42)), &mut |_| true)?;
        assert_eq!(sa, sb, "Flint cluster sampled replay diverged");

        eng.shutdown_cluster();
        drop(eng);
        worker.join().expect("flint worker join")?;
    }

    // 2. DFlash-2 over RDMA cluster TP=2 (incl. early client cancel).
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let worker = std::thread::spawn(move || cuda::engine::run_cluster_worker_with_listener(listener, true, 0));
        let peer = cuda::cluster::PeerSpec::Direct { addr: addr.to_string() };
        let mut eng = CudaEngine::open_flint_cluster(&gguf_path, Some(&df_path), 128, 32, &peer)?;
        assert!(eng.has_dflash());

        let (out_df, st_df) = eng.generate_stream(&prompt, 16, None, &mut |_| true)?;
        assert_eq!(out_df, ref_out, "Flint cluster DFlash-2 greedy mismatch");
        assert!(st_df.drafted > 0, "Flint cluster DFlash-2 must draft tokens");

        // Early stop must not desync or hang Rank 1; follow-up turn must match.
        eng.reset()?;
        let mut seen = 0usize;
        let (short_out, _) = eng.generate_stream(&prompt, 16, None, &mut |_| {
            seen += 1;
            seen < 5
        })?;
        assert_eq!(short_out, ref_out[..5]);

        eng.reset()?;
        let (after_cancel, _) = eng.generate_stream(&prompt, 8, None, &mut |_| true)?;
        assert_eq!(after_cancel, ref_out[..8]);

        eng.shutdown_cluster();
        drop(eng);
        worker.join().expect("flint dflash worker join")?;
    }
    Ok(())
}

#[test]
fn flint_cuda_kv_snapshot_round_trip() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("toy-flint-snap.gguf");
    build_toy_flint(&gg_path)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let snap = tmp.path().join("flint.kv");

    let turn1: Vec<u32> = (0..18u32).map(|i| 1 + (i * 5) % 80).collect();
    let suffix: Vec<u32> = vec![4, 9, 14, 19];

    let mut r1 = cuda::FlintCuda::open_on_device(Device::get(0)?, &g, &sc, 128, 32)?;
    r1.set_kv_snapshot_path(Some(snap.clone()))?;
    let _ = r1.generate_stream(&turn1, 6, None, &mut |_| true)?;
    let saved_hist = r1.tok_hist().to_vec();
    assert!(r1.save_kv_snapshot()?);

    let mut turn2 = saved_hist.clone();
    turn2.extend_from_slice(&suffix);
    let mut ref_out = Vec::new();
    let hit1 = r1.restore_prefix_or_reset(&turn2)?;
    assert_eq!(hit1, saved_hist.len());
    let _ = r1.generate_stream(&turn2[hit1..], 8, None, &mut |t| { ref_out.push(t); true })?;

    let mut r2 = cuda::FlintCuda::open_on_device(Device::get(0)?, &g, &sc, 128, 32)?;
    r2.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(r2.restore_kv_snapshot()?);
    assert_eq!(r2.tok_hist(), saved_hist.as_slice());

    let mut got_out = Vec::new();
    let hit2 = r2.restore_prefix_or_reset(&turn2)?;
    assert_eq!(hit2, saved_hist.len());
    let _ = r2.generate_stream(&turn2[hit2..], 8, None, &mut |t| { got_out.push(t); true })?;
    assert_eq!(r2.last_prefix_hit, saved_hist.len());
    assert_eq!(got_out, ref_out, "FlintCuda restored Turn-2 output must be bit-exact");

    // Mismatched ctx -> ignored cleanly.
    let mut r_bad = cuda::FlintCuda::open_on_device(Device::get(0)?, &g, &sc, 256, 32)?;
    r_bad.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(!r_bad.restore_kv_snapshot()?);
    assert!(r_bad.tok_hist().is_empty());

    // Truncated/corrupt -> ignored cleanly.
    std::fs::write(&snap, b"QKC1short")?;
    assert!(!r2.restore_kv_snapshot()?);
    assert!(r2.tok_hist().is_empty());

    eprintln!("FlintCuda KV snapshot round-trip (hit={}, 8/8 bit-exact) PASSED!", saved_hist.len());
    Ok(())
}

#[test]
fn tp2_flint_eval_logits_batch_segmented_invariants() -> Result<()> {
    let n_dev = match Device::count() {
        Ok(n) if n > 0 => n,
        _ => return Ok(()),
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy_flint_tp2_batch.gguf");
    build_toy_flint(&path)?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng = if n_dev >= 2 {
        CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 2, Some("0,1"))?
    } else {
        CudaEngine::open_flint_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32)?
    };

    let prefix: [u32; 20] = [1, 7, 13, 29, 41, 53, 67, 83, 97, 101, 5, 19, 31, 43, 59, 71, 79, 89, 103, 107];
    let s0: [u32; 3] = [11, 22, 33];
    let s1: [u32; 5] = [44, 55, 66, 77, 88];
    let s2: [u32; 2] = [99, 105];
    let suffixes: [&[u32]; 3] = [&s0, &s1, &s2];

    let mut seq_ref = Vec::with_capacity(suffixes.len());
    for suf in &suffixes {
        eng.reset()?;
        let mut full = prefix.to_vec();
        full.extend_from_slice(suf);
        let (l, _) = eng.eval_logits(&full)?;
        seq_ref.push(l);
    }

    eng.reset()?;
    let (fwd, hit_fwd) = eng.eval_logits_batch(&prefix, &suffixes)?;
    assert_eq!(fwd.len(), suffixes.len());
    assert_eq!(hit_fwd, 2 * prefix.len());

    let rev_sufs: [&[u32]; 3] = [&s2, &s1, &s0];
    let (rev, hit_rev) = eng.eval_logits_batch(&prefix, &rev_sufs)?;
    assert!(hit_rev >= prefix.len());

    let mut max_seq_diff = 0.0f32;
    let mut max_rev_diff = 0.0f32;
    let mut min_cos = 1.0f64;
    for (i, (g_l, r_l)) in fwd.iter().zip(&seq_ref).enumerate() {
        let rev_l = &rev[suffixes.len() - 1 - i];
        let d_seq = g_l.iter().zip(r_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_rev = g_l.iter().zip(rev_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dot: f64 = g_l.iter().zip(r_l).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let na = g_l.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nb = r_l.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        min_cos = min_cos.min(dot / (na * nb));
        max_seq_diff = max_seq_diff.max(d_seq);
        max_rev_diff = max_rev_diff.max(d_rev);
    }
    eprintln!(
        "Flint TP=2 segmented eval_logits_batch: min_cos={min_cos:.6}, max_seq_diff={max_seq_diff:.6}, order_rev_diff={max_rev_diff:.6}"
    );
    assert!(min_cos > 0.998, "Flint TP=2 min_cos={min_cos:.6}");
    assert_eq!(max_rev_diff, 0.0, "Flint TP=2 order_rev_diff={max_rev_diff:.6}");

    let mut full0 = prefix.to_vec();
    full0.extend_from_slice(&s0);
    let (after, hit_after) = eng.eval_logits(&full0)?;
    assert_eq!(hit_after, prefix.len());
    let dot: f64 = after.iter().zip(&seq_ref[0]).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let na = after.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nb = seq_ref[0].iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    assert!(dot / (na * nb) > 0.998, "Flint TP=2 post-batch cos={:.6}", dot / (na * nb));
    Ok(())
}
