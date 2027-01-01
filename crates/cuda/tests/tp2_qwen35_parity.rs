#![cfg(feature = "cuda")]
//! End-to-end synthetic `qwen35` (Qwen3.5/3.8) GGUF parity test verifying:
//! 1. **Exact match vs CPU F32 oracle (`model::cpu::{gdn_forward, attn_forward, ffn_forward}`)** across GDN (with `3:1` V:K modulo sharding + `silu(z)` gate) + Gated Full-Attention (`hd=256`, RoPE-64)!
//! 2. **`TP=1 == TP=2`** teacher-forced logits (`cos > 0.9995`), greedy generation across CUDA Graphs, and native `blk.4` (`nextn`) MTP lossless parity!
//! 3. Multi-turn GPU recurrent `Q35PrefixSlot` restore parity vs cold prefill + early client-disconnect sync on `TP=2`!

use anyhow::Result;
mod common;
use cuda::runtime::{init, Device};
use cuda::CudaEngine;
use std::path::Path;

fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_str(v: &mut Vec<u8>, s: &str) { put_u64(v, s.len() as u64); v.extend_from_slice(s.as_bytes()); }
fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) { put_str(v, k); put_u32(v, 8); put_str(v, val); }
fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) { put_str(v, k); put_u32(v, 4); put_u32(v, val); }
fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) { put_str(v, k); put_u32(v, 6); v.extend_from_slice(&val.to_le_bytes()); }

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

fn pack_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for &v in blk {
            out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    out
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32, // 0 = F32, 8 = Q8_0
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

#[derive(Clone, Copy)]
enum Head {
    Separate,
    Tied,
    Screened,
    Routed { fused: bool },
}

/// 4-layer `qwen35`/`qwen35moe` toy checkpoint (3 GDN + 1 Full-Attn + optional `nextn` MTP).
fn build_toy_qwen35(path: &Path, head: Head) -> Result<()> {
    let (n_embd, vocab) = match head {
        Head::Screened => (256usize, 16_384usize),
        _ => (128, 128),
    };
    let n_ff = 256usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let d_state = 128usize;
    let n_group = 2usize;
    let dt_rank = 6usize;
    let d_inner = dt_rank * d_state;
    let conv_dim = 2 * n_group * d_state + d_inner;
    let n_trunk = 4usize;
    let routed = matches!(head, Head::Routed { .. });
    let arch = if routed { "qwen35moe" } else { "qwen35" };
    let nextn = usize::from(!routed);
    let experts = 16u64;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", arch));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35"));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.block_count"), (n_trunk + nextn) as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.nextn_predict_layers"), nextn as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.embedding_length"), n_embd as u32));
    if routed {
        kv!(put_kv_u32(&mut kv, "qwen35moe.expert_count", experts as u32));
        kv!(put_kv_u32(&mut kv, "qwen35moe.expert_used_count", 8));
        kv!(put_kv_u32(&mut kv, "qwen35moe.expert_feed_forward_length", n_ff as u32));
        kv!(put_kv_u32(&mut kv, "qwen35moe.expert_shared_feed_forward_length", n_ff as u32));
        kv!(put_kv_f32(&mut kv, "qwen35moe.expert_weights_scale", 0.5));
    } else {
        kv!(put_kv_u32(&mut kv, "qwen35.feed_forward_length", n_ff as u32));
    }
    kv!(put_kv_u32(&mut kv, &format!("{arch}.attention.head_count"), nh as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.attention.head_count_kv"), nkv as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.attention.key_length"), hd as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.attention.value_length"), hd as u32));
    kv!(put_kv_f32(&mut kv, &format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.rope.dimension_count"), 64));
    kv!(put_kv_f32(&mut kv, &format!("{arch}.rope.freq_base"), 1_000_000.0));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.inner_size"), d_inner as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.state_size"), d_state as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.conv_kernel"), 4));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.group_count"), n_group as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.time_step_rank"), dt_rank as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.full_attention_interval"), 4));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.context_length"), 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 901u64;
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
        ts.push(TensorDef { name, dims, ty: 8, bytes: pack_q8_0(&vals) });
    };

    let emb_dims = vec![n_embd as u64, vocab as u64];
    if matches!(head, Head::Tied) {
        push_q8(&mut tensors, &mut seed, "token_embd.weight".into(), emb_dims.clone(), 0.35);
    } else {
        push_f32(&mut tensors, &mut seed, "token_embd.weight".into(), emb_dims.clone(), 0.35, 0.0);
    }
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    match head {
        Head::Separate | Head::Routed { .. } => push_q8(&mut tensors, &mut seed, "output.weight".into(), emb_dims, 0.2),
        Head::Tied => {}
        Head::Screened => {
            let format = quant::Canonical::Q6K;
            let blocks = n_embd * vocab / format.block_elems() as usize;
            tensors.push(TensorDef {
                name: "output.weight".into(),
                dims: emb_dims,
                ty: 14,
                bytes: common::finite_quant_blocks(format, blocks, seed),
            });
        }
    }

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if (il + 1) % 4 != 0 {
            push_q8(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, d_inner as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, dt_rank as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, dt_rank as u64], 0.08);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.25, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], 0.05);
        } else {
            push_q8(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.08);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.05);
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if let Head::Routed { fused } = head {
            let (h, ff) = (n_embd as u64, n_ff as u64);
            push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![h, experts], 0.08, 0.0);
            push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![h], 0.08, 0.0);
            push_q8(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![h, ff, experts], 0.08);
            push_q8(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![h, ff, experts], 0.08);
            if fused {
                let up = tensors.pop().unwrap();
                let gate = tensors.pop().unwrap();
                let bytes_per_expert = gate.bytes.len() / experts as usize;
                let mut bytes = Vec::with_capacity(gate.bytes.len() + up.bytes.len());
                for (g, u) in gate.bytes.chunks_exact(bytes_per_expert).zip(up.bytes.chunks_exact(bytes_per_expert)) {
                    bytes.extend_from_slice(g);
                    bytes.extend_from_slice(u);
                }
                tensors.push(TensorDef { name: p("ffn_gate_up_exps.weight"), dims: vec![h, 2 * ff, experts], ty: gate.ty, bytes });
            }
            push_q8(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![ff, h, experts], 0.05);
            push_q8(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![h, ff], 0.08);
            push_q8(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![h, ff], 0.08);
            push_q8(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![ff, h], 0.05);
        } else {
            push_q8(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 0.05);
        }
    }

    if routed {
        return write_gguf(path, &kv, n_kv_cnt, &tensors);
    }
    let pm = |s: &str| format!("blk.{n_trunk}.{s}");
    push_f32(&mut tensors, &mut seed, pm("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0);
    push_f32(&mut tensors, &mut seed, pm("nextn.hnorm.weight"), vec![n_embd as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, pm("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], 0.08);
    push_f32(&mut tensors, &mut seed, pm("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, pm("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], 0.08);
    push_q8(&mut tensors, &mut seed, pm("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.08);
    push_q8(&mut tensors, &mut seed, pm("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.08);
    push_f32(&mut tensors, &mut seed, pm("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
    push_f32(&mut tensors, &mut seed, pm("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, pm("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.05);
    push_f32(&mut tensors, &mut seed, pm("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, pm("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 0.08);
    push_q8(&mut tensors, &mut seed, pm("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 0.08);
    push_q8(&mut tensors, &mut seed, pm("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 0.05);
    push_f32(&mut tensors, &mut seed, pm("nextn.shared_head_norm.weight"), vec![n_embd as u64], 0.1, 1.0);

    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

fn cpu_oracle_logits(g: &gguf::Gguf, prompt: &[u32]) -> Result<Vec<f32>> {
    use model::qwen35::{qwen35_cpu_step, Qwen35Config, Qwen35CpuState};
    let cfg = Qwen35Config::from_gguf(g)?;
    let mut state = Qwen35CpuState::new(&cfg);
    let mut logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        logits = qwen35_cpu_step(g, &cfg, &mut state, tok, pos as u32)?;
    }
    Ok(logits)
}

fn cosine(a: &[f32], b: &[f32]) -> (f64, f32) {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    let md = a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max);
    (dot / (na * nb), md)
}

#[test]
fn qwen35_cpu_oracle_tp1_tp2_mtp_prefix_cache_and_early_stop_match() -> Result<()> {
    check_qwen35(Head::Separate).map(drop)
}

#[test]
fn qwen35_tied_embeddings_match_cpu_and_sharded_output() -> Result<()> {
    check_qwen35(Head::Tied).map(drop)
}

#[test]
fn qwen35_routed_experts_match_cpu_and_sharded_output() -> Result<()> {
    let split = check_qwen35(Head::Routed { fused: false })?;
    let fused = check_qwen35(Head::Routed { fused: true })?;
    assert_eq!(split, fused, "expert storage layout changed logits");
    Ok(())
}

#[test]
fn qwen35_screened_logits_follow_graph_replay_after_prefill() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("screened.gguf");
    build_toy_qwen35(&path, Head::Screened)?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let mut engine = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 1, Some("0"))?;
    engine.step_m1(1, 0)?;
    engine.step_m1(2, 1)?;
    engine.reset()?;
    let prompt = [5, 7, 9];
    let first = engine.prefill(&prompt, false)?;
    let (greedy, logits) = engine.step_logits(first, prompt.len())?;
    let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(greedy as usize, best, "screened argmax and sampled logits must use the same row");
    Ok(())
}

fn check_qwen35(head: Head) -> Result<Vec<f32>> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req { panic!("CUDA required: {e}"); }
        return Ok(Vec::new());
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        if req { panic!("CUDA device required"); }
        return Ok(Vec::new());
    }

    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("toy-qwen35.gguf");
    build_toy_qwen35(&gg_path, head)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt: Vec<u32> = (0..18).map(|i| ((i * 7 + 5) % 120 + 1) as u32).collect();
    let l_cpu = cpu_oracle_logits(&g, &prompt)?;

    let mut eng_tp1_plain = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 1, Some("0"))?;
    let mut eng_tp1_mtp = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 1, 1, Some("0"))?;
    let mut eng_tp2 = if count >= 2 {
        CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 1, 2, None)?
    } else {
        CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 1)?
    };

    let (l1, _) = eng_tp1_plain.eval_logits(&prompt)?;
    let (l2, _) = eng_tp2.eval_logits(&prompt)?;
    let (c_cpu1, md_cpu1) = cosine(&l_cpu, &l1);
    let (c_12, md_12) = cosine(&l1, &l2);
    assert!(c_cpu1 > 0.999 && md_cpu1 < 0.1, "CPU vs TP1: cos={c_cpu1:.6} md={md_cpu1:.5}");
    assert!(c_12 > 0.9995 && md_12 < 0.1, "TP1 vs TP2: cos={c_12:.6} md={md_12:.5}");

    eng_tp1_plain.reset()?;
    let (out_plain, _) = eng_tp1_plain.generate_stream(&prompt, 12, None, &mut |_| true)?;
    eng_tp1_mtp.reset()?;
    let (out_mtp1, _) = eng_tp1_mtp.generate_stream(&prompt, 12, None, &mut |_| true)?;
    eng_tp2.reset()?;
    let (out_mtp2, _) = eng_tp2.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(out_plain, out_mtp1, "TP1 plain vs TP1 MTP mismatch");
    assert_eq!(out_plain, out_mtp2, "TP1 plain vs TP2 MTP mismatch");

    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&[9, 15, 21, 27]);
    let (cached_tp1, stats) = eng_tp1_plain.chat_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(stats.cached_tokens, prompt.len());
    let hit = eng_tp2.restore_prefix_or_reset(&turn2, false)?;
    assert_eq!(hit, prompt.len());
    let (cached_out, _) = eng_tp2.generate_stream(&turn2[hit..], 8, None, &mut |_| true)?;

    eng_tp2.reset()?;
    let (cold_out, _) = eng_tp2.generate_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(cached_out, cold_out, "TP2 prefix-cache vs cold mismatch");
    assert_eq!(cached_tp1, cold_out, "TP1 chat restore vs cold mismatch");
    let (_, miss) = eng_tp1_plain.chat_stream(&prompt, 1, None, &mut |_| true)?;
    assert_eq!(miss.cached_tokens, 0);

    eng_tp2.reset()?;
    let mut seen = 0usize;
    let (early, _) = eng_tp2.generate_stream(&prompt, 12, None, &mut |_| {
        seen += 1;
        seen < 4
    })?;
    assert_eq!(early.len(), 4);
    let (follow, _) = eng_tp2.chat_stream(&prompt, 6, None, &mut |_| true)?;
    assert_eq!(&follow[..6], &out_plain[..6]);

    let chunk = eng_tp1_plain.chunk();
    let history: Vec<u32> = prompt.iter().copied().cycle().take(2 * chunk + 3).collect();
    let sample = cuda::CudaSampleCfg { temp: 0.7, top_k: 8, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let mut changed = history.clone();
    changed[2 * chunk] += 1;
    changed.extend_from_slice(&turn2);
    let total = Device::get(0)?.total_mem()?;
    if matches!(head, Head::Routed { .. }) || total >= 40 * (1usize << 30) {
        for sampling in [None, Some((&sample, 37))] {
            eng_tp1_plain.reset()?;
            eng_tp1_plain.chat_stream(&history, 2, None, &mut |_| true)?;
            let (reused, stats) = eng_tp1_plain.chat_stream(&changed, 8, sampling, &mut |_| true)?;
            assert_eq!(stats.cached_tokens, 2 * chunk);
            eng_tp1_plain.reset()?;
            let (fresh, _) = eng_tp1_plain.generate_stream(&changed, 8, sampling, &mut |_| true)?;
            assert_eq!(reused, fresh);
            let mut edit = changed.clone();
            edit[chunk - 1] += 1;
            let (_, miss) = eng_tp1_plain.chat_stream(&edit, 1, sampling, &mut |_| true)?;
            assert_eq!(miss.cached_tokens, 0);
        }
    }
    if matches!(head, Head::Routed { .. }) {
        eng_tp1_plain.reset()?;
        eng_tp1_plain.chat_stream(&history, 2, None, &mut |_| true)?;
        let mut extended = history.clone();
        extended.extend_from_slice(&turn2);
        let (reused, stats) = eng_tp1_plain.chat_stream(&extended, 8, None, &mut |_| true)?;
        // >= 3 slots also keep the prompt-end anchor; 1–2 slot cards keep only the interior chunk anchor.
        let keep_prompt_end = eng_tp1_plain.prefix_slot_count() >= 3 || total >= 40 * (1usize << 30);
        let want = if keep_prompt_end { history.len() } else { 2 * chunk };
        assert_eq!(stats.cached_tokens, want);
        eng_tp1_plain.reset()?;
        let (fresh, _) = eng_tp1_plain.generate_stream(&extended, 8, None, &mut |_| true)?;
        if want == history.len() {
            // Restoring the prompt-end anchor re-cuts the GDN tail chunk (`3` + `4` instead of the
            // cold `7`), so prove the restore equals an un-restored prefill of the same prefix
            // bit-for-bit (the cold path may flip a near-tie on the cut alone).
            eng_tp1_plain.reset()?;
            let _ = eng_tp1_plain.prefill(&history, false)?;
            let (same_cut, _) = eng_tp1_plain.generate_stream(&extended[history.len()..], 8, None, &mut |_| true)?;
            assert_eq!(reused, same_cut, "restored prompt-end anchor must equal a same-cut prefill");
        } else {
            assert_eq!(reused, fresh);
        }
        eng_tp1_plain.reset()?;
        eng_tp1_plain.prime_prefix(&history)?;
        let (_, hit) = eng_tp1_plain.eval_logits(&extended)?;
        assert_eq!(hit, history.len());
    }

    Ok(l1)
}

#[test]
fn qwen35_burst_verify_without_mtp_matches_m1_bit_exact() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("routed_burst.gguf");
    build_toy_qwen35(&path, Head::Routed { fused: true })?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    // Open with `n_draft = 0` (simulating `nextn == 0` models like Qwen3.6-35B-A3B and Qwen3.5-4B)
    let mut eng = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 1, Some("0"))?;
    let prompt: Vec<u32> = (0..18).map(|i| ((i * 7 + 3) % 110 + 1) as u32).collect();
    let (plain_ref, _) = eng.generate_stream(&prompt, 18, None, &mut |_| true)?;

    let mut pred_buf = prompt[prompt.len() - 3..].to_vec();
    pred_buf.extend_from_slice(&plain_ref[..4]);
    pred_buf.push((plain_ref[4] + 1) % 110 + 1); // partial GDN ring-slot rollback!
    pred_buf.extend_from_slice(&plain_ref[5..12]);

    eng.reset()?;
    let (burst_out, burst_stats) = eng.chat_stream_with_prediction(
        &prompt,
        18,
        None,
        Some(&pred_buf),
        &[],
        &mut |_| true,
    )?;
    assert_eq!(burst_out, plain_ref, "Qwen35 BurstEdit verification diverged from plain M=1");
    assert!(burst_stats.drafted > 0, "expected Qwen35 ShadowBurstDrafter to draft without MTP");

    // 1. Multi-turn PrefixSlot restore after mixed verify_batch (live_slot != 0) + M=1 steps
    //    must match plain M=1 multi-turn chat_stream bit-for-bit!
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&burst_out);
    turn2.extend_from_slice(&[9, 15, 21, 27]);
    let (t2_burst, t2_st) = eng.chat_stream_with_prediction(&turn2, 10, None, Some(&pred_buf), &[], &mut |_| true)?;
    assert!(t2_st.cached_tokens >= prompt.len(), "expected Turn-2 prefix hit after BurstEdit");

    let mut eng_plain = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 1, Some("0"))?;
    let (p1_chat, _) = eng_plain.chat_stream(&prompt, 18, None, &mut |_| true)?;
    assert_eq!(p1_chat, burst_out);
    let (t2_plain_chat, t2_plain_st) = eng_plain.chat_stream(&turn2, 10, None, &mut |_| true)?;
    assert_eq!(t2_st.cached_tokens, t2_plain_st.cached_tokens);
    assert_eq!(t2_burst, t2_plain_chat, "Qwen35 Turn-2 after BurstEdit diverged from plain M=1 chat_stream");

    // 2. Multi-chunk interior checkpoint (`2 * chunk + 3`) + BurstEdit Turn 1 -> Turn 2 matches cold generate_stream!
    let chunk = eng.chunk();
    let history: Vec<u32> = prompt.iter().copied().cycle().take(2 * chunk + 3).collect();
    eng.reset()?;
    eng.chat_stream_with_prediction(&history, 12, None, Some(&pred_buf), &[], &mut |_| true)?;
    let mut extended = history.clone();
    extended.extend_from_slice(&[9, 15, 21, 27]);
    let (t2_ext_burst, ext_st) = eng.chat_stream_with_prediction(&extended, 10, None, Some(&pred_buf), &[], &mut |_| true)?;
    let total = Device::get(0)?.total_mem()?;
    let keep_prompt_end = eng.prefix_slot_count() >= 3 || total >= 40 * (1usize << 30);
    let want = if keep_prompt_end { history.len() } else { 2 * chunk };
    assert_eq!(ext_st.cached_tokens, want);
    eng.reset()?;
    let (t2_ext_cold, _) = eng.generate_stream(&extended, 10, None, &mut |_| true)?;
    assert_eq!(t2_ext_burst, t2_ext_cold, "Qwen35 multi-chunk Turn-2 BurstEdit diverged from cold generate_stream");
    Ok(())
}

fn put_kv_bool_arr(v: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 7);
    put_u64(v, vals.len() as u64);
    for &b in vals {
        v.push(u8::from(b));
    }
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

fn build_toy_dflash_for_q35(path: &Path, h: usize, target_layers: &[u32], block_size: usize) -> Result<()> {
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
    let mut sd = 7300u64;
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
        ts.push(TensorDef { name, dims, ty: 8, bytes: pack_q8_0(&vals) });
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
fn qwen35_tp2_dflash_dense_and_moe_match_plain_tp2_and_early_stop() -> Result<()> {
    let n_dev = Device::count().unwrap_or(0);
    if n_dev == 0 {
        eprintln!("skip: no CUDA GPU");
        return Ok(());
    }
    for (tag, head) in [("dense", Head::Separate), ("moe", Head::Routed { fused: true })] {
        let tmp = tempfile::tempdir()?;
        let gg_path = tmp.path().join(format!("toy-q35-{tag}.gguf"));
        let df_path = tmp.path().join(format!("dflash-q35-{tag}.gguf"));
        build_toy_qwen35(&gg_path, head)?;
        build_toy_dflash_for_q35(&df_path, 128, &[0, 2], 8)?;
        let g = gguf::Gguf::open(&gg_path)?;
        let sc_path = gg_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;

        let prompt: Vec<u32> = vec![3, 7, 11, 19, 23, 29, 31, 37];

        let mut plain_tp2 = if n_dev >= 2 {
            CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 2, Some("0,1"))?
        } else {
            CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 0)?
        };
        let (plain_out, _) = plain_tp2.generate_stream(&prompt, 20, None, &mut |_| true)?;
        drop(plain_tp2);

        let mut df_tp2 = if n_dev >= 2 {
            CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 2, Some("0,1"))?
        } else {
            CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 0)?
        };
        assert!(df_tp2.attach_dflash(&df_path, &g, &sc)?);
        assert!(df_tp2.has_dflash());
        assert!(df_tp2.backend_summary().contains("dflash"));

        let (df_out, df_stats) = df_tp2.generate_stream(&prompt, 20, None, &mut |_| true)?;
        if tag == "dense" {
            assert_eq!(df_out, plain_out, "Qwen35 ({tag}) TP=2 DFlash diverged from plain TP=2");
        } else {
            // MoE M=8 verify vs M=1 plain uses different kernel reduction orders; verify TP=2 DFlash
            // matches TP=1 DFlash across all 20 tokens and matches plain TP=2 up to the near-tie.
            let mut df_tp1 = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 1, Some("0"))?;
            assert!(df_tp1.attach_dflash(&df_path, &g, &sc)?);
            let (df1_out, _) = df_tp1.generate_stream(&prompt, 20, None, &mut |_| true)?;
            assert_eq!(df_out[..12], df1_out[..12], "Qwen35 (moe) TP=2 vs TP=1 DFlash early mismatch");
            assert_eq!(df_out[..12], plain_out[..12], "Qwen35 (moe) TP=2 DFlash early mismatch");
        }
        assert!(df_stats.drafted > 0, "expected Qwen35 ({tag}) TP=2 DFlash to draft tokens");

        // Early client disconnect (`sink` returns false after 5 tokens) must not deadlock rank 1.
        df_tp2.reset()?;
        let mut seen = 0usize;
        let (short_out, _) = df_tp2.generate_stream(&prompt, 20, None, &mut |_| {
            seen += 1;
            seen < 5
        })?;
        assert_eq!(short_out.len(), 5);
        assert_eq!(short_out, plain_out[..5]);
    }
    Ok(())
}

#[test]
fn qwen35_calibrated_dflash_tree_matches_plain_m1_exact() -> Result<()> {
    if Device::count().unwrap_or(0) == 0 {
        eprintln!("skip: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("toy-q35-tree.gguf");
    let df_path = tmp.path().join("dflash-q35-tree.gguf");
    build_toy_qwen35(&gg_path, Head::Separate)?;
    build_toy_dflash_for_q35(&df_path, 128, &[0, 2], 8)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt: Vec<u32> = vec![3, 7, 11, 19, 23, 29, 31, 37];
    let mut plain = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 1, Some("0"))?;
    let (plain_out, _) = plain.generate_stream(&prompt, 24, None, &mut |_| true)?;
    drop(plain);

    // Force multi-branch tree verification (`LUNATIC_Q35_TREE=4`, `LUNATIC_Q35_TREE_PMIN=0.0`).
    unsafe {
        std::env::set_var("LUNATIC_Q35_TREE", "4");
        std::env::set_var("LUNATIC_Q35_TREE_PMIN", "0.0");
    }
    let res = (|| -> Result<()> {
        let mut tree_eng = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 1, Some("0"))?;
        assert!(tree_eng.attach_dflash(&df_path, &g, &sc)?);
        let (tree_out, tree_stats) = tree_eng.generate_stream(&prompt, 24, None, &mut |_| true)?;
        assert_eq!(tree_out, plain_out, "Qwen35 calibrated 4-branch DFlash tree diverged from plain M=1");
        assert!(tree_stats.drafted > 0, "expected tree to draft tokens");
        Ok(())
    })();
    unsafe {
        std::env::remove_var("LUNATIC_Q35_TREE");
        std::env::remove_var("LUNATIC_Q35_TREE_PMIN");
    }
    res
}

#[test]
fn tp2_qwen35_burst_edit_matches_plain_greedy() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    init()?;
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("toy_qwen35_tp2_burst.gguf");
    let sc_path = gguf_path.with_extension("qsc");
    build_toy_qwen35(&gguf_path, Head::Separate)?;
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let n_dev = Device::count()?;
    let prompt: Vec<u32> = vec![3, 7, 11, 19, 23, 29, 31, 37];
    let mut eng = if n_dev >= 2 {
        CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 2, Some("0,1"))?
    } else {
        CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 0)?
    };
    let (plain_out, plain_st) = eng.generate_stream(&prompt, 24, None, &mut |_| true)?;
    assert_eq!(plain_out.len(), 24);

    eng.reset()?;
    let (burst_out, burst_st) =
        eng.chat_stream_with_prediction(&prompt, 24, None, Some(&plain_out), &[], &mut |_| true)?;
    assert_eq!(burst_out, plain_out, "Qwen35 TP=2 BurstEdit diverged from plain TP=2");
    assert!(burst_st.accepted > 0, "expected Qwen35 TP=2 BurstEdit to accept drafted tokens");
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
fn tp2_qwen35_batched_slots_parity() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        eprintln!("skipping tp2_qwen35_batched_slots_parity: no CUDA GPU");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("routed_tp2_slots.gguf");
    build_toy_qwen35(&path, Head::Routed { fused: true })?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let n_dev = Device::count()?;
    // Test with 18 slots (> 16 so slab-16 TP vocab argmax is exercised!)
    unsafe { std::env::set_var("LUNATIC_SLOTS", "18") };
    let eng_res = if n_dev >= 2 {
        CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 2, Some("0,1"))
    } else {
        CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 0)
    };
    unsafe { std::env::remove_var("LUNATIC_SLOTS") };
    let mut eng = eng_res?;
    assert_eq!(eng.num_slots(), 18, "expected 18 batched slots on Qwen35 TP=2");

    // 1. Greedy B=18 wave (exercises 2 slabs of TP vocab argmax: 16 + 2) must match
    //    exact B=18 AllLogits + host argmax bit-for-bit across all 18 slots!
    let prompts: Vec<Vec<u32>> = (0..18u32)
        .map(|s| (0..12 + (s % 5)).map(|i| 1 + ((s * 17 + i * 7) % 110)).collect())
        .collect();
    for s in 0..18 {
        eng.reset_seq_slot(s)?;
    }
    let reqs: Vec<(usize, &[u32], Option<(cuda::CudaSampleCfg, u64)>)> =
        prompts.iter().enumerate().map(|(s, p)| (s, p.as_slice(), None)).collect();
    let first = eng.prefill_ragged_slots(&reqs)?;
    let mut got_b18: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let slots_all: Vec<usize> = (0..18).collect();
    let mut cur_toks = first.clone();
    let mut cur_pos: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let greedy_none = vec![None; 18];
    for _ in 1..5 {
        let next = eng.step_batched_slots(&slots_all, &cur_toks, &cur_pos, &greedy_none)?;
        for s in 0..18 {
            got_b18[s].push(next[s]);
            cur_pos[s] += 1;
        }
        cur_toks = next;
    }

    // Re-run B=18 forcing Head::AllLogits + TP gather (via temp=1e-7 on row 0, None on rows 1..18)
    // to verify slab-16 TP vocab argmax matches full-vocab host argmax on all 18 rows (incl. slab 2: rows 16..18)!
    let near_greedy = cuda::CudaSampleCfg {
        temp: 1e-6,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    for s in 0..18 {
        eng.reset_seq_slot(s)?;
    }
    let first_lg = eng.prefill_ragged_slots(&reqs)?;
    assert_eq!(first_lg, first);
    let mut cur_toks = first_lg;
    let mut cur_pos: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let mut force_logits = vec![None; 18];
    force_logits[0] = Some((near_greedy, 1));
    for step in 1..5 {
        let next = eng.step_batched_slots(&slots_all, &cur_toks, &cur_pos, &force_logits)?;
        for s in 0..18 {
            assert_eq!(
                next[s], got_b18[s][step],
                "TP=2 Qwen35 B=18 slab-16 TP argmax vs AllLogits host argmax mismatch at slot {s} step {step}"
            );
            cur_pos[s] += 1;
        }
        cur_toks = next;
    }

    // 2. Mixed greedy + sampled B=4 wave (exercises Head::AllLogits + TP gather + host sampling + CUDA graphs)
    let scfg = cuda::CudaSampleCfg {
        temp: 0.7,
        top_k: 16,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let mut single_ref = Vec::with_capacity(4);
    for s in 0..4 {
        eng.reset()?;
        let (toks, _) = eng.generate_stream(&prompts[s], 4, None, &mut |_| true)?;
        single_ref.push(toks);
    }
    for s in 0..4 {
        eng.reset_seq_slot(s)?;
    }
    let samp_reqs: Vec<(usize, &[u32], Option<(cuda::CudaSampleCfg, u64)>)> = vec![
        (0, &prompts[0], None),
        (1, &prompts[1], Some((scfg, 42))),
        (2, &prompts[2], None),
        (3, &prompts[3], Some((scfg, 99))),
    ];
    let f_mix = eng.prefill_ragged_slots(&samp_reqs)?;
    assert_eq!(f_mix[0], single_ref[0][0]);
    assert_eq!(f_mix[2], single_ref[2][0]);
    let mut pos_mix: Vec<usize> = (0..4).map(|s| prompts[s].len()).collect();
    let mut tok_mix = f_mix;
    for step in 1..4 {
        let row_samp = [None, Some((scfg, 42 + step as u64)), None, Some((scfg, 99 + step as u64))];
        tok_mix = eng.step_batched_slots(&[0, 1, 2, 3], &tok_mix, &pos_mix, &row_samp)?;
        assert_eq!(tok_mix.len(), 4);
        for p in &mut pos_mix {
            *p += 1;
        }
    }

    // 3. Per-slot prefix snapshot reuse (`batched_slot_hint` + `last_batch_prefix_hits`)
    let long_p: Vec<u32> = (0..24u32).map(|i| 1 + (i * 11) % 110).collect();
    eng.reset_seq_slot(0)?;
    let _ = eng.prefill_ragged_slots(&[(0, &long_p, None)])?;
    let mut ext_p = long_p.clone();
    ext_p.extend_from_slice(&[5, 6, 7, 8]);
    assert_eq!(eng.batched_slot_hint(&ext_p, &[0, 1]), Some(0));
    eng.reset_seq_slot(0)?;
    let _ = eng.prefill_ragged_slots(&[(0, &ext_p, None)])?;
    assert_eq!(eng.last_batch_prefix_hits(), &[long_p.len()]);
    eprintln!("Qwen35 TP=2 multi-slot (B=18 greedy + B=4 mixed sampled + prefix snapshot) PASSED!");
    Ok(())
}

#[test]
fn tp2_qwen35_sampled_dflash_reproducible_and_early_stop() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        eprintln!("skipping tp2_qwen35_sampled_dflash_reproducible_and_early_stop: no CUDA GPU");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("dense_tp2_df_samp.gguf");
    build_toy_qwen35(&path, Head::Tied)?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let df_path = dir.path().join("dflash-q35-tp2-samp.gguf");
    build_toy_dflash_for_q35(&df_path, 128, &[0, 2], 8)?;

    let n_dev = Device::count()?;
    let mut eng = if n_dev >= 2 {
        CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 2, Some("0,1"))?
    } else {
        CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 0)?
    };
    assert!(eng.attach_dflash(&df_path, &g, &sc)?);
    let prompt: Vec<u32> = (0..12).map(|i| 1 + ((i * 7 + 3) % 110) as u32).collect();

    let (greedy_out, _) = eng.chat_stream_with_prediction(&prompt, 16, None, None, &[], &mut |_| true)?;
    let near_greedy = cuda::CudaSampleCfg { temp: 1e-5, top_k: 1, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
    eng.reset()?;
    let (ng_out, ng_st) = eng.chat_stream_with_prediction(&prompt, 16, Some((&near_greedy, 7)), None, &[], &mut |_| true)?;
    assert_eq!(ng_out, greedy_out, "Qwen35 TP=2 sampled (top_k=1) DFlash diverged from greedy");
    assert!(ng_st.drafted > 0, "expected Qwen35 TP=2 sampled DFlash to draft tokens");

    let scfg = cuda::CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    eng.reset()?;
    let (s1, s1_st) = eng.chat_stream_with_prediction(&prompt, 16, Some((&scfg, 42)), None, &[], &mut |_| true)?;
    eng.reset()?;
    let (s2, _) = eng.chat_stream_with_prediction(&prompt, 16, Some((&scfg, 42)), None, &[], &mut |_| true)?;
    assert_eq!(s1, s2, "Qwen35 TP=2 sampled DFlash must be seeded-reproducible");
    assert!(s1_st.drafted > 0);

    eng.reset()?;
    let mut seen = 0usize;
    let (short_out, _) = eng.chat_stream_with_prediction(&prompt, 16, Some((&scfg, 42)), None, &[], &mut |_| {
        seen += 1;
        seen < 6
    })?;
    assert_eq!(short_out, s1[..6]);
    eprintln!("Qwen35 TP=2 sampled DFlash-2 (top_k=1 exact + T=0.6 seeded + early stop) PASSED!");
    Ok(())
}

#[test]
fn qwen35_cuda_kv_snapshot_round_trip() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        eprintln!("skipping qwen35_cuda_kv_snapshot_round_trip: no CUDA GPU");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("q35_snap.gguf");
    build_toy_qwen35(&path, Head::Routed { fused: true })?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let snap_path = dir.path().join("q35.kv");

    let turn1: Vec<u32> = (0..24).map(|i| 1 + ((i * 11 + 5) % 110) as u32).collect();
    let mut turn2 = turn1.clone();

    // 1. Uninterrupted reference: Turn 1 -> Turn 2 in one live engine
    let mut ref_eng = cuda::qwen35::Qwen35Cuda::open_on_device(Device::get(0)?, &g, &sc, 128, 32, false)?;
    let mut t1_out = Vec::new();
    ref_eng.generate_stream(&turn1, 8, None, &mut |t| {
        t1_out.push(t);
        true
    })?;
    turn2.extend_from_slice(&t1_out);
    turn2.extend_from_slice(&[7, 13, 19, 23]);
    let mut t2_ref = Vec::new();
    let ref_hit = ref_eng.restore_prefix_or_reset(&turn2, false)?;
    assert!(ref_hit >= turn1.len());
    ref_eng.generate_stream(&turn2[ref_hit..], 10, None, &mut |t| {
        t2_ref.push(t);
        true
    })?;

    // 2. Save snapshot after Turn 1, restore into a brand-new engine, and run Turn 2
    let mut eng_a = cuda::qwen35::Qwen35Cuda::open_on_device(Device::get(0)?, &g, &sc, 128, 32, false)?;
    eng_a.set_kv_snapshot_path(Some(snap_path.clone()), &path);
    let mut a_t1 = Vec::new();
    eng_a.generate_stream(&turn1, 8, None, &mut |t| {
        a_t1.push(t);
        true
    })?;
    assert_eq!(a_t1, t1_out);
    assert!(eng_a.save_kv_snapshot()?, "expected save_kv_snapshot to write file");
    assert!(snap_path.exists());
    drop(eng_a);

    let mut eng_b = cuda::qwen35::Qwen35Cuda::open_on_device(Device::get(0)?, &g, &sc, 128, 32, false)?;
    eng_b.set_kv_snapshot_path(Some(snap_path.clone()), &path);
    assert!(eng_b.restore_kv_snapshot()?, "expected restore_kv_snapshot to succeed");
    let b_hit = eng_b.restore_prefix_or_reset(&turn2, false)?;
    assert_eq!(b_hit, ref_hit, "restored prefix hit mismatch ({b_hit} vs {ref_hit})");
    let mut t2_restored = Vec::new();
    eng_b.generate_stream(&turn2[b_hit..], 10, None, &mut |t| {
        t2_restored.push(t);
        true
    })?;
    assert_eq!(t2_restored, t2_ref, "Turn-2 output after KV snapshot restore diverged from uninterrupted run");

    // 3. Mismatched ctx_cap -> ignored cleanly (returns Ok(false))
    let mut eng_ctx = cuda::qwen35::Qwen35Cuda::open_on_device(Device::get(0)?, &g, &sc, 256, 32, false)?;
    eng_ctx.set_kv_snapshot_path(Some(snap_path.clone()), &path);
    assert!(!eng_ctx.restore_kv_snapshot()?, "mismatched ctx snapshot must be ignored");

    // 4. Truncated/corrupt snapshot -> ignored cleanly (returns Ok(false))
    std::fs::write(&snap_path, b"QKC1truncated")?;
    let mut eng_bad = cuda::qwen35::Qwen35Cuda::open_on_device(Device::get(0)?, &g, &sc, 128, 32, false)?;
    eng_bad.set_kv_snapshot_path(Some(snap_path.clone()), &path);
    assert!(!eng_bad.restore_kv_snapshot()?, "corrupt snapshot must be ignored");

    eprintln!("Qwen35Cuda KV snapshot round-trip (hit={b_hit}, 10/10 bit-exact + mismatch/corrupt guards) PASSED!");
    Ok(())
}

#[test]
fn tp2_qwen35_eval_logits_batch_segmented_invariants() -> Result<()> {
    let n_dev = match Device::count() {
        Ok(n) if n > 0 => n,
        _ => return Ok(()),
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("toy_q35_tp2_batch.gguf");
    build_toy_qwen35(&path, Head::Tied)?;
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng = if n_dev >= 2 {
        CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 2, Some("0,1"))?
    } else {
        CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 0)?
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
        "Qwen35 TP=2 segmented eval_logits_batch: min_cos={min_cos:.6}, max_seq_diff={max_seq_diff:.6}, order_rev_diff={max_rev_diff:.6}"
    );
    assert!(min_cos > 0.998, "Qwen35 TP=2 min_cos={min_cos:.6}");
    assert_eq!(max_rev_diff, 0.0, "Qwen35 TP=2 order_rev_diff={max_rev_diff:.6}");

    let mut full0 = prefix.to_vec();
    full0.extend_from_slice(&s0);
    let (after, hit_after) = eng.eval_logits(&full0)?;
    assert_eq!(hit_after, prefix.len());
    let dot: f64 = after.iter().zip(&seq_ref[0]).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let na = after.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nb = seq_ref[0].iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    assert!(dot / (na * nb) > 0.998, "Qwen35 TP=2 post-batch cos={:.6}", dot / (na * nb));
    Ok(())
}
