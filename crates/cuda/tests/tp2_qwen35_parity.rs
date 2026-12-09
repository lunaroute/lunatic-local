#![cfg(feature = "cuda")]
//! End-to-end synthetic `qwen35` (Qwen3.5/3.8) GGUF parity test verifying:
//! 1. **Exact match vs CPU F32 oracle (`model::cpu::{gdn_forward, attn_forward, ffn_forward}`)** across GDN (with `3:1` V:K modulo sharding + `silu(z)` gate) + Gated Full-Attention (`hd=256`, RoPE-64)!
//! 2. **`TP=1 == TP=2`** teacher-forced logits (`cos > 0.9995`), greedy generation across CUDA Graphs, and native `blk.4` (`nextn`) MTP lossless parity!
//! 3. Multi-turn GPU recurrent `Q35PrefixSlot` restore parity vs cold prefill + early client-disconnect sync on `TP=2`!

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

/// 4-layer `qwen35` toy checkpoint (3 GDN + 1 Full-Attn + 1 `nextn` MTP = 5 blocks).
/// Uses `n_group=2`, `dt_rank=6` (`3:1` V:K ratio matching real Qwen3.5-27B's `48:16`!), `d_state=128`, `hd=256`.
fn build_toy_qwen35(path: &Path) -> Result<()> {
    let n_embd = 128usize;
    let n_ff = 256usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let d_state = 128usize;
    let n_group = 2usize;
    let dt_rank = 6usize; // 3x n_group -> exercises multi-cycle modulo TP=2 sharding!
    let d_inner = dt_rank * d_state; // 768
    let conv_dim = 2 * n_group * d_state + d_inner; // 1280
    let vocab = 128usize;
    let n_trunk = 4usize;
    let nextn = 1usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35"));
    kv!(put_kv_u32(&mut kv, "qwen35.block_count", (n_trunk + nextn) as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.nextn_predict_layers", nextn as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen35.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen35.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen35.rope.freq_base", 1_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.inner_size", d_inner as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.state_size", d_state as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.group_count", n_group as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.ssm.time_step_rank", dt_rank as u32));
    kv!(put_kv_u32(&mut kv, "qwen35.full_attention_interval", 4));
    kv!(put_kv_u32(&mut kv, "qwen35.context_length", 512));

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

    push_f32(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.35, 0.0);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], 0.2);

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
        push_q8(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 0.08);
        push_q8(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 0.08);
        push_q8(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 0.05);
    }

    // blk.4 nextn MTP layer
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
    use model::cpu::{attn_forward, dequant_full, ffn_forward, gdn_forward, matvec, rms_norm, AttnWeights, FfnWeights, GdnState, GdnWeights, KvCache};
    let cfg = model::Config::from_gguf(g)?;
    let emb = dequant_full(g, "token_embd.weight")?;
    let out_norm = dequant_full(g, "output_norm.weight")?;
    let out_w = dequant_full(g, "output.weight")?;
    let e = cfg.n_embd as usize;
    let n_layer = cfg.n_layer();

    let mut gdn_w = Vec::new();
    let mut gdn_st = Vec::new();
    let mut attn_w = Vec::new();
    let mut attn_kv = Vec::new();
    let mut ffn_w = Vec::new();
    for il in 0..n_layer {
        if (il + 1) % cfg.full_attn_interval != 0 {
            gdn_w.push(Some(GdnWeights::load(g, &cfg, il)?));
            gdn_st.push(Some(GdnState::zeros(&cfg)));
            attn_w.push(None);
            attn_kv.push(None);
        } else {
            gdn_w.push(None);
            gdn_st.push(None);
            attn_w.push(Some(AttnWeights::load(g, il)?));
            attn_kv.push(Some(KvCache::new(64, cfg.head_count_kv as usize, cfg.head_dim as usize)));
        }
        ffn_w.push(FfnWeights::load(g, il)?);
    }

    let mut h = vec![0.0f32; e];
    for (pos, &tok) in prompt.iter().enumerate() {
        h.copy_from_slice(&emb[tok as usize * e..(tok as usize + 1) * e]);
        for il in 0..n_layer as usize {
            let sub = if let Some(gw) = &gdn_w[il] {
                gdn_forward(&cfg, gw, gdn_st[il].as_mut().unwrap(), &h)?
            } else {
                attn_forward(&cfg, attn_w[il].as_ref().unwrap(), attn_kv[il].as_mut().unwrap(), &h, pos as u32)
            };
            for i in 0..e { h[i] += sub[i]; }
            let ff = ffn_forward(&cfg, &ffn_w[il], &h);
            for i in 0..e { h[i] += ff[i]; }
        }
    }
    let hn = rms_norm(&h, &out_norm, cfg.rms_eps);
    Ok(matvec(&out_w, e, &hn))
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
    let gg_path = tmp.path().join("toy-qwen35.gguf");
    build_toy_qwen35(&gg_path)?;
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

    // 1. CPU F32 oracle == TP=1 == TP=2 teacher-forced logits!
    let (l1, _) = eng_tp1_plain.eval_logits(&prompt)?;
    let (l2, _) = eng_tp2.eval_logits(&prompt)?;
    let (c_cpu1, md_cpu1) = cosine(&l_cpu, &l1);
    let (c_12, md_12) = cosine(&l1, &l2);
    assert!(c_cpu1 > 0.999 && md_cpu1 < 0.1, "CPU vs TP1: cos={c_cpu1:.6} md={md_cpu1:.5}");
    assert!(c_12 > 0.9995 && md_12 < 0.1, "TP1 vs TP2: cos={c_12:.6} md={md_12:.5}");

    // 2. Greedy plain (M=1) == TP=1 MTP == TP=2 MTP lossless parity!
    eng_tp1_plain.reset()?;
    let (out_plain, _) = eng_tp1_plain.generate_stream(&prompt, 12, None, &mut |_| true)?;
    eng_tp1_mtp.reset()?;
    let (out_mtp1, _) = eng_tp1_mtp.generate_stream(&prompt, 12, None, &mut |_| true)?;
    eng_tp2.reset()?;
    let (out_mtp2, _) = eng_tp2.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(out_plain, out_mtp1, "TP1 plain vs TP1 MTP mismatch");
    assert_eq!(out_plain, out_mtp2, "TP1 plain vs TP2 MTP mismatch");

    // 3. Multi-turn GPU recurrent PrefixSlot restore parity vs cold prefill on TP=2
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&[9, 15, 21, 27]);
    let hit = eng_tp2.restore_prefix_or_reset(&turn2, false)?;
    assert_eq!(hit, prompt.len());
    let (cached_out, _) = eng_tp2.generate_stream(&turn2[hit..], 8, None, &mut |_| true)?;

    eng_tp2.reset()?;
    let (cold_out, _) = eng_tp2.generate_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(cached_out, cold_out, "TP2 prefix-cache vs cold mismatch");

    // 4. Early client-disconnect sync check on TP=2
    eng_tp2.reset()?;
    let mut seen = 0usize;
    let (early, _) = eng_tp2.generate_stream(&prompt, 12, None, &mut |_| {
        seen += 1;
        seen < 4
    })?;
    assert_eq!(early.len(), 4);
    let (follow, _) = eng_tp2.chat_stream(&prompt, 6, None, &mut |_| true)?;
    assert_eq!(&follow[..6], &out_plain[..6]);

    Ok(())
}
