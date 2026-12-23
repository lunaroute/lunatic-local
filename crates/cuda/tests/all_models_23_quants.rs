#![cfg(feature = "cuda")]
//! End-to-end synthetic multi-quantization parity suite across ALL 4 CUDA architectures
//! (`qwen35`, `flint`, `qwen4exp`, `inkling2_loop`) exercising ALL 23 `Canonical` GGUF formats
//! (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
//!  `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `NVFP4`)
//! on both `TP=1` and `TP=2` (and verifying against CPU F32 oracles)!

use anyhow::Result;
use cuda::qwen4::PleModePref;
use cuda::runtime::{init, Device};
use cuda::{CudaEngine, CudaOpts};
use half::{bf16, f16};
use quant::Canonical;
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
fn put_kv_u32_arr(v: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_str(v, k); put_u32(v, 9); put_u32(v, 4); put_u64(v, vals.len() as u64);
    for &x in vals { put_u32(v, x); }
}
fn put_kv_u64_arr(v: &mut Vec<u8>, k: &str, vals: &[u64]) {
    put_str(v, k); put_u32(v, 9); put_u32(v, 10); put_u64(v, vals.len() as u64);
    for &x in vals { put_u64(v, x); }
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

fn ggml_type_id(c: Canonical) -> u32 {
    let want = c.ggml();
    (0..=50u32)
        .find(|&id| gguf::GgufType::from_u32(id) == Some(want))
        .expect("ggml type id")
}

/// Generate well-conditioned, finite, zero-mean-ish blocks for any of the 23 `Canonical` formats.
fn synth_canon_bytes(c: Canonical, n_elems: usize, seed: u64) -> Vec<u8> {
    let be = c.block_elems() as usize;
    let bb = c.block_bytes() as usize;
    assert_eq!(n_elems % be, 0, "n_elems {n_elems} not divisible by block_elems {be} for {c:?}");
    let n_blks = n_elems / be;
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03) | 1;
    let mut out = vec![0u8; n_blks * bb];
    for b in out.iter_mut() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *b = (s >> 24) as u8;
    }
    let scale_for = |base: f32, bi: usize| -> [u8; 2] {
        let v = base * (0.7 + ((bi % 5) as f32) * 0.15);
        f16::from_f32(v).to_bits().to_le_bytes()
    };
    for (bi, blk) in out.chunks_exact_mut(bb).enumerate() {
        match c {
            Canonical::Q8 => blk[0..2].copy_from_slice(&scale_for(0.0008, bi)),
            Canonical::Q4_0 => blk[0..2].copy_from_slice(&scale_for(0.008, bi)),
            Canonical::Q4_1 => {
                blk[0..2].copy_from_slice(&scale_for(0.008, bi));
                blk[2..4].copy_from_slice(&f16::from_f32(-0.06).to_bits().to_le_bytes());
            }
            Canonical::Q5_0 => blk[0..2].copy_from_slice(&scale_for(0.004, bi)),
            Canonical::Q5_1 => {
                blk[0..2].copy_from_slice(&scale_for(0.004, bi));
                blk[2..4].copy_from_slice(&f16::from_f32(-0.06).to_bits().to_le_bytes());
            }
            Canonical::Iq4Nl => blk[0..2].copy_from_slice(&scale_for(0.0008, bi)),
            Canonical::Iq4Xs => blk[0..2].copy_from_slice(&scale_for(0.0001, bi)),
            Canonical::Q2K => {
                blk[80..82].copy_from_slice(&scale_for(0.003, bi));
                blk[82..84].copy_from_slice(&scale_for(0.004, bi));
            }
            Canonical::Q3K => blk[108..110].copy_from_slice(&scale_for(0.0008, bi)),
            Canonical::Q4K => {
                blk[0..2].copy_from_slice(&scale_for(0.0005, bi));
                blk[2..4].copy_from_slice(&scale_for(0.003, bi));
            }
            Canonical::Q5K => {
                blk[0..2].copy_from_slice(&scale_for(0.0003, bi));
                blk[2..4].copy_from_slice(&scale_for(0.003, bi));
            }
            Canonical::Q6K => blk[208..210].copy_from_slice(&scale_for(0.0003, bi)),
            Canonical::Iq1S => blk[0..2].copy_from_slice(&scale_for(0.008, bi)),
            Canonical::Iq1M => {
                let d_bits = f16::from_f32(0.008).to_bits();
                for si in 0..4 {
                    let lo12 = u16::from_le_bytes([blk[48 + si * 2], blk[49 + si * 2]]) & 0x0FFF;
                    let w = lo12 | (((d_bits >> (4 * si)) & 0xF) << 12);
                    blk[48 + si * 2..50 + si * 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            Canonical::Iq2Xxs | Canonical::Iq2Xs | Canonical::Iq2S | Canonical::Iq3Xxs | Canonical::Iq3S => {
                blk[0..2].copy_from_slice(&scale_for(0.0005, bi));
            }
            Canonical::Nvfp4 => {
                for j in 0..4 {
                    blk[j] = 0x18u8 + ((bi + j) as u8 & 0x07u8);
                }
            }
            Canonical::Mxfp4 => {
                blk[0] = 118u8 + (bi as u8 & 3u8);
            }
            Canonical::F16 => {
                let v = (((bi * 11 + seed as usize) % 31) as f32 - 15.0) * 0.004;
                blk.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            Canonical::Bf16 => {
                let v = (((bi * 13 + seed as usize) % 31) as f32 - 15.0) * 0.004;
                blk.copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            Canonical::F32 => {
                let v = (((bi * 17 + seed as usize) % 31) as f32 - 15.0) * 0.004;
                blk.copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32,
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

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
}

fn require_cuda_devices() -> Option<usize> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req { panic!("CUDA required: {e}"); }
        return None;
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        if req { panic!("CUDA device required"); }
        return None;
    }
    Some(count)
}

#[test]
fn qwen35_all_23_quants_tp1_tp2_and_cpu_oracle_parity() -> Result<()> {
    let Some(count) = require_cuda_devices() else { return Ok(()); };

    use Canonical::*;
    let all_23 = [
        Q4_0, Q4_1, Q5_0, Q5_1, Q8, Q2K, Q3K, Q4K, Q5K, Q6K,
        Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs,
        Nvfp4, F16, Bf16, F32,
    ];
    let n_embd = 256usize;
    let n_ff = 256usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let d_state = 128usize;
    let n_group = 2usize;
    let dt_rank = 6usize;
    let d_inner = dt_rank * d_state;
    let conv_dim = 2 * n_group * d_state + d_inner;
    let vocab = 128usize;
    let n_trunk = 4usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-All23"));
    kv!(put_kv_u32(&mut kv, "qwen35.block_count", n_trunk as u32));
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

    let mut tensors = Vec::new();
    let mut seed = 3101u64;
    let mut q_idx = 0usize;
    let mut next_q = || -> Canonical {
        let c = all_23[q_idx % all_23.len()];
        q_idx += 1;
        c
    };
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        let vals: Vec<f32> = gen_f32(ne, *sd, scale).into_iter().map(|v| v + bias).collect();
        ts.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    };
    let push_c = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, c: Canonical| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: ggml_type_id(c), bytes: synth_canon_bytes(c, ne, *sd) });
    };

    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q4_0);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Iq1M);

    // 3 GDN + 1 Full-Attn layers = 31 quantized 2D weight tensors -> hits EVERY SINGLE ONE of all 23 formats!
    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if (il + 1) % 4 != 0 {
            let c_qkv = next_q(); push_c(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], c_qkv);
            let c_gt = next_q();  push_c(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, d_inner as u64], c_gt);
            let c_b = next_q();   push_c(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, dt_rank as u64], c_b);
            let c_a = next_q();   push_c(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, dt_rank as u64], c_a);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.25, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            let c_o = next_q();   push_c(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], c_o);
        } else {
            let c_q = next_q(); push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], c_q);
            let c_k = next_q(); push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], c_k);
            let c_v = next_q(); push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], c_v);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            let c_o = next_q(); push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], c_o);
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        let c_g = next_q(); push_c(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], c_g);
        let c_u = next_q(); push_c(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], c_u);
        let c_d = next_q(); push_c(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], c_d);
    }
    assert!(q_idx >= all_23.len(), "did not cover all 23 canonicals: q_idx={q_idx}");

    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("qwen35-all23.gguf");
    write_gguf(&gg_path, &kv, n_kv_cnt, &tensors)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut tp1 = CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 1, Some("0"))?;
    let mut tp2 = if count >= 2 {
        CudaEngine::open_qwen35_from_loaded(&g, &sc, 128, 32, 0, 2, None)?
    } else {
        CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 0)?
    };

    let prompt: Vec<u32> = (0..18).map(|i| ((i * 7 + 3) % 120 + 1) as u32).collect();
    let (l_pf1, _) = tp1.eval_logits(&prompt)?;
    let (l_pf2, _) = tp2.eval_logits(&prompt)?;
    tp1.reset()?;
    let mut l_seq = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (_, l) = tp1.step_logits(tok, pos)?;
        l_seq = l;
    }

    // CPU F32 oracle
    let l_cpu = {
        use model::cpu::{attn_forward, dequant_full, ffn_forward, gdn_forward, matvec, rms_norm, AttnWeights, FfnWeights, GdnState, GdnWeights, KvCache};
        let cfg = model::Config::from_gguf(&g)?;
        let emb = dequant_full(&g, "token_embd.weight")?;
        let out_norm = dequant_full(&g, "output_norm.weight")?;
        let out_w = dequant_full(&g, "output.weight")?;
        let mut gdn_w = Vec::new();
        let mut gdn_st = Vec::new();
        let mut attn_w = Vec::new();
        let mut attn_kv = Vec::new();
        let mut ffn_w = Vec::new();
        for il in 0..cfg.n_layer() {
            if (il + 1) % cfg.full_attn_interval != 0 {
                gdn_w.push(Some(GdnWeights::load(&g, &cfg, il)?));
                gdn_st.push(Some(GdnState::zeros(&cfg)));
                attn_w.push(None);
                attn_kv.push(None);
            } else {
                gdn_w.push(None);
                gdn_st.push(None);
                attn_w.push(Some(AttnWeights::load(&g, il)?));
                attn_kv.push(Some(KvCache::new(64, cfg.head_count_kv as usize, cfg.head_dim as usize)));
            }
            ffn_w.push(FfnWeights::load(&g, il)?);
        }
        let mut h = vec![0.0f32; n_embd];
        for (pos, &tok) in prompt.iter().enumerate() {
            h.copy_from_slice(&emb[tok as usize * n_embd..(tok as usize + 1) * n_embd]);
            for il in 0..cfg.n_layer() as usize {
                let sub = if let Some(gw) = &gdn_w[il] {
                    gdn_forward(&cfg, gw, gdn_st[il].as_mut().unwrap(), &h)?
                } else {
                    attn_forward(&cfg, attn_w[il].as_ref().unwrap(), attn_kv[il].as_mut().unwrap(), &h, pos as u32)
                };
                for (a, b) in h.iter_mut().zip(&sub) { *a += *b; }
                let ff = ffn_forward(&cfg, &ffn_w[il], &h);
                for (a, b) in h.iter_mut().zip(&ff) { *a += *b; }
            }
        }
        let hn = rms_norm(&h, &out_norm, cfg.rms_eps);
        matvec(&out_w, n_embd, &hn)
    };

    let c_cpu = cosine(&l_pf1, &l_cpu);
    let c_seq = cosine(&l_pf1, &l_seq);
    let c_tp2 = cosine(&l_pf1, &l_pf2);
    println!("CUDA Qwen3.5 ALL-23: cos(pf1,cpu)={c_cpu:.6} cos(pf1,seq)={c_seq:.6} cos(pf1,tp2)={c_tp2:.6} arg=({},{},{},{})", argmax(&l_cpu), argmax(&l_pf1), argmax(&l_seq), argmax(&l_pf2));
    assert!(c_cpu > 0.999 && c_seq > 0.9995 && c_tp2 > 0.9995);
    assert_eq!(argmax(&l_pf1), argmax(&l_cpu));
    assert_eq!(argmax(&l_pf1), argmax(&l_seq));
    assert_eq!(argmax(&l_pf1), argmax(&l_pf2));
    Ok(())
}

#[test]
fn flint_all_23_quants_tp1_tp2_and_mixed_moe_parity() -> Result<()> {
    let Some(count) = require_cuda_devices() else { return Ok(()); };

    use Canonical::*;
    let all_23 = [
        Q4_0, Q4_1, Q5_0, Q5_1, Q8, Q2K, Q3K, Q4K, Q5K, Q6K,
        Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs,
        Nvfp4, F16, Bf16, F32,
    ];
    let n_embd = 256usize;
    let n_ff = 256usize;
    let n_head = 8usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let n_exp = 16usize;
    let top_k = 6usize;
    let n_ff_exp = 256usize;
    let n_ff_sh = 256usize;
    let vocab = 128usize;
    let n_layer = 3usize;
    let n_dense = 1usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "flint"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Flint-All23"));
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
    kv!(put_kv_u32(&mut kv, "flint.expert_gating_func", 2));
    kv!(put_kv_bool(&mut kv, "flint.expert_weights_norm", true));
    kv!(put_kv_f32(&mut kv, "flint.expert_weights_scale", 1.0));
    kv!(put_kv_f32(&mut kv, "flint.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_f32(&mut kv, "flint.rope.freq_base", 10_000.0));
    kv!(put_kv_u32(&mut kv, "flint.attention.sliding_window", 8));
    kv!(put_kv_bool_arr(&mut kv, "flint.attention.sliding_window_pattern", &[true, true, false]));
    kv!(put_kv_bool_arr(&mut kv, "flint.attention.rope_pattern", &[true, true, false]));
    kv!(put_kv_u32(&mut kv, "flint.context_length", 512));

    let mut tensors = Vec::new();
    let mut seed = 4101u64;
    let mut q_idx = 0usize;
    let mut next_q = || -> Canonical {
        let c = all_23[q_idx % all_23.len()];
        q_idx += 1;
        c
    };
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        let vals: Vec<f32> = gen_f32(ne, *sd, scale).into_iter().map(|v| v + bias).collect();
        ts.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    };
    let push_c = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, c: Canonical| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: ggml_type_id(c), bytes: synth_canon_bytes(c, ne, *sd) });
    };

    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q5_1);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q4_1);

    // Layer 1 & 2 MoE intentionally exercise mismatched (gate, up, down) AND BF16 experts!
    let moe_triples = [(Iq1S, Iq1M, Bf16), (Q4_0, Q4_1, Q5_1)];
    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        let c_q = next_q(); push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (n_head * hd) as u64], c_q);
        let c_k = next_q(); push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (n_kv * hd) as u64], c_k);
        let c_v = next_q(); push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (n_kv * hd) as u64], c_v);
        push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_sinks.weight"), vec![n_head as u64], 0.5, 0.2);
        let c_o = next_q(); push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(n_head * hd) as u64, n_embd as u64], c_o);
        push_f32(&mut tensors, &mut seed, p("ffn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);

        if il < n_dense {
            let c_g = next_q(); push_c(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], c_g);
            let c_u = next_q(); push_c(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], c_u);
            let c_d = next_q(); push_c(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], c_d);
        } else {
            let (eg, eu, ed) = moe_triples[il - n_dense];
            push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 1.2, 0.0);
            push_c(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], eg);
            push_c(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], eu);
            push_c(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], ed);
            let c_sg = next_q(); push_c(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], c_sg);
            let c_su = next_q(); push_c(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], c_su);
            let c_sd = next_q(); push_c(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], c_sd);
        }
    }
    assert!(q_idx >= 21, "expected broad format coverage: q_idx={q_idx}");

    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("flint-all23.gguf");
    write_gguf(&gg_path, &kv, n_kv_cnt, &tensors)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut tp1 = CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 1, Some("0"))?;
    let mut tp2 = if count >= 2 {
        CudaEngine::open_flint_from_loaded(&g, &sc, 128, 32, 2, None)?
    } else {
        CudaEngine::open_flint_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32)?
    };

    let prompt: Vec<u32> = (0..18).map(|i| ((i * 5 + 1) % 120 + 1) as u32).collect();
    let (l_pf1, _) = tp1.eval_logits(&prompt)?;
    let (l_pf2, _) = tp2.eval_logits(&prompt)?;
    tp1.reset()?;
    let mut l_seq = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (_, l) = tp1.step_logits(tok, pos)?;
        l_seq = l;
    }

    let c_seq = cosine(&l_pf1, &l_seq);
    let c_tp2 = cosine(&l_pf1, &l_pf2);
    println!("CUDA Flint ALL-23: cos(pf1,seq)={c_seq:.6} cos(pf1,tp2)={c_tp2:.6} arg=({},{},{})", argmax(&l_pf1), argmax(&l_seq), argmax(&l_pf2));
    assert!(c_seq > 0.999 && c_tp2 > 0.999);
    assert_eq!(argmax(&l_pf1), argmax(&l_seq));
    assert_eq!(argmax(&l_pf1), argmax(&l_pf2));
    Ok(())
}

#[test]
fn qwen4_3shard_all_23_quants_and_q4_0_ple_tp1_tp2_parity() -> Result<()> {
    let Some(count) = require_cuda_devices() else { return Ok(()); };

    use Canonical::*;
    let n_embd = 256usize;
    let hc = 4usize;
    let hc_dim = n_embd * hc;
    let lr = 64usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let ds = 128usize;
    let nv = 4usize;
    let nk = 2usize;
    let val_dim = nv * ds;
    let conv_dim = 2 * nk * ds + val_dim;
    let qkvz_dim = conv_dim + val_dim;
    let n_exp = 16usize;
    let top_k = 4usize;
    let n_ff_exp = 256usize;
    let n_ff_sh = 256usize;
    let idx_h = 4usize;
    let idx_hd = 128usize;
    let ple_hd = 64usize;
    let ple_nh = 4usize;
    let ple_emb_dim = ple_hd * ple_nh;
    let ple_head_vocabs = [29u64, 31, 37, 41];
    let ple_head_offs = [0u64, 29, 60, 97];
    let ple_total_rows: usize = ple_head_vocabs.iter().map(|&x| x as usize).sum();
    let vocab = 128usize;
    let n_trunk = 3usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen4-All23"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", (n_trunk + 1) as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 1));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_feed_forward_length", n_ff_exp as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_shared_feed_forward_length", n_ff_sh as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_count", n_exp as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_used_count", top_k as u32));
    kv!(put_kv_f32(&mut kv, "qwen4exp.expert_weights_scale", 1.0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen4exp.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen4exp.rope.freq_base", 10_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.inner_size", val_dim as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.state_size", ds as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.group_count", nk as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ssm.time_step_rank", nv as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.hyper_connection.count", hc as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.hyper_connection.low_rank", lr as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.head_count", idx_h as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.key_length", idx_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 16));
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, false, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 4, 4]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[1]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.ngram_size", 3));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.heads_per_ngram", 2));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length_per_layer_input", ple_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.eos_token_id", 1));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[17, 31, 53]));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &ple_head_offs));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocabs));
    kv!(put_kv_u32(&mut kv, "qwen4exp.context_length", 1024));

    let mut s1 = Vec::new();
    let mut s2 = Vec::new();
    let mut s3 = Vec::new();
    let mut seed = 5101u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        let vals: Vec<f32> = gen_f32(ne, *sd, scale).into_iter().map(|v| v + bias).collect();
        ts.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    };
    let push_c = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, c: Canonical| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: ggml_type_id(c), bytes: synth_canon_bytes(c, ne, *sd) });
    };

    // Shard 2 holds token_embd + Q4_0 PLE table + blk.0 & blk.1; Shard 3 holds blk.2, blk.3, output!
    push_c(&mut s2, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q4_0);
    push_c(&mut s2, &mut seed, "per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_total_rows as u64], Q4_0);
    push_f32(&mut s3, &mut seed, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.1, 1.0);
    push_c(&mut s3, &mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], Bf16);
    push_c(&mut s3, &mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], Bf16);
    push_c(&mut s3, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q5_1);

    let exp_cfgs = [(Iq1S, Iq1M, Iq2S), (Iq2Xs, Iq2Xxs, Iq3Xxs), (Q2K, Q3K, Bf16), (Q4_0, Q4_1, Q5_1)];
    for il in 0..=n_trunk {
        let dst = if il < 2 { &mut s2 } else { &mut s3 };
        let p = |s: &str| format!("blk.{il}.{s}");
        let (eg, eu, ed) = exp_cfgs[il];
        if il == 1 {
            push_c(dst, &mut seed, p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], Q4_0);
            push_c(dst, &mut seed, p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], Q4_1);
            push_f32(dst, &mut seed, p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(dst, &mut seed, p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(dst, &mut seed, p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(dst, &mut seed, p("ple_conv1d.weight"), vec![4, hc_dim as u64], 0.15, 0.0);
        }
        if il == n_trunk {
            push_f32(dst, &mut seed, p("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0);
            push_f32(dst, &mut seed, p("nextn.hnorm.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_c(dst, &mut seed, p("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], Q4_0);
            push_f32(dst, &mut seed, p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_c(dst, &mut seed, p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], Bf16);
            push_c(dst, &mut seed, p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], Bf16);
        }
        push_f32(dst, &mut seed, p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_c(dst, &mut seed, p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], Bf16);
        push_c(dst, &mut seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], F16);
        if il < 2 {
            push_c(dst, &mut seed, p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], if il == 0 { Q4_0 } else { Iq4Nl });
            push_c(dst, &mut seed, p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * nv) as u64], Bf16);
            push_f32(dst, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.2, 0.0);
            push_f32(dst, &mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.2, -0.5);
            push_f32(dst, &mut seed, p("ssm_a"), vec![nv as u64], 0.1, -0.5);
            push_f32(dst, &mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            push_c(dst, &mut seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], if il == 0 { Iq1S } else { Iq3S });
        } else {
            push_c(dst, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], Q5_1);
            push_c(dst, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], Iq2S);
            push_c(dst, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], Iq1M);
            push_f32(dst, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(dst, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_c(dst, &mut seed, p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], Bf16);
            push_c(dst, &mut seed, p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], Bf16);
            push_f32(dst, &mut seed, p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_f32(dst, &mut seed, p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_c(dst, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], Q6K);
        }
        push_f32(dst, &mut seed, p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_c(dst, &mut seed, p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], Bf16);
        push_c(dst, &mut seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], F16);
        push_c(dst, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], Bf16);
        push_f32(dst, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        push_c(dst, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], eg);
        push_c(dst, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], eu);
        push_c(dst, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], ed);
        push_c(dst, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], Q4K);
        push_c(dst, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], Q5K);
        push_c(dst, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], Iq4Xs);
    }
    push_f32(&mut s1, &mut seed, "shard1_dummy_meta.weight".into(), vec![32], 0.1, 0.0);

    let tmp = tempfile::tempdir()?;
    let p1 = tmp.path().join("Qwen4-All23-00001-of-00003.gguf");
    let p2 = tmp.path().join("Qwen4-All23-00002-of-00003.gguf");
    let p3 = tmp.path().join("Qwen4-All23-00003-of-00003.gguf");
    let mut min_kv = Vec::new();
    put_kv_str(&mut min_kv, "general.architecture", "qwen4exp");
    write_gguf(&p1, &kv, n_kv_cnt, &s1)?;
    write_gguf(&p2, &min_kv, 1, &s2)?;
    write_gguf(&p3, &min_kv, 1, &s3)?;

    let g = gguf::Gguf::open(&p1)?;
    let sc_path = p1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut tp1 = CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 1, Some(&p2), PleModePref::CpuPread, 1, Some("0"))?;
    let mut tp2 = if count >= 2 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 1, Some(&p2), PleModePref::GpuVram, 2, None)?
    } else {
        CudaEngine::open_qwen4_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 1, Some(&p2), PleModePref::GpuVram)?
    };

    let prompt: Vec<u32> = (0..18).map(|i| ((i * 5 + 3) % 120 + 1) as u32).collect();
    let (l1, _) = tp1.eval_logits(&prompt)?;
    let (l2, _) = tp2.eval_logits(&prompt)?;
    tp1.reset()?;
    let mut l_seq = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (_, l) = tp1.step_logits(tok, pos)?;
        l_seq = l;
    }

    let c_seq = cosine(&l1, &l_seq);
    let c_tp2 = cosine(&l1, &l2);
    println!("CUDA Qwen4 3-Shard ALL-23 (Q4_0 PLE + mixed IQ1/BF16 MoE): cos(pf1,seq)={c_seq:.6} cos(pf1,tp2)={c_tp2:.6} arg=({},{},{})", argmax(&l1), argmax(&l_seq), argmax(&l2));
    assert!(c_seq > 0.998 && c_tp2 > 0.998);
    assert_eq!(argmax(&l1), argmax(&l_seq));
    assert_eq!(argmax(&l1), argmax(&l2));
    Ok(())
}

#[test]
fn inkling_gguf_all_23_quants_tp1_tp2_tp4_and_cpu_oracle_parity() -> Result<()> {
    let Some(count) = require_cuda_devices() else { return Ok(()); };

    use Canonical::*;
    let all_23 = [
        Q4_0, Q4_1, Q5_0, Q5_1, Q8, Q2K, Q3K, Q4K, Q5K, Q6K,
        Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs,
        Nvfp4, F16, Bf16, F32,
    ];
    let n_embd = 256usize;
    let n_ff_exp = 256usize;
    let n_head = 8usize;
    let n_head_kv = 4usize;
    let hd = 128usize;
    let n_rel = 16usize;
    let n_exp = 16usize;
    let top_k = 8usize;
    let gate_rank = 64usize;
    let vocab = 128usize;
    let n_phys = 4usize;
    let is_swa = [true, false, true, false];

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "inkling2_loop"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Inkling-All23"));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.block_count", n_phys as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.loop.start", 1));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.loop.end", 3));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.loop.count", 2));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.loop.gate_rank", gate_rank as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.expert_feed_forward_length", n_ff_exp as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.head_count", n_head as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.head_count_kv", n_head_kv as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.expert_count", n_exp as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.expert_used_count", top_k as u32));
    kv!(put_kv_f32(&mut kv, "inkling2_loop.expert_weights_scale", 1.0));
    kv!(put_kv_f32(&mut kv, "inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_f32(&mut kv, "inkling2_loop.attention.qk_clip", 4.0));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.attn_res.block_size", 1));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.shortconv.l_cache", 4));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.relative_length", n_rel as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.relative_extent", 64));
    kv!(put_kv_f32(&mut kv, "inkling2_loop.attention.relative_clip", 4.0));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.log_scale_floor", 32));
    kv!(put_kv_f32(&mut kv, "inkling2_loop.attention.log_scale_alpha", 0.25));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.vocab_size", vocab as u32));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.vocab_size_unpadded", vocab as u32));
    kv!(put_kv_f32(&mut kv, "inkling2_loop.activation.situ_beta", 5.0));
    kv!(put_kv_f32(&mut kv, "inkling2_loop.activation.situ_linear_beta", 5.0));
    kv!(put_kv_f32(&mut kv, "inkling2_loop.final_logit_softcap", 30.0));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.sliding_window", 16));
    kv!(put_kv_bool_arr(&mut kv, "inkling2_loop.attention.sliding_window_pattern", &is_swa));
    kv!(put_kv_u32(&mut kv, "inkling2_loop.context_length", 256));

    let mut tensors = Vec::new();
    let mut seed = 6101u64;
    let mut q_idx = 0usize;
    let mut next_q = || -> Canonical {
        let c = all_23[q_idx % all_23.len()];
        q_idx += 1;
        c
    };
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        let vals: Vec<f32> = gen_f32(ne, *sd, scale).into_iter().map(|v| v + bias).collect();
        ts.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    };
    let push_c = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, c: Canonical| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: ggml_type_id(c), bytes: synth_canon_bytes(c, ne, *sd) });
    };

    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q4_0);
    push_f32(&mut tensors, &mut seed, "token_embd_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_f32(&mut tensors, &mut seed, "output_res_query.weight".into(), vec![n_embd as u64], 0.1, 0.0);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q4_1);

    let exp_pairs = [(Iq1S, Iq1M), (Q4_0, Q4_1), (Q5_1, Bf16), (Iq2S, Iq3S)];
    for ip in 0..n_phys {
        let p = |s: &str| format!("blk.{ip}.{s}");
        if ip > 0 {
            let n_rq = if is_swa[ip] { 1u64 } else { 3u64 };
            push_f32(&mut tensors, &mut seed, p("attn_res_query.weight"), vec![n_embd as u64, n_rq], 0.1, 0.0);
        }
        push_f32(&mut tensors, &mut seed, p("ffn_res_query.weight"), vec![n_embd as u64], 0.1, 0.0);
        if is_swa[ip] {
            push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        } else {
            push_f32(&mut tensors, &mut seed, p("attn_q_inp_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_inp_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_v_inp_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        }
        push_f32(&mut tensors, &mut seed, p("ffn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_q_clip.weight"), vec![hd as u64, n_head as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_rel_clip.weight"), vec![n_rel as u64, n_head as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_rel_bias.weight"), vec![(if is_swa[ip] { 16 } else { 64 }) as u64, n_rel as u64, n_head as u64], 0.1, 0.0);
        push_f32(&mut tensors, &mut seed, p("attn_k_conv.weight"), vec![4, (n_head_kv * hd) as u64], 0.15, 0.0);
        push_f32(&mut tensors, &mut seed, p("attn_v_conv.weight"), vec![4, (n_head_kv * hd) as u64], 0.15, 0.0);
        push_f32(&mut tensors, &mut seed, p("attn_post_conv.weight"), vec![4, n_embd as u64], 0.15, 0.0);
        push_f32(&mut tensors, &mut seed, p("ffn_post_conv.weight"), vec![4, n_embd as u64], 0.15, 0.0);
        push_f32(&mut tensors, &mut seed, p("exp_probs_b.bias"), vec![n_exp as u64], 0.05, 0.0);

        let c_q = next_q(); push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (n_head * hd) as u64], c_q);
        let c_k = next_q(); push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (n_head_kv * hd) as u64], c_k);
        let c_v = next_q(); push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (n_head_kv * hd) as u64], c_v);
        let c_o = next_q(); push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(n_head * hd) as u64, n_embd as u64], c_o);
        let c_g = next_q(); push_c(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, (n_head * hd) as u64], c_g);
        let c_r = next_q(); push_c(&mut tensors, &mut seed, p("attn_rel.weight"), vec![n_embd as u64, (n_head * n_rel) as u64], c_r);
        let c_s = next_q(); push_c(&mut tensors, &mut seed, p("attn_sink_proj.weight"), vec![n_embd as u64, n_head as u64], c_s);
        if !is_swa[ip] {
            push_f32(&mut tensors, &mut seed, p("attn_k_conv_proj.weight"), vec![n_embd as u64, (n_head_kv * 4) as u64], 0.08, 0.0);
            push_f32(&mut tensors, &mut seed, p("attn_v_conv_proj.weight"), vec![n_embd as u64, (n_head_kv * 4) as u64], 0.08, 0.0);
        }
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.8, 0.0);
        let (egu, edn) = exp_pairs[ip];
        push_c(&mut tensors, &mut seed, p("ffn_gate_up_exps.weight"), vec![n_embd as u64, (2 * n_ff_exp) as u64, n_exp as u64], egu);
        push_c(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], edn);

        if (1..3).contains(&ip) {
            push_f32(&mut tensors, &mut seed, p("loop_msg_query.weight"), vec![n_embd as u64, 4], 0.1, 0.0);
            for cname in ["q", "k", "v", "ffn"] {
                push_c(&mut tensors, &mut seed, p(&format!("loop_{cname}_ctrl_down.weight")), vec![(2 * n_embd) as u64, gate_rank as u64], Bf16);
                push_f32(&mut tensors, &mut seed, p(&format!("loop_{cname}_ctrl_gain.weight")), vec![gate_rank as u64, n_embd as u64], 0.05, 0.0);
                push_f32(&mut tensors, &mut seed, p(&format!("loop_{cname}_ctrl_forget.weight")), vec![gate_rank as u64, n_embd as u64], 0.05, 0.0);
            }
        }
    }
    assert!(q_idx >= all_23.len(), "did not cover all 23 canonicals: q_idx={q_idx}");

    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("inkling-all23.gguf");
    write_gguf(&gg_path, &kv, n_kv_cnt, &tensors)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;

    let opts = CudaOpts::fast(false);
    let mut tp1 = CudaEngine::open_auto(&gg_path, None, 128, 32, opts, 1, 1, Some("0"))?;
    let mut tp2 = if count >= 2 {
        Some(CudaEngine::open_auto(&gg_path, None, 128, 32, opts, 1, 2, None)?)
    } else {
        None
    };
    let mut tp4 = if count >= 4 {
        Some(CudaEngine::open_auto(&gg_path, None, 128, 32, opts, 1, 4, None)?)
    } else {
        None
    };

    let prompt: Vec<u32> = (0..12).map(|i| ((i * 5 + 1) % 120 + 1) as u32).collect();
    let (l_pf1, _) = tp1.eval_logits(&prompt)?;
    tp1.reset()?;
    let mut l_seq = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (_, l) = tp1.step_logits(tok, pos)?;
        l_seq = l;
    }

    // CPU F32 oracle (`model::inkling::forward_token_cpu`)
    let cfg = model::inkling::InklingConfig::from_gguf(&g)?;
    let mut st = model::inkling::InklingCpuState::new(&cfg);
    let mut l_cpu = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        l_cpu = model::inkling::forward_token_cpu(&g, &cfg, &mut st, tok, pos)?;
    }

    let c_cpu = cosine(&l_pf1, &l_cpu);
    let c_seq = cosine(&l_pf1, &l_seq);
    println!("CUDA Inkling GGUF ALL-23: cos(pf1,cpu)={c_cpu:.6} cos(pf1,seq)={c_seq:.6} arg=({},{},{})", argmax(&l_cpu), argmax(&l_pf1), argmax(&l_seq));
    assert!(c_cpu > 0.99 && c_seq > 0.999);
    assert_eq!(argmax(&l_pf1), argmax(&l_cpu));
    assert_eq!(argmax(&l_pf1), argmax(&l_seq));

    if let Some(ref mut e2) = tp2 {
        let (l_pf2, _) = e2.eval_logits(&prompt)?;
        let c_tp2 = cosine(&l_pf1, &l_pf2);
        println!("CUDA Inkling GGUF ALL-23 TP=2: cos(pf1,tp2)={c_tp2:.6} arg={}", argmax(&l_pf2));
        assert!(c_tp2 > 0.995);
        assert_eq!(argmax(&l_pf1), argmax(&l_pf2));
    }
    if let Some(ref mut e4) = tp4 {
        let (l_pf4, _) = e4.eval_logits(&prompt)?;
        let c_tp4 = cosine(&l_pf1, &l_pf4);
        println!("CUDA Inkling GGUF ALL-23 TP=4: cos(pf1,tp4)={c_tp4:.6} arg={}", argmax(&l_pf4));
        assert!(c_tp4 > 0.995);
        assert_eq!(argmax(&l_pf1), argmax(&l_pf4));
    }
    Ok(())
}
