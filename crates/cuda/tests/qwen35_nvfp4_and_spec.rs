#![cfg(feature = "cuda")]
//! Task 1 parity test: GGUF `NVFP4` `.scale` folding, `F8_E4M3` (`id = 43`) -> `Q8_0` sidecar conversion,
//! pre-fused `ggml-org` GDN tensors (`attn_qkv_gate.weight`, `ssm_beta_alpha.weight`) and Blackwell
//! `enable_nvfp4_rep_sm120` parity (`TP=1` and `TP=2`) against the F32 CPU oracle.

use anyhow::Result;
mod common;
use cuda::runtime::{init, Device};
use cuda::CudaEngine;
use quant::Canonical;
use std::path::Path;

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}
fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) {
    put_str(v, k);
    put_u32(v, 8);
    put_str(v, val);
}
fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) {
    put_str(v, k);
    put_u32(v, 4);
    put_u32(v, val);
}
fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) {
    put_str(v, k);
    put_u32(v, 6);
    v.extend_from_slice(&val.to_le_bytes());
}

fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32, // 0 = F32, 30 = BF16, 40 = NVFP4, 43 = F8_E4M3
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
        for &d in &t.dims {
            put_u64(&mut hdr, d);
        }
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

fn nvfp4_bytes(ne: usize, seed: u64) -> Vec<u8> {
    common::finite_quant_blocks(Canonical::Nvfp4, ne / 64, seed)
}

fn f8e4m3_bytes(ne: usize, seed: u64) -> Vec<u8> {
    // Finite OCP E4M3FN values only (0x7F / 0xFF are NaN encodings).
    gen_f32(ne, seed, 1.0)
        .into_iter()
        .map(|v| {
            let x = ((v * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            if x & 0x7F == 0x7F { x ^ 1 } else { x }
        })
        .collect()
}

fn bf16_bytes(ne: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(ne * 2);
    for v in gen_f32(ne, seed, scale) {
        out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn f32_bytes(ne: usize, seed: u64, scale: f32, bias: f32) -> Vec<u8> {
    let vals: Vec<f32> = gen_f32(ne, seed, scale).into_iter().map(|v| v + bias).collect();
    bytemuck::cast_slice(&vals).to_vec()
}

fn f32_scalar(v: f32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

fn f32_vec(vals: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(vals).to_vec()
}

/// 2-layer `qwen35moe` toy with pre-fused GDN tensors, `F8_E4M3` + `.scale` projections, `NVFP4` +
/// scalar/expert `.scale` weights, and distinct shared-expert gate/up scales (must not row-merge).
fn build_nvfp4_toy(path: &Path) -> Result<()> {
    let n_embd = 256usize;
    let vocab = 512usize;
    let hd = 256usize;
    let nh = 2usize;
    let nkv = 2usize;
    let d_state = 128usize;
    let n_group = 2usize;
    let dt_rank = 2usize;
    let d_inner = dt_rank * d_state;
    let key_dim = n_group * d_state;
    let conv_dim = 2 * key_dim + d_inner;
    let n_ff = 128usize;
    let experts = 4u64;
    let n_trunk = 2usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35moe"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-NVFP4"));
    kv!(put_kv_u32(&mut kv, "qwen35moe.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_count", experts as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_used_count", 2));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_shared_feed_forward_length", n_ff as u32));
    kv!(put_kv_f32(&mut kv, "qwen35moe.expert_weights_scale", 0.5));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen35moe.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen35moe.rope.freq_base", 1_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.inner_size", d_inner as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.state_size", d_state as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.group_count", n_group as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.time_step_rank", dt_rank as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.full_attention_interval", 2));
    kv!(put_kv_u32(&mut kv, "qwen35moe.context_length", 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 700u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
    };
    let push_bf16 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 30, bytes: bf16_bytes(ne, *sd, scale) });
    };
    let push_nvfp4 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: Vec<f32>| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 40, bytes: nvfp4_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef { name: sname, dims: vec![scale.len() as u64], ty: 0, bytes: f32_vec(&scale) });
    };
    let push_f8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name: name.clone(), dims, ty: 43, bytes: f8e4m3_bytes(ne, *sd) });
        let sname = name.strip_suffix(".weight").map(|s| format!("{s}.scale")).unwrap();
        ts.push(TensorDef { name: sname, dims: vec![1], ty: 0, bytes: f32_scalar(scale) });
    };

    let emb_dims = vec![n_embd as u64, vocab as u64];
    push_nvfp4(&mut tensors, &mut seed, "token_embd.weight".into(), emb_dims.clone(), vec![0.03125]);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_nvfp4(&mut tensors, &mut seed, "output.weight".into(), emb_dims, vec![0.025]);

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if (il + 1) % 2 != 0 {
            // Layer 0 GDN: pre-fused `attn_qkv_gate` (F8_E4M3) + `ssm_beta_alpha` (BF16).
            push_f8(
                &mut tensors,
                &mut seed,
                p("attn_qkv_gate.weight"),
                vec![n_embd as u64, (conv_dim + d_inner) as u64],
                0.0125,
            );
            push_bf16(&mut tensors, &mut seed, p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * dt_rank) as u64], 0.1);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.25, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            push_f8(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], 0.02);
        } else {
            // Layer 1 FullAttn: NVFP4 projections with distinct `.scale` scalars.
            push_nvfp4(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], vec![0.011]);
            push_nvfp4(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], vec![0.013]);
            push_nvfp4(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], vec![0.017]);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_nvfp4(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], vec![0.019]);
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        let (h, ff) = (n_embd as u64, n_ff as u64);
        let ls = if il == 0 { 1.0f32 } else { 1.1f32 };
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![h, experts], 0.08, 0.0);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![h], 0.08, 0.0);
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_gate_exps.weight"),
            vec![h, ff, experts],
            vec![0.03 * ls, 0.05 * ls, 0.07 * ls, 0.11 * ls],
        );
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_up_exps.weight"),
            vec![h, ff, experts],
            vec![0.02 * ls, 0.04 * ls, 0.06 * ls, 0.08 * ls],
        );
        push_nvfp4(
            &mut tensors,
            &mut seed,
            p("ffn_down_exps.weight"),
            vec![ff, h, experts],
            vec![0.05 * ls, 0.06 * ls, 0.07 * ls, 0.09 * ls],
        );
        // Distinct shared-expert gate/up scales must keep them as split (non-merged) matrices.
        push_nvfp4(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![h, ff], vec![0.04 * ls]);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![h, ff], vec![0.09 * ls]);
        push_nvfp4(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![ff, h], vec![0.05 * ls]);
    }

    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

fn cpu_logits(g: &gguf::Gguf, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    use model::qwen35::{qwen35_cpu_step, Qwen35Config, Qwen35CpuState};
    let cfg = Qwen35Config::from_gguf(g)?;
    let mut state = Qwen35CpuState::new(&cfg);
    let mut out = Vec::with_capacity(tokens.len());
    for (pos, &tok) in tokens.iter().enumerate() {
        out.push(qwen35_cpu_step(g, &cfg, &mut state, tok, pos as u32)?);
    }
    Ok(out)
}

fn cosine(a: &[f32], b: &[f32]) -> (f64, f32) {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    let md = a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max);
    (dot / (na * nb), md)
}

#[test]
fn gguf_nvfp4_and_f8e4m3_scales_match_cpu_oracle() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return Ok(());
    }
    let count = Device::count().unwrap_or(0);
    if count == 0 {
        if req {
            panic!("CUDA device required");
        }
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gg_path = tmp.path().join("toy-qwen35-nvfp4.gguf");
    build_nvfp4_toy(&gg_path)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt: Vec<u32> = vec![5, 37, 91, 211, 400];
    let decode: Vec<u32> = vec![17, 88, 300];
    let all: Vec<u32> = prompt.iter().copied().chain(decode.iter().copied()).collect();
    let cpu = cpu_logits(&g, &all)?;
    let cpu_step = &cpu[prompt.len() - 1..];

    // TP=1
    let mut eng1 = CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 0, 1, Some("0"))?;
    let (prefill_logits, _) = eng1.eval_logits(&prompt)?;
    let mut gpu1 = vec![prefill_logits];
    for (i, &tok) in decode.iter().enumerate() {
        let (_, l) = eng1.step_logits(tok, prompt.len() + i)?;
        gpu1.push(l);
    }

    // TP=2 on `[dev0, dev0]` (or real devices when present)
    let mut eng2 = if count >= 2 {
        CudaEngine::open_qwen35_from_loaded(&g, &sc, 512, 32, 0, 2, None)?
    } else {
        CudaEngine::open_qwen35_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 512, 32, 0)?
    };
    let (prefill_logits2, _) = eng2.eval_logits(&prompt)?;
    let mut gpu2 = vec![prefill_logits2];
    for (i, &tok) in decode.iter().enumerate() {
        let (_, l) = eng2.step_logits(tok, prompt.len() + i)?;
        gpu2.push(l);
    }

    for (step, (cpu_l, (g1, g2))) in cpu_step.iter().zip(gpu1.iter().zip(gpu2.iter())).enumerate() {
        let (c1, md1) = cosine(cpu_l, g1);
        let (c2, md2) = cosine(cpu_l, g2);
        let (c12, md12) = cosine(g1, g2);
        assert!(c1 >= 0.998 && md1 < 0.15, "step {step} CPU vs TP1: cos={c1:.6} md={md1:.5}");
        assert!(c2 >= 0.998 && md2 < 0.15, "step {step} CPU vs TP2: cos={c2:.6} md={md2:.5}");
        assert!(c12 >= 0.9995 && md12 < 0.1, "step {step} TP1 vs TP2: cos={c12:.6} md={md12:.5}");
    }
    Ok(())
}
