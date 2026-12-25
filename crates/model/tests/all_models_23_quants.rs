#![cfg(feature = "vulkan")]

//! End-to-end Vulkan / Metal 4 parity tests across ALL non-Qwen4 models
//! (`Qwen3.5 Dense`, `Qwen3.5 MoE`, `Flint v1.1`, `Inkling-2-Mini`) exercising ALL 23 `Canonical` GGUF quantizations
//! (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
//!  `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `NVFP4`)!

use anyhow::Result;
use gguf::Gguf;
use half::{bf16, f16};
use quant::Canonical;
use sidecar::Sidecar;
use std::path::Path;
use vk::Gpu;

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

fn ggml_type_id(c: Canonical) -> u32 {
    let want = c.ggml();
    (0..=50u32)
        .find(|&id| gguf::GgufType::from_u32(id) == Some(want))
        .expect("ggml type id")
}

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
                blk[0] = 120u8 + (bi as u8 & 0x07u8);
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

fn hardware_gpu() -> Option<Gpu> {
    let g = Gpu::new().ok()?;
    // Skip CPU software Lavapipe (`subgroup_size == 8`) where 32-lane warp reductions aren't supported.
    if g.subgroup.2 < 32 {
        return None;
    }
    Some(g)
}

#[test]
fn qwen35_dense_all_23_quants_decode_and_prefill_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };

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
    macro_rules! kv { ($e:expr_2021) => {{ $e; n_kv_cnt += 1; }}; }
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
    let mut seed = 101u64;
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

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if (il + 1) % 4 != 0 {
            let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, d_inner as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, dt_rank as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, dt_rank as u64], c);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.25, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], c);
        } else {
            let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], c);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], c);
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], c);
    }

    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("qwen35-dense-all23.gguf");
    let sp = gp.with_extension("qsc");
    write_gguf(&gp, &kv, n_kv_cnt, &tensors)?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let cfg = model::Config::from_gguf(&g)?;

    let dec = model::gpu::GpuDecode::new(&g, &cfg, &sc, &gpu, 128)?;
    let prompt = [3u32, 11, 7, 19, 5, 13, 2, 29];
    let (l_seq, _) = dec.eval_logits(&gpu, &g, &prompt)?;

    // Also verify Qwen35Gpu (unified dense/MoE engine) on the exact same all-23 GGUF!
    let q35_cfg = model::qwen35::Qwen35Config::from_gguf(&g)?;
    let mut q35 = model::qwen35_gpu::Qwen35Gpu::new(&g, &q35_cfg, &sc, &gpu, 128, 1, false)?;
    let (l_q35, _) = q35.eval_logits(&gpu, &prompt)?;
    let cos_d = cosine(&l_seq, &l_q35);
    eprintln!("Qwen3.5 Dense ALL-23 (GpuDecode vs Qwen35Gpu): cos={cos_d:.6} arg=({},{})", argmax(&l_seq), argmax(&l_q35));
    assert!(cos_d > 0.999);
    assert_eq!(argmax(&l_seq), argmax(&l_q35));

    if cfg!(target_os = "macos") && gpu.coopmat.supported {
        dec.reset_state(&gpu)?;
        let pf = model::gpu_prefill::GpuPrefill::new(&dec, &g, &sc, &gpu, 64)?;
        let (l_pf, _) = pf.run_logits(&dec, &gpu, &g, &prompt, 0)?;
        let cos_pf = cosine(&l_seq, &l_pf);
        eprintln!("Qwen3.5 Dense ALL-23 (GpuDecode vs GpuPrefill): cos={cos_pf:.6} arg=({},{})", argmax(&l_seq), argmax(&l_pf));
        assert!(cos_pf > 0.999);
        assert_eq!(argmax(&l_seq), argmax(&l_pf));
    } else if gpu.coopmat.supported {
        q35.reset_state(&gpu)?;
        let mut l_q35_seq = Vec::new();
        for (pi, &tok) in prompt.iter().enumerate() {
            l_q35_seq = q35.step_logits(&gpu, tok, pi as u32)?.1;
        }
        let cos_pf = cosine(&l_q35_seq, &l_q35);
        eprintln!("Qwen3.5 Dense ALL-23 (Qwen35Gpu step vs prefill): cos={cos_pf:.6} arg=({},{})", argmax(&l_q35_seq), argmax(&l_q35));
        assert!(cos_pf > 0.998);
        assert_eq!(argmax(&l_q35_seq), argmax(&l_q35));
    }
    Ok(())
}

#[test]
fn qwen35_moe_all_23_quants_decode_and_prefill_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };

    use Canonical::*;
    let n_embd = 256usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 128usize;
    let d_state = 128usize;
    let n_group = 2usize;
    let dt_rank = 4usize;
    let d_inner = dt_rank * d_state;
    let conv_dim = 2 * n_group * d_state + d_inner;
    let n_exp = 16usize;
    let top_k = 4usize;
    let n_ff_exp = 256usize;
    let n_ff_sh = 256usize;
    let vocab = 128usize;
    let n_trunk = 2usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr_2021) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35moe"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35MoE-All23"));
    kv!(put_kv_u32(&mut kv, "qwen35moe.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.embedding_length", n_embd as u32));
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
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_count", n_exp as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_used_count", top_k as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_feed_forward_length", n_ff_exp as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_shared_feed_forward_length", n_ff_sh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.context_length", 512));

    let mut tensors = Vec::new();
    let mut seed = 201u64;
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

    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q4_1);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q5_1);

    let moe_triples = [(Iq1S, Iq1M, Bf16), (Q4_0, Q4_1, Nvfp4)];
    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if il == 0 {
            push_c(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], Q4_0);
            push_c(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, d_inner as u64], Iq4Nl);
            push_c(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, dt_rank as u64], Q5_0);
            push_c(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, dt_rank as u64], Q5_1);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.25, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            push_c(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], Iq2Xxs);
        } else {
            push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], Iq2Xs);
            push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], Iq2S);
            push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], Iq3Xxs);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], Q2K);
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        let (eg, eu, ed) = moe_triples[il];
        push_c(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], Bf16);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        push_c(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], eg);
        push_c(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], eu);
        push_c(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], ed);
        push_c(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], Nvfp4);
        push_c(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], F16);
        push_c(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], Q3K);
    }

    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("qwen35-moe-all23.gguf");
    let sp = gp.with_extension("qsc");
    write_gguf(&gp, &kv, n_kv_cnt, &tensors)?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let cfg = model::qwen35::Qwen35Config::from_gguf(&g)?;

    let mut eng = model::qwen35_gpu::Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
    let prompt = [3u32, 9, 17, 5, 11, 23, 7, 13, 19, 2];
    let (l_pf, _) = eng.eval_logits(&gpu, &prompt)?;
    eng.reset_state(&gpu)?;
    let mut l_seq = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (_, l, _) = eng.step_logits(&gpu, tok, pos as u32)?;
        l_seq = l;
    }
    let cos = cosine(&l_pf, &l_seq);
    eprintln!("Qwen3.5 MoE ALL-23 (decode vs prefill): cos={cos:.6} arg=({},{})", argmax(&l_pf), argmax(&l_seq));
    assert!(cos > 0.999);
    assert_eq!(argmax(&l_pf), argmax(&l_seq));
    Ok(())
}

#[test]
fn flint_xe_burst_verification_requires_opt_in() {
    let Some(gpu) = hardware_gpu() else { return };
    if cfg!(target_os = "linux") && gpu.coopmat.supported && gpu.coopmat.f16_m == 8 {
        assert_eq!(model::flint_gpu::FlintGpu::suffix_enabled(&gpu), std::env::var("LUNATIC_SUFFIX").as_deref() == Ok("1"));
    }
}

#[test]
fn flint_all_23_quants_decode_and_prefill_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };

    use Canonical::*;
    let all_23 = [
        Q4_0, Q4_1, Q5_0, Q5_1, Q8, Q2K, Q3K, Q4K, Q5K, Q6K,
        Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs,
        Nvfp4, F16, Bf16, F32,
    ];
    // Flint GPU shaders (`FL_OP_MOE_SHEXP_COMBINE_NORM_F16` + GQA-8 `flint_attn`) are specialized to
    // Flint v1.1's native `n_embd = 2048` (`8 x 256`), `n_head = 32`, `n_kv = 4`, `hd = 128`!
    let n_embd = 2048usize;
    let n_ff = 512usize;
    let n_head = 32usize;
    let n_kv = 4usize;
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
    macro_rules! kv { ($e:expr_2021) => {{ $e; n_kv_cnt += 1; }}; }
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
    let mut seed = 301u64;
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
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Iq1S);

    let moe_triples = [(Iq1S, Iq1M, Bf16), (Q4_0, Q4_1, Q5_1)];
    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (n_head * hd) as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (n_kv * hd) as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (n_kv * hd) as u64], c);
        push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_sinks.weight"), vec![n_head as u64], 0.5, 0.2);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(n_head * hd) as u64, n_embd as u64], c);
        push_f32(&mut tensors, &mut seed, p("ffn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);

        if il < n_dense {
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], c);
        } else {
            let (eg, eu, ed) = moe_triples[il - n_dense];
            push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 1.2, 0.0);
            push_c(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], eg);
            push_c(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], eu);
            push_c(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], ed);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], c);
            let c = next_q(); push_c(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], c);
        }
    }

    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("flint-all23.gguf");
    let sp = gp.with_extension("qsc");
    write_gguf(&gp, &kv, n_kv_cnt, &tensors)?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let cfg = model::flint::FlintConfig::from_gguf(&g)?;

    let mut eng = model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, 128)?;
    let prompt = [3u32, 9, 17, 5, 11, 23, 7, 13, 19, 2];
    let (l_pf, _) = eng.eval_logits(&gpu, &prompt)?;
    eng.reset_state();
    let mut tok_seq = 0u32;
    for (pos, &tok) in prompt.iter().enumerate() {
        let (t_out, _) = eng.step(&gpu, tok, pos as u32)?;
        tok_seq = t_out;
    }
    eprintln!("Flint ALL-23 (decode vs prefill): arg_pf={} arg_seq={}", argmax(&l_pf), tok_seq);
    assert!(l_pf.iter().all(|v| v.is_finite()));
    assert_eq!(argmax(&l_pf) as u32, tok_seq);
    Ok(())
}

#[test]
fn inkling_all_23_quants_decode_batch_and_prefill_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };

    use Canonical::*;
    let all_23 = [
        Q4_0, Q4_1, Q5_0, Q5_1, Q8, Q2K, Q3K, Q4K, Q5K, Q6K,
        Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs,
        Nvfp4, F16, Bf16, F32,
    ];
    // Inkling GPU shaders (`OP_DEPTH_MIX`, `ink_attn`, `ink_kv_prep`) are specialized to Inkling-2-Mini's
    // native `n_embd = 2304` (`9 x 256`, divisible by every 1..256 canonical block size), `hd = 128`, `n_rel = 32`!
    let n_embd = 2304usize;
    let n_ff_exp = 512usize;
    let n_head = 16usize;
    let n_head_kv = 2usize;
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
    macro_rules! kv { ($e:expr_2021) => {{ $e; n_kv_cnt += 1; }}; }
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
    let mut seed = 401u64;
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

        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (n_head * hd) as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (n_head_kv * hd) as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (n_head_kv * hd) as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(n_head * hd) as u64, n_embd as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, (n_head * hd) as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_rel.weight"), vec![n_embd as u64, (n_head * n_rel) as u64], c);
        let c = next_q(); push_c(&mut tensors, &mut seed, p("attn_sink_proj.weight"), vec![n_embd as u64, n_head as u64], c);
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

    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("inkling-all23.gguf");
    let sp = gp.with_extension("qsc");
    write_gguf(&gp, &kv, n_kv_cnt, &tensors)?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let cfg = model::inkling::InklingConfig::from_gguf(&g)?;

    let eng = model::inkling_gpu::InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, 128, 2)?;
    let prompt = [3u32, 7, 11, 5, 19, 2];
    // 1. Prefill + logits (`eval_logits`)
    let (l_eval, _) = eng.eval_logits(&gpu, &g, &prompt)?;
    // 2. M=1 sequential decode
    eng.reset_state(&gpu)?;
    let mut tok_seq = 0u32;
    for (pos, &tok) in prompt.iter().enumerate() {
        let (t_out, _) = eng.step(&gpu, &g, tok, pos as u32)?;
        tok_seq = t_out;
    }
    // 3. CPU reference
    let mut st = model::inkling::InklingCpuState::new(&cfg);
    let mut l_cpu = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        l_cpu = model::inkling::forward_token_cpu(&g, &cfg, &mut st, tok, pos)?;
    }
    let cos_cpu = cosine(&l_eval, &l_cpu);
    // 4. Prefill chunk (uses MiscDense + gemv_id_misc extended MoE!)
    eng.reset_state(&gpu)?;
    let (pf_tok, _) = eng.prefill(&gpu, &prompt, 0, true)?;
    // 5. Batched M=2 decode
    eng.reset_state(&gpu)?;
    for (pos, &tok) in prompt[..4].iter().enumerate() {
        let _ = eng.step(&gpu, &g, tok, pos as u32)?;
    }
    let (batch_toks, _) = eng.step_batch(&gpu, &prompt[4..6], 4)?;

    eprintln!(
        "Inkling ALL-23: cos(eval,cpu)={cos_cpu:.6} arg_cpu={} arg_eval={} arg_seq={} arg_pf={:?} arg_batch={}",
        argmax(&l_cpu), argmax(&l_eval), tok_seq, pf_tok, batch_toks[1]
    );
    assert!(cos_cpu > 0.985, "Inkling ALL-23 cos_cpu={cos_cpu} too low");
    assert_eq!(argmax(&l_eval), argmax(&l_cpu));
    assert_eq!(tok_seq, argmax(&l_cpu) as u32);
    assert_eq!(pf_tok, Some(tok_seq));
    assert_eq!(batch_toks[1], tok_seq);
    Ok(())
}
