#![cfg(feature = "vulkan")]

//! Comprehensive GPU parity, SWA ring-wrap, order-invariance, multi-sub-batch, and
//! chat-interleave tests for `eval_logits_batch` across:
//! - `Qwen35Gpu` (Dense & MoE)
//! - `Qwen35MetalEngine` / `GpuPrefill` (Dense macOS Metal 4)
//! - `FlintGpu` (SWA-wrap + global NoPE + MoE)
//! - `InklingGpu` (SWA-wrap + full-attn + short-conv + `prime_prefix` / `eval_logits` cache reuse)
//! - `Dory2Gpu` (sequential batch path over DeltaProduct anchors, macOS Metal)

mod common;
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

fn hardware_gpu() -> Option<Gpu> {
    let g = Gpu::new().ok()?;
    if g.subgroup.2 < 32 {
        return None;
    }
    Some(g)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
}

fn build_synth_qwen35_dense(ctx: u32) -> Result<(tempfile::TempDir, Gguf, Sidecar, usize)> {
    use Canonical::*;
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
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-BatchParity"));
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
    kv!(put_kv_u32(&mut kv, "qwen35.context_length", ctx));

    let mut tensors = Vec::new();
    let mut seed = 1001u64;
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

    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q8);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q8);

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if (il + 1) % 4 != 0 {
            push_c(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, d_inner as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, dt_rank as u64], Q8);
            push_c(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, dt_rank as u64], Q8);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.25, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            push_c(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], Q4K);
        } else {
            push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], Q8);
            push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], Q8);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], Q4K);
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        push_c(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], Q4K);
        push_c(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], Q4K);
        push_c(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], Q4K);
    }

    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("qwen35-dense-batch.gguf");
    let sp = gp.with_extension("qsc");
    write_gguf(&gp, &kv, n_kv_cnt, &tensors)?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 16384)?;
    let sc = Sidecar::open(&sp)?;
    Ok((tmp, g, sc, vocab))
}

#[test]
fn kv_estimate_follows_what_the_engines_allocate() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    if !gpu.coopmat.supported {
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        let (_tmp, g, sc, _) = build_synth_qwen35_dense(65_536)?;
        let cfg = model::Config::from_gguf(&g)?;
        common::assert_kv_estimate("qwen35 dense", &g, &gpu, |ctx| {
            model::gpu::GpuDecode::new(&g, &cfg, &sc, &gpu, ctx).unwrap();
        });
    }
    let (_tmp, g, sc, _) = build_synth_qwen35_moe(65_536, 128, 1.0)?;
    let cfg = model::qwen35::Qwen35Config::from_gguf(&g)?;
    common::assert_kv_estimate("qwen35 MoE", &g, &gpu, |ctx| {
        model::qwen35_gpu::Qwen35Gpu::new(&g, &cfg, &sc, &gpu, ctx, 1, false).unwrap();
    });
    let (_tmp, g, sc, _) = build_synth_flint(65_536)?;
    let cfg = model::flint::FlintConfig::from_gguf(&g)?;
    common::assert_kv_estimate("flint", &g, &gpu, |ctx| {
        model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, ctx).unwrap();
    });
    Ok(())
}

#[test]
fn qwen35_dense_eval_logits_batch_parity_order_and_interleave() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    if !gpu.coopmat.supported {
        return Ok(());
    }

    let (_tmp, g, sc, vocab) = build_synth_qwen35_dense(256)?;
    let q35_cfg = model::qwen35::Qwen35Config::from_gguf(&g)?;

    let prefix: Vec<u32> = (0..24).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
    let s0 = vec![11u32, 27, 45, 89, 12, 34, 56, 78, 91];
    let s1 = vec![5u32, 19, 73, 42, 61, 88, 13, 99, 7, 24, 51, 63];
    let s2 = vec![33u32, 67, 81];
    let s3 = vec![101u32];
    let s4 = vec![22u32, 44, 66, 88, 10, 30, 50, 70];
    let suffixes: [&[u32]; 5] = [&s0, &s1, &s2, &s3, &s4];
    let rev_suffixes: [&[u32]; 5] = [&s4, &s3, &s2, &s1, &s0];

    // 1. Verify Qwen35Gpu (force multi-sub-batch split via set_prefill_chunk_cap(Some(14))).
    {
        let mut q35 = model::qwen35_gpu::Qwen35Gpu::new(&g, &q35_cfg, &sc, &gpu, 256, 1, false)?;
        let mut seq_ref = Vec::with_capacity(suffixes.len());
        for &s in &suffixes {
            let mut full = prefix.clone();
            full.extend_from_slice(s);
            seq_ref.push(q35.eval_logits(&gpu, &full)?.0);
        }

        q35.set_prefill_chunk_cap(Some(14));
        let _ = q35.prime_prefix(&gpu, &prefix)?;
        let (bat_fwd, hit_fwd) = q35.eval_logits_batch(&gpu, &prefix, &suffixes)?;
        assert_eq!(hit_fwd, suffixes.len() * prefix.len());
        let (bat_rev, hit_rev) = q35.eval_logits_batch(&gpu, &prefix, &rev_suffixes)?;
        assert_eq!(hit_rev, suffixes.len() * prefix.len());
        // Intel Xe runs dense prefill on int8 XMX (`gemm_kq_xmx`) with Q8 activations: the chunk
        // split of a batched suffix adds ~1e-2 logit noise on this random-weight toy.
        let seq_tol = if gpu.coop_mat_i8_xmx { 2e-2 } else { 5e-3 };
        for (i, suf) in suffixes.iter().enumerate() {
            let d_seq = max_abs_diff(&seq_ref[i], &bat_fwd[i]);
            let d_ord = max_abs_diff(&bat_fwd[i], &bat_rev[suffixes.len() - 1 - i]);
            assert!(d_seq < seq_tol, "Qwen35Gpu dense suf[{i}] (len={}) seq diff={d_seq}", suf.len());
            assert_eq!(argmax(&seq_ref[i]), argmax(&bat_fwd[i]));
            assert!(d_ord < 1e-6, "Qwen35Gpu dense suf[{i}] order diff={d_ord}");
        }

        // Edge cases + chat interleave
        assert_eq!(q35.eval_logits_batch(&gpu, &prefix, &[])?.0.len(), 0);
        assert!(q35.eval_logits_batch(&gpu, &prefix, &[&[]]).is_err());
        assert!(q35.eval_logits_batch(&gpu, &vec![1u32; 252], &[&[2, 3, 4, 5, 6]]).is_err());
        let (ep_bat, ep_hit) = q35.eval_logits_batch(&gpu, &[], &[&s2, &s3])?;
        assert_eq!(ep_hit, 0);
        assert!(max_abs_diff(&q35.eval_logits(&gpu, &s2)?.0, &ep_bat[0]) < 1e-5);

        let mut cold = model::qwen35_gpu::Qwen35Gpu::new(&g, &q35_cfg, &sc, &gpu, 256, 1, false)?;
        let mut shared_chat = prefix.clone();
        shared_chat.extend_from_slice(&[7, 14, 21, 28, 35, 42, 49, 56, 63]);
        let mut tok_cold = Vec::new();
        cold.generate_stream(&gpu, &shared_chat, 6, None, &mut |t| { tok_cold.push(t); true })?;
        let mut tok_after = Vec::new();
        let cached = q35.restore_prefix_or_reset(&gpu, &shared_chat, false)?;
        q35.generate_stream(&gpu, &shared_chat[cached..], 6, None, &mut |t| { tok_after.push(t); true })?;
        assert_eq!(tok_after, tok_cold, "Qwen35Gpu post-batch chat drifted");
    }

    // 2. Verify Qwen35MetalEngine / GpuPrefill on macOS Metal 4.
    #[cfg(target_os = "macos")]
    {
        let mut qm = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, 256, None, false)?;
        let mut seq_ref = Vec::with_capacity(suffixes.len());
        for &s in &suffixes {
            let mut full = prefix.clone();
            full.extend_from_slice(s);
            seq_ref.push(qm.eval_logits(&gpu, &g, &full)?.0);
        }

        assert_eq!(qm.prime_prefix(&gpu, &g, &prefix)?, 0);
        assert_eq!(qm.prime_prefix(&gpu, &g, &prefix)?, prefix.len());
        let (bat_fwd, hit_fwd) = qm.eval_logits_batch(&gpu, &g, &prefix, &suffixes)?;
        assert_eq!(hit_fwd, suffixes.len() * prefix.len());
        let (bat_rev, hit_rev) = qm.eval_logits_batch(&gpu, &g, &prefix, &rev_suffixes)?;
        assert_eq!(hit_rev, suffixes.len() * prefix.len());
        for (i, suf) in suffixes.iter().enumerate() {
            let d_seq = max_abs_diff(&seq_ref[i], &bat_fwd[i]);
            let d_ord = max_abs_diff(&bat_fwd[i], &bat_rev[suffixes.len() - 1 - i]);
            assert!(d_seq < 5e-3, "Qwen35Metal suf[{i}] (len={}) seq diff={d_seq}", suf.len());
            assert_eq!(argmax(&seq_ref[i]), argmax(&bat_fwd[i]));
            assert!(d_ord < 1e-5, "Qwen35Metal suf[{i}] order diff={d_ord}");
        }

        // Exact `prefix` eval_logits after `eval_logits_batch` (last_logits = None) uses strict anchor rather than resetting to 0.
        let (_, px_hit) = qm.eval_logits(&gpu, &g, &prefix)?;
        let (px_cold, _) = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, 256, None, false)?.eval_logits(&gpu, &g, &prefix)?;
        let (px_cached, _) = qm.eval_logits(&gpu, &g, &prefix)?;
        assert!(max_abs_diff(&px_cold, &px_cached) < 1e-4);
        assert!(px_hit <= prefix.len());

        assert!(qm.eval_logits_batch(&gpu, &g, &prefix, &[&[]]).is_err());
        assert!(qm.eval_logits_batch(&gpu, &g, &vec![1u32; 252], &[&[2, 3, 4, 5, 6]]).is_err());
        let (sgl, _) = qm.eval_logits_batch(&gpu, &g, &prefix, &[&s0])?;
        assert!(max_abs_diff(&seq_ref[0], &sgl[0]) < 1e-5);

        let mut cold = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, 256, None, false)?;
        let mut shared_chat = prefix.clone();
        shared_chat.extend_from_slice(&[7, 14, 21, 28, 35, 42, 49, 56, 63]);
        let mut tok_cold = Vec::new();
        cold.generate_stream(&gpu, &g, &shared_chat, 6, None, None, &[], &mut |t| { tok_cold.push(t); true })?;
        // Verify Qwen35MetalEngine post-batch generate_stream (with HybridPrefixCache hit!) matches cold baseline.
        let mut tok_after = Vec::new();
        let (_, chat_hit) = qm.generate_stream(&gpu, &g, &shared_chat, 6, None, None, &[], &mut |t| { tok_after.push(t); true })?;
        assert_eq!(chat_hit, prefix.len());
        assert_eq!(tok_after, tok_cold, "Qwen35Metal post-batch chat drifted");
    }

    Ok(())
}

/// The wide token tile of the trunk matrix multiplies (`GpuPrefill::with_wide_bn(.., WIDE_BN)`, used for
/// chunks of `WIDE_BN` tokens or more) must leave the logits of a prefill unchanged wherever it runs:
/// on chunks of 128 and more tokens, through the fused gate and up projection, and on both sides of
/// a segmented call. A dispatch grid that skips part of a tile changes these logits, and comparing
/// the greedy text of a separate short prompt does not show it.
#[cfg(target_os = "macos")]
#[test]
fn qwen35_dense_wide_token_tile_matches_the_64_token_tile() -> Result<()> {
    use anyhow::Context;
    use model::gpu::GpuDecode;
    use model::gpu_prefill::{GpuPrefill, WIDE_BN};

    let Some(gpu) = hardware_gpu() else { return Ok(()) };
    if !gpu.coopmat.supported {
        return Ok(());
    }
    let (_tmp, g, sc, vocab) = build_synth_qwen35_dense(4096)?;

    // The gate and up projection take the fused pipe only when the two tensors are adjacent in
    // both sidecar streams; a model that does not meet that would leave the fused pipe untested.
    let n_layer = model::Config::from_gguf(&g)?.n_layer() as usize;
    for il in 0..n_layer {
        let gate = sc.tensor(&format!("blk.{il}.ffn_gate.weight")).context("ffn_gate")?;
        let up = sc.tensor(&format!("blk.{il}.ffn_up.weight")).context("ffn_up")?;
        assert!(
            gate.canonical == up.canonical
                && up.codes_off == gate.codes_off + gate.codes_len
                && up.params_off == gate.params_off + gate.params_len,
            "block {il}: ffn_gate and ffn_up are not adjacent in the sidecar"
        );
    }

    let cfg = model::Config::from_gguf(&g)?;
    let dec = GpuDecode::new(&g, &cfg, &sc, &gpu, 4096)?;
    let tokens: Vec<u32> = (0..2000usize).map(|i| ((i * 7919 + 13) % vocab) as u32).collect();
    let same = |a: &[f32], b: &[f32], what: &str| {
        assert_eq!(a.len(), b.len(), "{what}: logit counts differ");
        let differing = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(differing, 0, "{what}: {differing} of {} logits differ", a.len());
    };

    for max_batch in [128usize, 256, 512] {
        // Copies off: with them on, a device that reads copies by default sends every chunk of
        // 128 tokens or more through the 64-token copy pipe on both sides, and the wide tile
        // would never run.
        let narrow = GpuPrefill::with_wide_bn_and_copies(&dec, &g, &sc, &gpu, max_batch, 64, Some(false))?;
        let wide = GpuPrefill::with_wide_bn_and_copies(&dec, &g, &sc, &gpu, max_batch, WIDE_BN, Some(false))?;

        // 2,000 tokens in chunks of `max_batch`: every chunk but the last uses the wide tile
        dec.reset_state(&gpu)?;
        let (expected, _) = narrow.run_logits(&dec, &gpu, &g, &tokens, 0)?;
        dec.reset_state(&gpu)?;
        let (actual, _) = wide.run_logits(&dec, &gpu, &g, &tokens, 0)?;
        same(&expected, &actual, &format!("prefill of 2,000 tokens in chunks of {max_batch}"));

        // A segment of 200 tokens uses the wide tile and one of 47 keeps the stock tile; a
        // call packs at most `max_batch` tokens, so the 128-token chunk size cannot hold both.
        if max_batch >= 247 {
            // A segment of 200 tokens uses the wide tile and one of 47 keeps the stock tile
            let segs: Vec<&[u32]> = vec![&tokens[..200], &tokens[200..247]];
            let (expected, _) = narrow.run_segmented(&dec, &gpu, &g, &segs, 0)?;
            let (actual, _) = wide.run_segmented(&dec, &gpu, &g, &segs, 0)?;
            assert_eq!(expected.len(), segs.len());
            for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
                same(e, a, &format!("segment {i} of {} tokens", segs[i].len()));
            }
        }
    }
    Ok(())
}

/// The engine builds its batched prefill only for `hd == 256`. `expert_gain` scales the expert weights: at 1 the experts
/// hardly move the logits.
fn build_synth_qwen35_moe(ctx: u32, hd: usize, expert_gain: f32) -> Result<(tempfile::TempDir, Gguf, Sidecar, usize)> {
    use Canonical::*;
    let n_embd = 256usize;
    let nh = 4usize;
    let nkv = 2usize;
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
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35MoE-BatchParity"));
    kv!(put_kv_u32(&mut kv, "qwen35moe.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen35moe.rope.dimension_count", hd as u32 / 2));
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
    kv!(put_kv_u32(&mut kv, "qwen35moe.context_length", ctx));

    let mut tensors = Vec::new();
    let mut seed = 2001u64;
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

    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q8);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q8);

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if il == 0 {
            push_c(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, d_inner as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, dt_rank as u64], Q8);
            push_c(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, dt_rank as u64], Q8);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.25, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            push_c(&mut tensors, &mut seed, p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], Q4K);
        } else {
            push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], Q8);
            push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], Q8);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], Q4K);
        }
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        push_c(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], Q8);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        push_c(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], Q4_0);
        push_c(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], Q4_0);
        push_c(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], Q4_0);
        push_c(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], Q4K);
        push_c(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], Q4K);
        push_c(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], Q4K);
    }

    for t in tensors.iter_mut().filter(|t| t.name.ends_with("_exps.weight")) {
        for blk in t.bytes.chunks_exact_mut(Q4_0.block_bytes() as usize) {
            let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32() * expert_gain;
            blk[..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
        }
    }

    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("qwen35-moe-batch.gguf");
    let sp = gp.with_extension("qsc");
    write_gguf(&gp, &kv, n_kv_cnt, &tensors)?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    Ok((tmp, g, sc, vocab))
}

#[test]
fn qwen35_moe_eval_logits_batch_parity_and_subbatch_chunking() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    if !gpu.coopmat.supported {
        return Ok(());
    }

    let (_tmp, g, sc, vocab) = build_synth_qwen35_moe(256, 128, 1.0)?;
    let cfg = model::qwen35::Qwen35Config::from_gguf(&g)?;

    let mut eng = model::qwen35_gpu::Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 256, 1, false)?;
    let prefix: Vec<u32> = (0..20).map(|i| ((i * 5 + 9) % vocab) as u32).collect();
    let s0 = vec![10u32, 20, 30, 40, 50, 60, 70, 80, 90];
    let s1 = vec![15u32, 25, 35, 45, 55, 65, 75, 85, 95, 105];
    let s2 = vec![3u32, 6, 9];
    let s3 = vec![41u32, 82, 123, 4, 8, 12, 16, 20];
    let suffixes: [&[u32]; 4] = [&s0, &s1, &s2, &s3];
    let rev_suffixes: [&[u32]; 4] = [&s3, &s2, &s1, &s0];

    let mut seq_ref = Vec::with_capacity(suffixes.len());
    for &s in &suffixes {
        let mut full = prefix.clone();
        full.extend_from_slice(s);
        seq_ref.push(eng.eval_logits(&gpu, &full)?.0);
    }

    eng.set_prefill_chunk_cap(Some(12));
    let _ = eng.prime_prefix(&gpu, &prefix)?;
    let (bat_fwd, hit_fwd) = eng.eval_logits_batch(&gpu, &prefix, &suffixes)?;
    assert_eq!(hit_fwd, suffixes.len() * prefix.len());
    let (bat_rev, _) = eng.eval_logits_batch(&gpu, &prefix, &rev_suffixes)?;
    for (i, suf) in suffixes.iter().enumerate() {
        let d_seq = max_abs_diff(&seq_ref[i], &bat_fwd[i]);
        let d_ord = max_abs_diff(&bat_fwd[i], &bat_rev[suffixes.len() - 1 - i]);
        assert!(d_seq < 5e-3, "Qwen35Gpu MoE suf[{i}] (len={}) seq diff={d_seq}", suf.len());
        assert_eq!(argmax(&seq_ref[i]), argmax(&bat_fwd[i]));
        assert!(d_ord < 1e-6, "Qwen35Gpu MoE suf[{i}] order diff={d_ord}");
    }

    let mut cold = model::qwen35_gpu::Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 256, 1, false)?;
    let mut chat_p = prefix.clone();
    chat_p.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let mut tok_cold = Vec::new();
    cold.generate_stream(&gpu, &chat_p, 6, None, &mut |t| { tok_cold.push(t); true })?;
    let mut tok_after = Vec::new();
    // Like serve, restore the live prefix before passing only the suffix to generate_stream.
    let cached = eng.restore_prefix_or_reset(&gpu, &chat_p, false)?;
    assert_eq!(cached, prefix.len());
    eng.generate_stream(&gpu, &chat_p[cached..], 6, None, &mut |t| { tok_after.push(t); true })?;
    assert_eq!(tok_after, tok_cold, "Qwen35Gpu MoE post-batch chat drifted");
    Ok(())
}

fn build_synth_flint(ctx: u32) -> Result<(tempfile::TempDir, Gguf, Sidecar, usize)> {
    use Canonical::*;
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
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Flint-BatchParity"));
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
    kv!(put_kv_u32(&mut kv, "flint.context_length", ctx));

    let mut tensors = Vec::new();
    let mut seed = 3001u64;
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

    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q8);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q8);

    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (n_head * hd) as u64], Q4K);
        push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (n_kv * hd) as u64], Q8);
        push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (n_kv * hd) as u64], Q8);
        push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_sinks.weight"), vec![n_head as u64], 0.5, 0.2);
        push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(n_head * hd) as u64, n_embd as u64], Q4K);
        push_f32(&mut tensors, &mut seed, p("ffn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);

        if il < n_dense {
            push_c(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], Q4K);
        } else {
            push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 1.2, 0.0);
            push_c(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], Q4_0);
            push_c(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], Q4_0);
            push_c(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], Q4_0);
            push_c(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], Q4K);
            push_c(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], Q4K);
        }
    }

    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("flint-batch.gguf");
    let sp = gp.with_extension("qsc");
    write_gguf(&gp, &kv, n_kv_cnt, &tensors)?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    Ok((tmp, g, sc, vocab))
}

#[test]
fn flint_eval_logits_batch_swa_wrap_order_and_chat_interleave() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    if !gpu.coopmat.supported {
        return Ok(());
    }

    let (_tmp, g, sc, vocab) = build_synth_flint(256)?;
    let cfg = model::flint::FlintConfig::from_gguf(&g)?;

    let mut eng = model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, 256)?;
    // `prefix.len() == 20 > n_swa (8)` exercises SWA ring wrap!
    let prefix: Vec<u32> = (0..20).map(|i| ((i * 9 + 3) % vocab) as u32).collect();
    let s0 = vec![11u32, 23, 37, 41, 53, 67, 71, 83, 97];
    let s1 = vec![2u32, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24];
    let s2 = vec![99u32, 77, 55, 33];
    let s3 = vec![19u32];
    let s4 = vec![5u32, 15, 25, 35, 45, 55, 65, 75];
    let suffixes: [&[u32]; 5] = [&s0, &s1, &s2, &s3, &s4];
    let rev_suffixes: [&[u32]; 5] = [&s4, &s3, &s2, &s1, &s0];

    let mut seq_ref = Vec::with_capacity(suffixes.len());
    for &s in &suffixes {
        let mut full = prefix.clone();
        full.extend_from_slice(s);
        seq_ref.push(eng.eval_logits(&gpu, &full)?.0);
    }

    let _ = eng.prime_prefix(&gpu, &prefix)?;
    let mut cached_seq_ref = Vec::with_capacity(suffixes.len());
    for &s in &suffixes {
        let mut full = prefix.clone();
        full.extend_from_slice(s);
        let (l, h) = eng.eval_logits(&gpu, &full)?;
        assert_eq!(h, prefix.len());
        cached_seq_ref.push(l);
    }

    eng.set_prefill_chunk_cap(Some(22));
    let (bat_fwd, hit_fwd) = eng.eval_logits_batch(&gpu, &prefix, &suffixes)?;
    assert_eq!(hit_fwd, suffixes.len() * prefix.len());
    let (bat_rev, hit_rev) = eng.eval_logits_batch(&gpu, &prefix, &rev_suffixes)?;
    assert_eq!(hit_rev, suffixes.len() * prefix.len());

    for (i, suf) in suffixes.iter().enumerate() {
        let d_cold = max_abs_diff(&seq_ref[i], &bat_fwd[i]);
        let d_cached = max_abs_diff(&cached_seq_ref[i], &bat_fwd[i]);
        let d_ord = max_abs_diff(&bat_fwd[i], &bat_rev[suffixes.len() - 1 - i]);
        assert!(d_cold < 1e-4, "Flint suf[{i}] (len={}) cold seq diff={d_cold}", suf.len());
        if suf.len() >= 8 {
            assert!(d_cached < 1e-4, "Flint suf[{i}] (len={}) cached seq diff={d_cached}", suf.len());
        } else {
            // Suffixes < 8 tokens use single-token GEMV (`step`) in `eval_logits`, so compare argmax.
            assert_eq!(argmax(&cached_seq_ref[i]), argmax(&bat_fwd[i]));
        }
        assert_eq!(argmax(&seq_ref[i]), argmax(&bat_fwd[i]));
        assert_eq!(d_ord, 0.0, "Flint suf[{i}] order diff={d_ord}");
    }

    assert!(eng.eval_logits_batch(&gpu, &prefix, &[&[]]).is_err());
    assert!(eng.eval_logits_batch(&gpu, &vec![1u32; 252], &[&[2, 3, 4, 5, 6]]).is_err());

    // Prefix cache integrity & post-batch sequential eval_logits interleave
    let mut full0 = prefix.clone();
    full0.extend_from_slice(&s0);
    let (post_logits, post_hit) = eng.eval_logits(&gpu, &full0)?;
    assert_eq!(post_hit, prefix.len());
    assert!(max_abs_diff(&seq_ref[0], &post_logits) < 1e-5);

    // Unrelated empty-prefix fallback (overwrites global KV starting at 0, so check after prefix reuse).
    let (ep_bat, ep_hit) = eng.eval_logits_batch(&gpu, &[], &[&s2, &s3])?;
    assert_eq!(ep_hit, 0);
    assert!(max_abs_diff(&eng.eval_logits(&gpu, &s2)?.0, &ep_bat[0]) < 1e-5);
    Ok(())
}

#[test]
fn inkling_eval_logits_batch_swa_wrap_prefix_cache_and_chat_interleave() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };

    use Canonical::*;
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
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Inkling-BatchParity"));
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
    let mut seed = 4001u64;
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

    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Q8);
    push_f32(&mut tensors, &mut seed, "token_embd_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_f32(&mut tensors, &mut seed, "output_res_query.weight".into(), vec![n_embd as u64], 0.1, 0.0);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q8);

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

        push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (n_head * hd) as u64], Q4K);
        push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (n_head_kv * hd) as u64], Q8);
        push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (n_head_kv * hd) as u64], Q8);
        push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(n_head * hd) as u64, n_embd as u64], Q4K);
        push_c(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, (n_head * hd) as u64], Q4K);
        push_c(&mut tensors, &mut seed, p("attn_rel.weight"), vec![n_embd as u64, (n_head * n_rel) as u64], Q8);
        push_c(&mut tensors, &mut seed, p("attn_sink_proj.weight"), vec![n_embd as u64, n_head as u64], Q8);
        if !is_swa[ip] {
            push_f32(&mut tensors, &mut seed, p("attn_k_conv_proj.weight"), vec![n_embd as u64, (n_head_kv * 4) as u64], 0.08, 0.0);
            push_f32(&mut tensors, &mut seed, p("attn_v_conv_proj.weight"), vec![n_embd as u64, (n_head_kv * 4) as u64], 0.08, 0.0);
        }
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.8, 0.0);
        push_c(&mut tensors, &mut seed, p("ffn_gate_up_exps.weight"), vec![n_embd as u64, (2 * n_ff_exp) as u64, n_exp as u64], Q4_0);
        push_c(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], Q4_0);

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
    let gp = tmp.path().join("inkling-batch.gguf");
    let sp = gp.with_extension("qsc");
    write_gguf(&gp, &kv, n_kv_cnt, &tensors)?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let cfg = model::inkling::InklingConfig::from_gguf(&g)?;

    common::assert_kv_estimate("inkling", &g, &gpu, |ctx| {
        model::inkling_gpu::InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, ctx, 2).unwrap();
    });
    let eng = model::inkling_gpu::InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, 256, 2)?;
    // `prefix.len() == 36 > sliding_window (16)` exercises SWA wrap + `log_scale` tau (`> 32`)!
    let prefix: Vec<u32> = (0..36).map(|i| ((i * 11 + 5) % vocab) as u32).collect();
    let s0 = vec![10u32, 22, 34, 46, 58, 70, 82, 94, 106, 118, 12, 24, 36, 48, 60, 72, 84];
    let s1 = vec![7u32, 19, 31, 43, 55, 67, 79, 91, 103];
    let s2 = vec![5u32, 15, 25];
    let s3 = vec![77u32];
    let s4 = vec![9u32, 18, 27, 36, 45];
    let suffixes: [&[u32]; 5] = [&s0, &s1, &s2, &s3, &s4];
    let rev_suffixes: [&[u32]; 5] = [&s4, &s3, &s2, &s1, &s0];

    let mut seq_ref = Vec::with_capacity(suffixes.len());
    for &s in &suffixes {
        let mut full = prefix.clone();
        full.extend_from_slice(s);
        seq_ref.push(eng.eval_logits(&gpu, &g, &full)?.0);
    }

    // Verify prime_prefix exact snapshot + cache hit
    assert_eq!(eng.prime_prefix(&gpu, &g, &prefix, None)?, 0);
    assert_eq!(eng.prime_prefix(&gpu, &g, &prefix, None)?, prefix.len());

    let mut cached_seq_ref = Vec::with_capacity(suffixes.len());
    for &s in &suffixes {
        let mut full = prefix.clone();
        full.extend_from_slice(s);
        let (l, h) = eng.eval_logits(&gpu, &g, &full)?;
        assert_eq!(h, prefix.len());
        cached_seq_ref.push(l);
    }

    let (bat_fwd, hit_fwd) = eng.eval_logits_batch(&gpu, &g, &prefix, &suffixes)?;
    assert_eq!(hit_fwd, suffixes.len() * prefix.len());
    let (bat_rev, hit_rev) = eng.eval_logits_batch(&gpu, &g, &prefix, &rev_suffixes)?;
    assert_eq!(hit_rev, suffixes.len() * prefix.len());

    for (i, suf) in suffixes.iter().enumerate() {
        let d_cold = max_abs_diff(&seq_ref[i], &bat_fwd[i]);
        let d_cached = max_abs_diff(&cached_seq_ref[i], &bat_fwd[i]);
        let d_ord = max_abs_diff(&bat_fwd[i], &bat_rev[suffixes.len() - 1 - i]);
        // Segmented ShortConv uses `SPEC_2=1` so unsegmented `SPEC_2=0` keeps exact baseline Metal scheduling;
        // a 1-ULP FMA scheduling delta across synthetic random MoE routing shifts logits by up to ~0.09 with identical argmax.
        assert!(d_cold < 1.5e-1, "Inkling suf[{i}] (len={}) cold diff={d_cold}", suf.len());
        assert!(d_cached < 1.5e-1, "Inkling suf[{i}] (len={}) cached diff={d_cached}", suf.len());
        assert_eq!(argmax(&seq_ref[i]), argmax(&bat_fwd[i]));
        assert_eq!(d_ord, 0.0, "Inkling suf[{i}] order diff={d_ord}");
    }

    // Edge cases: ctx overflow & empty suffix
    assert!(eng.eval_logits_batch(&gpu, &g, &prefix, &[&[]]).is_err());
    assert!(eng.eval_logits_batch(&gpu, &g, &vec![1u32; 252], &[&[2, 3, 4, 5, 6]]).is_err());

    // Issue #120: oversize prompts must return an error before prefill/snapshot touches KV past ctx.
    let too_long = vec![5u32; 257];
    let mut emitted = 0usize;
    let err = eng
        .generate_stream(&gpu, &g, &too_long, 4, None, &mut |_| {
            emitted += 1;
            true
        })
        .unwrap_err();
    assert!(err.to_string().contains("exceeds ctx"), "{err:#}");
    assert_eq!(emitted, 0);
    let seg = [model::vision::InputSegment::Text(&too_long)];
    assert!(eng.eval_logits_mm(&gpu, &seg).is_err());
    assert!(eng.generate_stream_mm(&gpu, &g, &seg, 4, None, &mut |_| true).is_err());
    assert!(eng.prefill(&gpu, &too_long, 0, true).is_err());

    // Post-batch sequential eval_logits reusing primed prefix + chat generate_stream interleave!
    let mut full0 = prefix.clone();
    full0.extend_from_slice(&s0);
    let (post_logits, post_hit) = eng.eval_logits(&gpu, &g, &full0)?;
    assert_eq!(post_hit, prefix.len());
    assert!(max_abs_diff(&cached_seq_ref[0], &post_logits) < 1e-5);

    let cold = model::inkling_gpu::InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, 256, 2)?;
    let mut shared_chat = prefix.clone();
    shared_chat.extend_from_slice(&[4, 8, 12, 16, 20]);
    let mut tok_cold = Vec::new();
    cold.generate_stream(&gpu, &g, &shared_chat, 5, None, &mut |t| { tok_cold.push(t); true })?;
    let mut tok_after = Vec::new();
    eng.generate_stream(&gpu, &g, &shared_chat, 5, None, &mut |t| { tok_after.push(t); true })?;
    assert_eq!(tok_after, tok_cold, "Inkling post-batch chat drifted");
    Ok(())
}

#[test]
#[ignore = "microbenchmark"]
fn synth_batch_speedup_bench() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    if !gpu.coopmat.supported {
        return Ok(());
    }
    let ctx = 512u32;
    let prefix_len = 128usize;
    let q_count = 10usize;
    let suf_len = 16usize;
    let reps = 5usize;

    let median_ms = |mut v: Vec<f64>| -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };

    // 1. Qwen35Gpu (MoE)
    {
        let (_tmp, g, sc, vocab) = build_synth_qwen35_moe(ctx, 128, 1.0)?;
        let cfg = model::qwen35::Qwen35Config::from_gguf(&g)?;
        let mut eng = model::qwen35_gpu::Qwen35Gpu::new(&g, &cfg, &sc, &gpu, ctx, 1, false)?;
        let prefix: Vec<u32> = (0..prefix_len).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        let sufs: Vec<Vec<u32>> = (0..q_count)
            .map(|q| (0..suf_len).map(|t| ((q * 13 + t * 7 + 1) % vocab) as u32).collect())
            .collect();
        let suf_refs: Vec<&[u32]> = sufs.iter().map(|s| s.as_slice()).collect();
        let _ = eng.prime_prefix(&gpu, &prefix)?;
        // Warmup
        for s in &suf_refs {
            let mut full = prefix.clone();
            full.extend_from_slice(s);
            let _ = eng.eval_logits(&gpu, &full)?;
        }
        let _ = eng.eval_logits_batch(&gpu, &prefix, &suf_refs)?;

        let mut seq_ms = Vec::with_capacity(reps);
        let mut bat_ms = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            for s in &suf_refs {
                let mut full = prefix.clone();
                full.extend_from_slice(s);
                let _ = eng.eval_logits(&gpu, &full)?;
            }
            seq_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = std::time::Instant::now();
            let _ = eng.eval_logits_batch(&gpu, &prefix, &suf_refs)?;
            bat_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        let sm = median_ms(seq_ms);
        let bm = median_ms(bat_ms);
        println!("[Synth Qwen35Gpu MoE] warm ctx={prefix_len} Q={q_count} suf={suf_len}: seq={sm:.2}ms bat={bm:.2}ms ({:.2}x)", sm / bm);
    }

    // 2. Qwen35MetalEngine (Dense)
    #[cfg(target_os = "macos")]
    {
        let (_tmp, g, sc, vocab) = build_synth_qwen35_dense(ctx)?;
        let mut qm = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, ctx, None, false)?;
        let prefix: Vec<u32> = (0..prefix_len).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        let sufs: Vec<Vec<u32>> = (0..q_count)
            .map(|q| (0..suf_len).map(|t| ((q * 13 + t * 7 + 1) % vocab) as u32).collect())
            .collect();
        let suf_refs: Vec<&[u32]> = sufs.iter().map(|s| s.as_slice()).collect();
        let _ = qm.prime_prefix(&gpu, &g, &prefix)?;
        for s in &suf_refs {
            let mut full = prefix.clone();
            full.extend_from_slice(s);
            let _ = qm.eval_logits(&gpu, &g, &full)?;
        }
        let _ = qm.eval_logits_batch(&gpu, &g, &prefix, &suf_refs)?;

        let mut seq_ms = Vec::with_capacity(reps);
        let mut bat_ms = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            for s in &suf_refs {
                let mut full = prefix.clone();
                full.extend_from_slice(s);
                let _ = qm.eval_logits(&gpu, &g, &full)?;
            }
            seq_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = std::time::Instant::now();
            let _ = qm.eval_logits_batch(&gpu, &g, &prefix, &suf_refs)?;
            bat_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        let sm = median_ms(seq_ms);
        let bm = median_ms(bat_ms);
        println!("[Synth Qwen35Metal Dense] warm ctx={prefix_len} Q={q_count} suf={suf_len}: seq={sm:.2}ms bat={bm:.2}ms ({:.2}x)", sm / bm);
    }

    // 3. FlintGpu
    {
        let (_tmp, g, sc, vocab) = build_synth_flint(ctx)?;
        let cfg = model::flint::FlintConfig::from_gguf(&g)?;
        let mut eng = model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, ctx)?;
        let prefix: Vec<u32> = (0..prefix_len).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        let sufs: Vec<Vec<u32>> = (0..q_count)
            .map(|q| (0..suf_len).map(|t| ((q * 13 + t * 7 + 1) % vocab) as u32).collect())
            .collect();
        let suf_refs: Vec<&[u32]> = sufs.iter().map(|s| s.as_slice()).collect();
        let _ = eng.prime_prefix(&gpu, &prefix)?;
        for s in &suf_refs {
            let mut full = prefix.clone();
            full.extend_from_slice(s);
            let _ = eng.eval_logits(&gpu, &full)?;
        }
        let _ = eng.eval_logits_batch(&gpu, &prefix, &suf_refs)?;

        let mut seq_ms = Vec::with_capacity(reps);
        let mut bat_ms = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            for s in &suf_refs {
                let mut full = prefix.clone();
                full.extend_from_slice(s);
                let _ = eng.eval_logits(&gpu, &full)?;
            }
            seq_ms.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = std::time::Instant::now();
            let _ = eng.eval_logits_batch(&gpu, &prefix, &suf_refs)?;
            bat_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        let sm = median_ms(seq_ms);
        let bm = median_ms(bat_ms);
        println!("[Synth FlintGpu] warm ctx={prefix_len} Q={q_count} suf={suf_len}: seq={sm:.2}ms bat={bm:.2}ms ({:.2}x)", sm / bm);
    }

    Ok(())
}

/// `Dory2Gpu` on the toy Dory 2.0 checkpoint: the engine's batch path is
/// sequential (prime the prefix, then restore its anchor and prefill each
/// suffix), so it is held to the same partition as a primed `eval_logits`.
/// A cold `eval_logits(prefix ++ s)` prefills in one batch instead, which on
/// the toy moves logits by up to about 5e-3 through f16 rounding alone; that
/// comparison is bounded at 1e-2 with argmax required to agree, and the cold
/// run with the batch's own partition at 1e-5.
#[cfg(target_os = "macos")]
#[test]
fn dory2_eval_logits_batch_parity_order_and_interleave() -> Result<()> {
    use model::dory2::{write_toy_dory2_gguf, Dory2KvMode, Dory2ToyOpts};
    use model::dory2_gpu::{Dory2Gpu, Dory2Opts};
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    if !gpu.coopmat.supported {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("dory2-batch.gguf");
    write_toy_dory2_gguf(&gp, &Dory2ToyOpts { seed: 7, logit_bias: None })?;
    let g = Gguf::open(&gp)?;
    sidecar::build(&g, &gp.with_extension("qsc"), 16384)?;
    let sc = Sidecar::open(&gp.with_extension("qsc"))?;
    let ctx = 96usize;
    // Chunk 8: the prefix and the longer suffixes take several batches.
    let opts = Dory2Opts { ctx, loops: 2, max_loops: 4, kv_mode: Dory2KvMode::PerLoop, chunk: 8 };
    let new = || Dory2Gpu::new(&gpu, &g, &sc, opts);

    // Ids 0-17 are control and marker tokens.
    let tok = |i: usize, salt: usize| (18 + (i * 7 + salt * 13) % 260) as u32;
    // 22 is not a multiple of the chunk, so a cold one-split prefill of
    // `prefix ++ s` cuts at 8, 16, 24 where the batch path cuts at 8, 16, 22.
    let prefix: Vec<u32> = (0..22).map(|i| tok(i, 1)).collect();
    let s0: Vec<u32> = (0..9).map(|i| tok(i, 2)).collect();
    let s1: Vec<u32> = (0..12).map(|i| tok(i, 3)).collect();
    let s2: Vec<u32> = (0..3).map(|i| tok(i, 4)).collect();
    let s3: Vec<u32> = vec![tok(0, 5)];
    let s4: Vec<u32> = (0..8).map(|i| tok(i, 6)).collect();
    let suffixes: [&[u32]; 5] = [&s0, &s1, &s2, &s3, &s4];
    let rev_suffixes: [&[u32]; 5] = [&s4, &s3, &s2, &s1, &s0];
    let full = |s: &[u32]| [prefix.as_slice(), s].concat();
    let p = prefix.len();
    let q = suffixes.len();

    let mut eng = new()?;
    // Cold sequential references, one batch split as the cold path takes it
    // and one with the batch's own split at the prefix.
    let mut cold = Vec::new();
    let mut cold_split = Vec::new();
    for &s in &suffixes {
        cold.push(new()?.eval_logits(&gpu, &full(s))?.0);
        cold_split.push(new()?.prefill_partitioned(&gpu, &full(s), &[p])?);
    }

    // Primed sequential reference: eval_logits restores the prefix anchor.
    assert_eq!(eng.prime_prefix(&gpu, &prefix, true)?, p);
    let mut seq = Vec::new();
    for &s in &suffixes {
        let (l, hit) = eng.eval_logits(&gpu, &full(s))?;
        assert_eq!(hit, p, "Dory2 primed eval_logits did not reuse the prefix");
        seq.push(l);
    }

    // 1. Sequential parity; 2. order invariance.
    let (bat_fwd, hit_fwd) = eng.eval_logits_batch(&gpu, &prefix, &suffixes)?;
    assert_eq!(hit_fwd, q * p);
    let (bat_rev, hit_rev) = eng.eval_logits_batch(&gpu, &prefix, &rev_suffixes)?;
    assert_eq!(hit_rev, q * p);
    for (i, suf) in suffixes.iter().enumerate() {
        let d_seq = max_abs_diff(&seq[i], &bat_fwd[i]);
        let d_split = max_abs_diff(&cold_split[i], &bat_fwd[i]);
        let d_cold = max_abs_diff(&cold[i], &bat_fwd[i]);
        let d_ord = max_abs_diff(&bat_fwd[i], &bat_rev[q - 1 - i]);
        println!("Dory2 suf[{i}] len {}: vs primed seq {d_seq:.3e}, vs cold same split {d_split:.3e}, vs cold one split {d_cold:.3e}, order {d_ord:.3e}", suf.len());
        assert!(d_seq < 1e-3, "Dory2 suf[{i}] (len={}) seq diff={d_seq}", suf.len());
        assert!(d_split < 1e-5, "Dory2 suf[{i}] (len={}) cold same-split diff={d_split}", suf.len());
        assert!(d_cold < 1e-2, "Dory2 suf[{i}] (len={}) cold diff={d_cold}", suf.len());
        assert_eq!(argmax(&cold[i]), argmax(&bat_fwd[i]), "Dory2 suf[{i}] argmax differs from cold");
        assert_eq!(d_ord, 0.0, "Dory2 suf[{i}] order diff={d_ord}");
    }

    // 3. Prefix immutability: a repeated suffix gives the same logits
    // wherever it sits, and the prefix anchor is still whole afterwards.
    let (rep, _) = eng.eval_logits_batch(&gpu, &prefix, &[&s1, &s0, &s4, &s1])?;
    assert_eq!(max_abs_diff(&rep[0], &rep[3]), 0.0, "Dory2 repeated suffix differs");
    assert!(max_abs_diff(&rep[0], &bat_fwd[1]) < 1e-5, "Dory2 suffix differs across calls");
    let (post, post_hit) = eng.eval_logits(&gpu, &full(&s0))?;
    assert_eq!(post_hit, p);
    assert!(max_abs_diff(&post, &bat_fwd[0]) < 1e-5, "Dory2 eval_logits after batches differs");

    // 4. Edge cases.
    assert_eq!(eng.eval_logits_batch(&gpu, &prefix, &[])?, (Vec::new(), 0));
    let (one, one_hit) = eng.eval_logits_batch(&gpu, &prefix, &[&s3])?;
    assert_eq!(one_hit, p);
    assert!(max_abs_diff(&one[0], &seq[3]) < 1e-5, "Dory2 Q=1 differs");
    let err = eng.eval_logits_batch(&gpu, &prefix, &[&s0, &[]]).unwrap_err();
    assert!(err.to_string().contains("empty suffix in eval_logits_batch"), "{err}");
    assert!(eng.eval_logits_batch(&gpu, &vec![19u32; ctx - 4], &[&[20, 21, 22, 23, 24]]).is_err());
    assert_eq!(eng.reusable_prefix_len(&full(&s2)), p, "a rejected batch changed the lane");
    let (ep, ep_hit) = eng.eval_logits_batch(&gpu, &[], &[&s2, &s1])?;
    assert_eq!(ep_hit, 0);
    assert!(max_abs_diff(&ep[0], &new()?.eval_logits(&gpu, &s2)?.0) < 1e-5, "Dory2 empty-prefix batch differs");
    assert!(max_abs_diff(&ep[1], &new()?.eval_logits(&gpu, &s1)?.0) < 1e-5, "Dory2 empty-prefix batch differs");

    // 5. Chat interleave: generation sharing the prefix restores its anchor
    // and matches a cold run with the same split; one that breaks the prefix
    // runs cold and matches a fresh engine.
    let _ = eng.eval_logits_batch(&gpu, &prefix, &suffixes)?;
    let chat = full(&[tok(0, 7), tok(1, 7), tok(2, 7), tok(3, 7), tok(4, 7)]);
    let mut got = Vec::new();
    let (_, chat_hit) = eng.generate_stream(&gpu, &chat, 6, None, &mut |t| { got.push(t); true })?;
    assert_eq!(chat_hit, p);
    let mut r = new()?;
    let mut logits = r.prefill_partitioned(&gpu, &chat, &[p])?;
    let mut want = Vec::new();
    loop {
        let t = argmax(&logits) as u32;
        want.push(t);
        if t == 2 || t == 11 || want.len() == 6 {
            break;
        }
        logits = r.step(&gpu, t)?;
    }
    assert_eq!(got, want, "Dory2 post-batch chat drifted");
    let broken = [&prefix[..10], &s1[..]].concat();
    let mut got = Vec::new();
    let (_, broken_hit) = eng.generate_stream(&gpu, &broken, 6, None, &mut |t| { got.push(t); true })?;
    assert_eq!(broken_hit, 0);
    let mut want = Vec::new();
    new()?.generate_stream(&gpu, &broken, 6, None, &mut |t| { want.push(t); true })?;
    assert_eq!(got, want, "Dory2 chat breaking the prefix differs from cold");
    Ok(())
}

/// MoE prefill uses other experts kernels than M=1 decode: a tile or threadgroup size its shader does not expect skips
/// rows without an error, and comparing prefill with prefill cannot show it.
#[test]
fn moe_prefill_matches_single_steps() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    if !gpu.coopmat.supported {
        return Ok(());
    }
    // Above 64 tokens Qwen3.5 leaves its 16-token tiles, above 512 it takes the 64-token ones.
    const LENS: [usize; 3] = [40, 100, 600];
    let check = |name: &str, len: usize, step: &[f32], prefill: &[f32]| {
        assert!(prefill.iter().all(|v| v.is_finite()), "{name} N={len}: non-finite prefill logits");
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x * y) as f64).sum::<f64>();
        let cos = dot(step, prefill) / (dot(step, step) * dot(prefill, prefill)).sqrt();
        eprintln!("{name} N={len}: prefill vs M=1 cosine {cos:.6}");
        assert!(cos > 0.999, "{name} N={len}: prefill logits diverge from M=1 (cosine {cos})");
    };
    let prompt = |vocab: usize| -> Vec<u32> { (0..600).map(|i| ((i * 19 + 7) % (vocab - 3) + 3) as u32).collect() };

    let (_tmp, g, sc, vocab) = build_synth_qwen35_moe(1024, 256, 6.0)?;
    let cfg = model::qwen35::Qwen35Config::from_gguf(&g)?;
    let mut eng = model::qwen35_gpu::Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 1024, 1, false)?;
    let mut want = Vec::new();
    for (i, &t) in prompt(vocab).iter().enumerate() {
        want.push(eng.step_logits(&gpu, t, i as u32)?.1);
    }
    for len in LENS {
        eng.reset_state(&gpu)?;
        check("Qwen3.5 MoE", len, &want[len - 1], &eng.eval_logits(&gpu, &prompt(vocab)[..len])?.0);
    }

    let (_tmp, g, sc, vocab) = build_synth_flint(1024)?;
    let cfg = model::flint::FlintConfig::from_gguf(&g)?;
    let mut eng = model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, 1024)?;
    let mut want = Vec::new();
    for (i, &t) in prompt(vocab).iter().enumerate() {
        want.push(eng.step_logits(&gpu, t, i as u32)?.1);
    }
    for len in LENS {
        eng.reset_state();
        check("Flint", len, &want[len - 1], &eng.eval_logits(&gpu, &prompt(vocab)[..len])?.0);
    }
    Ok(())
}

/// The same with the shaders macOS 15 compiles. The device reads these switches once, at creation, hence the process.
#[cfg(target_os = "macos")]
#[test]
fn moe_prefill_matches_single_steps_as_on_macos_15() {
    common::rerun_as_macos_15("moe_prefill_matches_single_steps");
}

#[test]
fn dory2_and_flint_kv_snapshot_round_trip() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    if !gpu.coopmat.supported {
        return Ok(());
    }

    // --- 1. Dory2Gpu (saves at loops=3, restores into a fresh default-loops=2 engine!) ---
    {
        use model::dory2::{write_toy_dory2_gguf, Dory2KvMode, Dory2ToyOpts};
        use model::dory2_gpu::{Dory2Gpu, Dory2Opts};
        let tmp = tempfile::tempdir()?;
        let gp = tmp.path().join("dory2-kvsnap.gguf");
        let snap = tmp.path().join("dory2.kv");
        write_toy_dory2_gguf(&gp, &Dory2ToyOpts { seed: 11, logit_bias: None })?;
        let g = Gguf::open(&gp)?;
        sidecar::build(&g, &gp.with_extension("qsc"), 16384)?;
        let sc = Sidecar::open(&gp.with_extension("qsc"))?;
        let opts = Dory2Opts { ctx: 96, loops: 2, max_loops: 4, kv_mode: Dory2KvMode::PerLoop, chunk: 8 };
        let p1: Vec<u32> = (0..24).map(|i| 18 + (i * 7) % 250).collect();
        let mut p2 = p1.clone();
        p2.extend_from_slice(&[29, 31, 37, 41, 43, 47]);

        let mut e1 = Dory2Gpu::new(&gpu, &g, &sc, opts)?;
        e1.set_kv_snapshot(Some(snap.clone()), &gp);
        e1.set_loops(&gpu, 3)?;
        let _ = e1.eval_logits(&gpu, &p1)?;
        assert!(e1.save_kv_snapshot(&gpu)?);
        let (in_mem, hit1) = e1.eval_logits(&gpu, &p2)?;
        assert_eq!(hit1, p1.len());
        drop(e1);

        let mut e2 = Dory2Gpu::new(&gpu, &g, &sc, opts)?;
        e2.set_kv_snapshot(Some(snap.clone()), &gp);
        assert!(e2.restore_kv_snapshot(&gpu)?);
        assert_eq!(e2.loops(), 3);
        let (restored, hit2) = e2.eval_logits(&gpu, &p2)?;
        assert_eq!(hit2, p1.len());
        let max_diff = in_mem.iter().zip(&restored).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "Dory2 kv_snapshot max_diff={max_diff}");

        let mut bad = std::fs::read(&snap)?;
        bad[0] ^= 0xff;
        std::fs::write(&snap, &bad)?;
        let mut e3 = Dory2Gpu::new(&gpu, &g, &sc, opts)?;
        e3.set_kv_snapshot(Some(snap), &gp);
        assert!(!e3.restore_kv_snapshot(&gpu)?);
    }

    // --- 2. FlintGpu (SWA ring + Global KV + prefix slot round-trip) ---
    {
        let (tmp, g, sc, vocab) = build_synth_flint(1024)?;
        let snap = tmp.path().join("flint.kv");
        let cfg = model::flint::FlintConfig::from_gguf(&g)?;
        let p1: Vec<u32> = (0..36).map(|i| (i * 11 + 5) % vocab as u32).collect();
        let mut p2 = p1.clone();
        p2.extend_from_slice(&[7, 13, 19, 23, 29, 31]);

        let mut f1 = model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, 1024)?;
        f1.set_kv_snapshot(Some(snap.clone()), &g.path);
        let _ = f1.eval_logits(&gpu, &p1)?;
        assert!(f1.save_kv_snapshot(&gpu)?);
        let (in_mem, hit1) = f1.eval_logits(&gpu, &p2)?;
        assert_eq!(hit1, p1.len());
        drop(f1);

        let mut f2 = model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, 1024)?;
        f2.set_kv_snapshot(Some(snap.clone()), &g.path);
        assert!(f2.restore_kv_snapshot(&gpu)?);
        let (restored, hit2) = f2.eval_logits(&gpu, &p2)?;
        assert_eq!(hit2, p1.len());
        let max_diff = in_mem.iter().zip(&restored).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "Flint kv_snapshot max_diff={max_diff}");

        let mut bad = std::fs::read(&snap)?;
        bad[0] ^= 0xff;
        std::fs::write(&snap, &bad)?;
        let mut f3 = model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, 1024)?;
        f3.set_kv_snapshot(Some(snap), &g.path);
        assert!(!f3.restore_kv_snapshot(&gpu)?);
    }

    Ok(())
}
