#![cfg(feature = "vulkan")]

//! Multi-quant GPU-vs-CPU parity, attention segment layout, YaRN/Llama-4 scaling,
//! and batch order invariance tests for `Nemotron-3.5-Decision`.

use anyhow::Result;
use gguf::Gguf;
use half::{bf16, f16};
use model::nemotron_decision::{
    pack_decision_batch, DecisionAttnLayoutKind, DecisionSegment, NemotronDecisionConfig,
    NemotronDecisionCpu,
};
use model::nemotron_decision_gpu::{
    estimate_workspace_bytes, read_decision_output_rows, workspace_growth_cap, NemotronDecisionGpu,
    WORKSPACE_CAP_B, WORKSPACE_CAP_SEGS,
};
use quant::Canonical;
use sidecar::Sidecar;
use std::path::Path;
use vk::Gpu;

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
fn put_kv_bool(v: &mut Vec<u8>, k: &str, val: bool) {
    put_str(v, k);
    put_u32(v, 7);
    v.push(u8::from(val));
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
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 24) as u8;
    }
    let scale_for = |base: f32, bi: usize| -> [u8; 2] {
        let v = base * (0.7 + ((bi % 5) as f32) * 0.15);
        f16::from_f32(v).to_bits().to_le_bytes()
    };
    for (bi, blk) in out.chunks_exact_mut(bb).enumerate() {
        match c {
            Canonical::Q8 => blk[0..2].copy_from_slice(&scale_for(0.002, bi)),
            Canonical::Q4K => {
                blk[0..2].copy_from_slice(&scale_for(0.001, bi));
                blk[2..4].copy_from_slice(&scale_for(0.004, bi));
            }
            Canonical::Q6K => blk[208..210].copy_from_slice(&scale_for(0.001, bi)),
            Canonical::Iq4Xs => blk[0..2].copy_from_slice(&scale_for(0.0005, bi)),
            Canonical::Nvfp4 => {
                for j in 0..4 {
                    blk[j] = 0x18u8 + ((bi + j) as u8 & 0x07u8);
                }
            }
            Canonical::F16 => {
                let v = (((bi * 11 + seed as usize) % 31) as f32 - 15.0) * 0.01;
                blk.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            Canonical::Bf16 => {
                let v = (((bi * 13 + seed as usize) % 31) as f32 - 15.0) * 0.01;
                blk.copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            _ => unreachable!("unused test quant {c:?}"),
        }
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(vals).to_vec()
}

fn gen_norm_weights(n: usize, seed: u64) -> Vec<u8> {
    let vals: Vec<f32> = (0..n)
        .map(|i| 0.8 + (((i * 7 + seed as usize) % 13) as f32) * 0.03)
        .collect();
    f32_bytes(&vals)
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

fn push_quant_weight(
    tensors: &mut Vec<TensorDef>,
    seed: &mut u64,
    quant: Canonical,
    q_id: u32,
    f32_id: u32,
    name: String,
    cols: u64,
    rows: u64,
) {
    *seed += 1;
    tensors.push(TensorDef {
        name: name.clone(),
        dims: vec![cols, rows],
        ty: q_id,
        bytes: synth_canon_bytes(quant, (cols * rows) as usize, *seed),
    });
    if quant == Canonical::Nvfp4 {
        let sname = name.replace(".weight", ".scale");
        let sc = 0.03 + ((*seed % 5) as f32) * 0.005;
        tensors.push(TensorDef {
            name: sname,
            dims: vec![1],
            ty: f32_id,
            bytes: f32_bytes(&[sc]),
        });
    }
}

fn build_synth_decision_gguf(path: &Path, quant: Canonical, attn_temp_scale: f32) -> Result<()> {
    build_synth_decision_gguf_with(path, quant, attn_temp_scale, 64)
}

/// As [`build_synth_decision_gguf`], with the attention head size chosen: 64, or 128, the head
/// size the Decision engine's accelerator path is written for.
fn build_synth_decision_gguf_with(path: &Path, quant: Canonical, attn_temp_scale: f32, head_dim: u32) -> Result<()> {
    let n_layer = 2u32;
    let d = 256u64;
    let n_ff = 512u64;
    let n_head = 4u32;
    let n_kv = 2u32;
    let vocab = 64u32;

    let mut kvs = Vec::new();
    let mut n_kv_pairs = 0u64;
    let mut add_kv = |f: &mut dyn FnMut(&mut Vec<u8>)| {
        f(&mut kvs);
        n_kv_pairs += 1;
    };
    add_kv(&mut |b| put_kv_str(b, "general.architecture", "mistral3"));
    add_kv(&mut |b| put_kv_str(b, "mistral3.decision.type", "nvidia-nemotron-decision"));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.block_count", n_layer));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.embedding_length", d as u32));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.feed_forward_length", n_ff as u32));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.attention.head_count", n_head));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.attention.head_count_kv", n_kv));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.attention.key_length", head_dim));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.attention.value_length", head_dim));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.vocab_size", vocab));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.context_length", 131_072));
    add_kv(&mut |b| put_kv_f32(b, "mistral3.attention.layer_norm_rms_epsilon", 1e-5));
    add_kv(&mut |b| put_kv_bool(b, "mistral3.attention.causal", false));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.rope.dimension_count", head_dim));
    add_kv(&mut |b| put_kv_f32(b, "mistral3.rope.freq_base", 5_000_000.0));
    add_kv(&mut |b| put_kv_str(b, "mistral3.rope.scaling.type", "yarn"));
    add_kv(&mut |b| put_kv_f32(b, "mistral3.rope.scaling.factor", 16.0));
    add_kv(&mut |b| put_kv_u32(b, "mistral3.rope.scaling.original_context_length", 16_384));
    add_kv(&mut |b| put_kv_f32(b, "mistral3.rope.scaling.yarn_beta_fast", 32.0));
    add_kv(&mut |b| put_kv_f32(b, "mistral3.rope.scaling.yarn_beta_slow", 1.0));
    add_kv(&mut |b| put_kv_f32(b, "mistral3.rope.scaling.yarn_log_multiplier", 1.0));
    add_kv(&mut |b| put_kv_f32(b, "mistral3.attention.temperature_scale", attn_temp_scale));

    let f32_id = ggml_type_id(Canonical::F32);
    let q_id = ggml_type_id(quant);
    let f16_id = ggml_type_id(Canonical::F16);
    let mut tensors = Vec::new();
    let mut seed = 100u64;

    tensors.push(TensorDef {
        name: "token_embd.weight".into(),
        dims: vec![d, vocab as u64],
        ty: f16_id,
        bytes: synth_canon_bytes(Canonical::F16, d as usize * vocab as usize, seed),
    });
    seed += 1;
    tensors.push(TensorDef {
        name: "output_norm.weight".into(),
        dims: vec![d],
        ty: f32_id,
        bytes: gen_norm_weights(d as usize, seed),
    });
    seed += 1;
    tensors.push(TensorDef {
        name: "output.weight".into(),
        dims: vec![d, vocab as u64],
        ty: f16_id,
        bytes: synth_canon_bytes(Canonical::F16, d as usize * vocab as usize, seed),
    });

    let kv_dim = (n_kv * head_dim) as u64;
    let q_dim = (n_head * head_dim) as u64;

    for il in 0..n_layer {
        seed += 1;
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_norm.weight"),
            dims: vec![d],
            ty: f32_id,
            bytes: gen_norm_weights(d as usize, seed),
        });
        seed += 1;
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_norm.weight"),
            dims: vec![d],
            ty: f32_id,
            bytes: gen_norm_weights(d as usize, seed),
        });
        push_quant_weight(&mut tensors, &mut seed, quant, q_id, f32_id, format!("blk.{il}.attn_q.weight"), d, q_dim);
        push_quant_weight(&mut tensors, &mut seed, quant, q_id, f32_id, format!("blk.{il}.attn_k.weight"), d, kv_dim);
        push_quant_weight(&mut tensors, &mut seed, quant, q_id, f32_id, format!("blk.{il}.attn_v.weight"), d, kv_dim);
        push_quant_weight(&mut tensors, &mut seed, quant, q_id, f32_id, format!("blk.{il}.attn_output.weight"), q_dim, d);
        push_quant_weight(&mut tensors, &mut seed, quant, q_id, f32_id, format!("blk.{il}.ffn_gate.weight"), d, n_ff);
        push_quant_weight(&mut tensors, &mut seed, quant, q_id, f32_id, format!("blk.{il}.ffn_up.weight"), d, n_ff);
        push_quant_weight(&mut tensors, &mut seed, quant, q_id, f32_id, format!("blk.{il}.ffn_down.weight"), n_ff, d);
    }

    write_gguf(path, &kvs, n_kv_pairs, &tensors)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn hardware_gpu() -> Option<Gpu> {
    let g = Gpu::new().ok()?;
    if g.subgroup.2 < 32 {
        return None;
    }
    Some(g)
}

/// Int8 cooperative-matrix dense-GEMM path (`gemm_kq_xmx` on Xe / `gemm_kq_wmma` on RDNA,
/// per-32-block Q8 activations).
fn decider_int8_active(gpu: &Gpu) -> bool {
    (gpu.coop_mat_i8_xmx || gpu.coop_mat_i8_rdna3)
        && !cfg!(target_os = "macos")
        && std::env::var("LUNATIC_DECIDER_INT8").map(|v| v != "0").unwrap_or(true)
}

/// RDNA per-128-block int8 fast path (`gemm_decider_i8_128`; also requires the heap budget).
fn decider_b256_active(gpu: &Gpu) -> bool {
    gpu.coop_mat_i8_rdna3
        && !cfg!(target_os = "macos")
        && std::env::var("LUNATIC_DECIDER_INT8").map(|v| v != "0").unwrap_or(true)
        && std::env::var("LUNATIC_DECIDER_B256").map(|v| v != "0").unwrap_or(true)
}

#[test]
fn nemotron_decision_multi_quant_and_layouts_gpu_vs_cpu() -> Result<()> {
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let quants = [
        Canonical::F16,
        Canonical::Bf16,
        Canonical::Q8,
        Canonical::Q4K,
        Canonical::Q6K,
        Canonical::Iq4Xs,
        Canonical::Nvfp4,
    ];

    let state: Vec<u32> = vec![1, 5, 11, 22, 33, 44, 55, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19];
    let q0: Vec<u32> = vec![20, 21, 23, 24, 25, 26, 27];
    let q1: Vec<u32> = vec![30, 31, 32, 34, 35];
    let q2: Vec<u32> = vec![40, 41, 42, 43, 45, 46];
    let suffixes: [&[u32]; 3] = [&q0, &q1, &q2];

    let int8_on = decider_int8_active(&gpu);
    for (qi, &quant) in quants.iter().enumerate() {
        // int8-activation cooperative-matrix GEMM applies to the affine per-32-block formats; its
        // ~1e-2 activation-quantization noise needs a looser GPU-vs-CPU logit tolerance.
        let w8a8 = int8_on
            && matches!(quant, Canonical::Q8 | Canonical::Q4K | Canonical::Q6K | Canonical::Iq4Xs);
        let b256 = decider_b256_active(&gpu)
            && matches!(quant, Canonical::Q8 | Canonical::Q4K | Canonical::Q6K | Canonical::Iq4Xs);
        let (min_cos, max_mad) = if b256 {
            (0.995, 0.8)
        } else if w8a8 {
            (0.9995, 0.15)
        } else {
            (0.9999, 5e-2)
        };
        let gguf_path = dir.path().join(format!("dec_{qi}.gguf"));
        build_synth_decision_gguf(&gguf_path, quant, 0.1)?;
        let g = Gguf::open(&gguf_path)?;
        let cfg = NemotronDecisionConfig::from_gguf(&g)?;
        let sp = gguf_path.with_extension("qsc");
        sidecar::build(&g, &sp, 4096)?;
        let sc = Sidecar::open(&sp)?;
        let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
        let cpu = NemotronDecisionCpu::new(cfg.clone());

        for layout in [
            DecisionAttnLayoutKind::StateSeesOwnQuestion,
            DecisionAttnLayoutKind::StateSeesNoQuestions,
            DecisionAttnLayoutKind::StateSeesAllQuestions,
        ] {
            let (ids, pos, segs, ros) = pack_decision_batch(layout, &state, &suffixes);
            let gpu_logits = engine.eval_readout_full_logits(&gpu, &g, &ids, &pos, &segs, &ros)?;
            let cpu_logits = cpu.eval_readouts(&g, &ids, &pos, &segs, &ros, None)?;
            assert_eq!(gpu_logits.len(), cpu_logits.len());
            for (r, (gl, cl)) in gpu_logits.iter().zip(cpu_logits.iter()).enumerate() {
                let cos = cosine(gl, cl);
                let mad = max_abs_diff(gl, cl);
                assert!(
                    cos > min_cos && mad < max_mad,
                    "quant={quant:?} layout={layout:?} row={r}: cos={cos:.6}, max_abs_diff={mad:.6}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn nemotron_decision_long_pos_yarn_and_llama4_scaling_parity() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path_scaled = dir.path().join("scaled.gguf");
    let path_unscaled = dir.path().join("unscaled.gguf");
    build_synth_decision_gguf(&path_scaled, Canonical::F16, 0.1)?;
    build_synth_decision_gguf(&path_unscaled, Canonical::F16, 0.0)?;

    let g_s = Gguf::open(&path_scaled)?;
    let cfg_s = NemotronDecisionConfig::from_gguf(&g_s)?;
    let cpu_s = NemotronDecisionCpu::new(cfg_s.clone());

    let g_u = Gguf::open(&path_unscaled)?;
    let cfg_u = NemotronDecisionConfig::from_gguf(&g_u)?;
    let cpu_u = NemotronDecisionCpu::new(cfg_u.clone());

    let ids = vec![2u32, 7, 13, 19, 29, 37, 41, 53];
    // Positions straddling orig_max_pos = 16384 to verify bucketed Llama-4 q-scaling + YaRN.
    let pos = vec![0u32, 100, 16383, 16384, 24000, 32768, 49152, 65535];
    let segs = vec![DecisionSegment::new(0, 8, 0, 8, 0, 0)];
    let ros = vec![7u32];

    let cpu_out_s = cpu_s.eval_readouts(&g_s, &ids, &pos, &segs, &ros, None)?;
    let cpu_out_u = cpu_u.eval_readouts(&g_u, &ids, &pos, &segs, &ros, None)?;
    assert!(
        max_abs_diff(&cpu_out_s[0], &cpu_out_u[0]) > 1e-4,
        "Llama-4 temperature scaling should measurably alter logits past pos 16384"
    );

    if let Some(gpu) = hardware_gpu() {
        let sp = path_scaled.with_extension("qsc");
        sidecar::build(&g_s, &sp, 4096)?;
        let sc = Sidecar::open(&sp)?;
        let mut engine = NemotronDecisionGpu::new(&g_s, &cfg_s, &sc, &gpu)?;
        let gpu_out = engine.eval_readout_full_logits(&gpu, &g_s, &ids, &pos, &segs, &ros)?;
    let cos = cosine(&gpu_out[0], &cpu_out_s[0]);
    let mad = max_abs_diff(&gpu_out[0], &cpu_out_s[0]);
    eprintln!("long_pos cos={cos:.6} mad={mad:.6} gpu0={:?} cpu0={:?}", &gpu_out[0][..8], &cpu_out_s[0][..8]);
    assert!(cos > 0.9999 && mad < 5e-3, "long-pos parity failed: cos={cos:.6}, mad={mad:.6}");
    }
    Ok(())
}

#[test]
fn nemotron_decision_question_order_invariance_and_ws_growth() -> Result<()> {
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("inv.gguf");
    build_synth_decision_gguf(&path, Canonical::Q8, 0.1)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;

    // Long enough state (> 256 tokens when replicated across 3 questions) to also exercise workspace growth!
    let state: Vec<u32> = (0..120).map(|i| (i % 60) as u32 + 1).collect();
    let qa: Vec<u32> = vec![10, 11, 12, 13, 14];
    let qb: Vec<u32> = vec![20, 21, 22, 23, 24, 25];
    let qc: Vec<u32> = vec![30, 31, 32, 33];

    for layout in [
        DecisionAttnLayoutKind::StateSeesOwnQuestion,
        DecisionAttnLayoutKind::StateSeesNoQuestions,
    ] {
        let (i1, p1, s1, r1) = pack_decision_batch(layout, &state, &[&qa, &qb, &qc]);
        let out1 = engine.eval_readout_full_logits(&gpu, &g, &i1, &p1, &s1, &r1)?;

        let (i2, p2, s2, r2) = pack_decision_batch(layout, &state, &[&qc, &qa, &qb]);
        let out2 = engine.eval_readout_full_logits(&gpu, &g, &i2, &p2, &s2, &r2)?;

        let d_qa = max_abs_diff(&out1[0], &out2[1]);
        let d_qb = max_abs_diff(&out1[1], &out2[2]);
        let d_qc = max_abs_diff(&out1[2], &out2[0]);
        eprintln!("invariance {layout:?}: d_qa={d_qa:.6} d_qb={d_qb:.6} d_qc={d_qc:.6} out1_qa={:?} out2_qa={:?}", &out1[0][..6], &out2[1][..6]);
        assert!(d_qa < 1e-3, "qA invariance failed on {layout:?}");
        assert!(d_qb < 1e-3, "qB invariance failed on {layout:?}");
        assert!(d_qc < 1e-3, "qC invariance failed on {layout:?}");
    }
    Ok(())
}

#[test]
fn nemotron_decision_single_vs_batched_exact_invariance() -> Result<()> {
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("bat_inv.gguf");
    build_synth_decision_gguf(&path, Canonical::Q8, 0.1)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;

    // Short state (Q=1 has n_tok <= 64) vs Q=3 (n_tok > 256) to prove tile-shape lock across n_tok.
    let state: Vec<u32> = (0..45).map(|i| (i % 50) as u32 + 1).collect();
    let qa: Vec<u32> = vec![10, 11, 12, 13, 14];
    let qb: Vec<u32> = (0..90).map(|i| (i % 40) as u32 + 2).collect();
    let qc: Vec<u32> = (0..90).map(|i| (i % 40) as u32 + 3).collect();

    let (is1, ps1, ss1, rs1) = pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &state, &[&qa]);
    assert!(is1.len() <= 64);
    let single = engine.eval_readout_full_logits(&gpu, &g, &is1, &ps1, &ss1, &rs1)?;

    let (is3, ps3, ss3, rs3) = pack_decision_batch(
        DecisionAttnLayoutKind::StateSeesOwnQuestion,
        &state,
        &[&qa, &qb, &qc],
    );
    assert!(is3.len() > 256);
    let batched = engine.eval_readout_full_logits(&gpu, &g, &is3, &ps3, &ss3, &rs3)?;

    let diff = max_abs_diff(&single[0], &batched[0]);
    eprintln!("Q=1 (n_tok={}) vs Q=3 (n_tok={}) max_abs_diff={diff:.7}", is1.len(), is3.len());
    assert!(diff <= 1e-6, "Q=1 vs Q=3 should match to float epsilon, got {diff}");
    Ok(())
}


#[test]
#[cfg(target_os = "macos")]
fn nemotron_decision_shared_state_cache_is_bit_identical_and_evicts() -> Result<()> {
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("cache.gguf");
    build_synth_decision_gguf(&path, Canonical::Q8, 0.1)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    let state: Vec<u32> = (0..36).map(|i| (i % 20) as u32 + 1).collect();
    let qa: Vec<u32> = (0..4).map(|i| 30 + i as u32).collect();
    let qb: Vec<u32> = (0..6).map(|i| 40 + i as u32).collect();
    let bits_eq = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
    };

    let (ids, pos, segs, ros) =
        pack_decision_batch(DecisionAttnLayoutKind::StateSeesNoQuestions, &state, &[&qa, &qb]);
    engine.set_state_cache_enabled(false);
    let fresh = engine.eval_readout_hidden(&gpu, &ids, &pos, &segs, &ros)?;
    engine.set_state_cache_enabled(true);
    let first = engine.eval_readout_hidden(&gpu, &ids, &pos, &segs, &ros)?;
    let second = engine.eval_readout_hidden(&gpu, &ids, &pos, &segs, &ros)?;
    assert!(bits_eq(&fresh, &first), "cache build output differs from fresh shared pass");
    assert!(bits_eq(&fresh, &second), "cache hit output differs from fresh shared pass");
    assert_eq!(engine.state_cache_stats(), (1, 1));

    // Same state with a different question set must hit and stay bit-identical.
    let (ids2, pos2, segs2, ros2) =
        pack_decision_batch(DecisionAttnLayoutKind::StateSeesNoQuestions, &state, &[&qb]);
    let q_other = engine.eval_readout_hidden(&gpu, &ids2, &pos2, &segs2, &ros2)?;
    assert_eq!(engine.state_cache_stats(), (2, 1));

    // Identical state tokens with different state positions must miss and match a fresh pass.
    let mut pos_shift = pos2.clone();
    for p in &mut pos_shift[..state.len()] {
        *p += 1000;
    }
    let q_shift = engine.eval_readout_hidden(&gpu, &ids2, &pos_shift, &segs2, &ros2)?;
    assert_eq!(engine.state_cache_stats(), (2, 2));
    engine.set_state_cache_enabled(false);
    let fresh2 = engine.eval_readout_hidden(&gpu, &ids2, &pos2, &segs2, &ros2)?;
    let fresh_shift = engine.eval_readout_hidden(&gpu, &ids2, &pos_shift, &segs2, &ros2)?;
    assert!(bits_eq(&fresh2, &q_other), "different-question cache hit differs from fresh");
    assert!(bits_eq(&fresh_shift, &q_shift), "position-mismatched cache miss differs from fresh");

    // Default layout must never use the cache and must evict an existing shared entry.
    engine.set_state_cache_enabled(true);
    let (ids_d, pos_d, segs_d, ros_d) =
        pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &state, &[&qb]);
    let _ = engine.eval_readout_hidden(&gpu, &ids_d, &pos_d, &segs_d, &ros_d)?;
    assert_eq!(engine.state_cache_stats(), (2, 2));
    let state2: Vec<u32> = (0..36).map(|i| (i % 23) as u32 + 2).collect();
    let (ids3, pos3, segs3, ros3) =
        pack_decision_batch(DecisionAttnLayoutKind::StateSeesNoQuestions, &state2, &[&qb]);
    let _ = engine.eval_readout_hidden(&gpu, &ids3, &pos3, &segs3, &ros3)?;
    assert_eq!(engine.state_cache_stats(), (2, 3));
    Ok(())
}

#[test]
#[cfg(target_os = "macos")]
fn nemotron_decision_shared_state_cache_tiled_paths_are_bit_identical() -> Result<()> {
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("cache_tiled.gguf");
    build_synth_decision_gguf(&path, Canonical::Q8, 0.1)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    // >2048 tokens force tiled capture and combined-KV suffix workspaces on macOS.
    let state: Vec<u32> = (0..2200).map(|i| (i % 19) as u32 + 1).collect();
    let qa: Vec<u32> = (0..1100).map(|i| 5 + (i % 17) as u32).collect();
    let qb: Vec<u32> = (0..1300).map(|i| 25 + (i % 23) as u32).collect();
    let (ids, pos, segs, ros) =
        pack_decision_batch(DecisionAttnLayoutKind::StateSeesNoQuestions, &state, &[&qa, &qb]);
    let bits_eq = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    engine.set_state_cache_enabled(false);
    let fresh = engine.eval_readout_hidden(&gpu, &ids, &pos, &segs, &ros)?;
    engine.set_state_cache_enabled(true);
    let first = engine.eval_readout_hidden(&gpu, &ids, &pos, &segs, &ros)?;
    let hit = engine.eval_readout_hidden(&gpu, &ids, &pos, &segs, &ros)?;
    assert!(bits_eq(&fresh, &first), "tiled cache build differs from fresh");
    assert!(bits_eq(&fresh, &hit), "tiled cache hit differs from fresh");
    assert_eq!(engine.state_cache_stats(), (1, 1));
    Ok(())
}

/// The accelerator path of the attention (shader specialization 2, `LUNATIC_DEC_ATTN=1`) on a
/// request whose segments are short, adjacent and of unequal length on the same head: its
/// readout logits must agree with the tile path's within the order-of-sums difference. The
/// flag is inherited at startup in a child process, so no test changes the environment.
#[test]
fn nemotron_decision_accelerator_path_adjacent_short_segments_match_tile_path() -> Result<()> {
    const CHILD: &str = "LUNATIC_TEST_DEC_ATTN_FLAG_CHILD";
    let flag = std::env::var_os(CHILD);
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    // The accelerator path exists only on a device with the accelerators; elsewhere this
    // test would compare the tile path with itself.
    if !gpu.has_nax() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("adj_segs.gguf");
    build_synth_decision_gguf_with(&path, Canonical::Q8, 0.1, 128)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let wants_accel = flag.as_deref() == Some(std::ffi::OsStr::new("1"));
    if flag.is_some() {
        assert_eq!(
            kernels::nemotron_decision::attn_long_context(&gpu, cfg.head_dim),
            wants_accel,
            "the child did not get the attention path it was started for"
        );
    }
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;

    // A 16-token state with a 5-token and a 13-token question: two adjacent segments of
    // unequal length, neither a multiple of the 32-row tile.
    let state: Vec<u32> = (0..16).map(|i| (i % 50) as u32 + 1).collect();
    let qa: Vec<u32> = vec![10, 11, 12, 13, 14];
    let qb: Vec<u32> = (0..13).map(|i| (i % 40) as u32 + 2).collect();
    let (ids, pos, segs, ro) = pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &state, &[&qa, &qb]);
    assert!(ids.len() <= 64, "the packed request should stay short");
    let run = |engine: &mut NemotronDecisionGpu| -> Result<Vec<Vec<f32>>> {
        Ok(engine.eval_readout_full_logits(&gpu, &g, &ids, &pos, &segs, &ro)?.into_iter().map(|r| r.to_vec()).collect())
    };

    if flag.is_none() {
        let child = |on: bool| -> Result<Vec<Vec<f32>>> {
            let out = tempfile::NamedTempFile::new()?;
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "nemotron_decision_accelerator_path_adjacent_short_segments_match_tile_path"])
                .env("LUNATIC_DEC_ATTN", if on { "1" } else { "0" })
                // The length limit is fixed for the child, so an inherited lower limit cannot make
                // the "on" child take the tile path and the comparison pass vacuously.
                .env("LUNATIC_DEC_ATTN_MAX_TOKENS", "32768")
                .env(CHILD, if on { "1" } else { "0" })
                .env("LUNATIC_TEST_DEC_ATTN_OUT", out.path())
                .status()?;
            assert!(status.success(), "the child run with the path {} failed", if on { "on" } else { "off" });
            let bytes = std::fs::read(out.path())?;
            let words: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let per = words.len() / 2;
            assert!(per > 0 && words.len() == 2 * per, "the child wrote {} floats, not two equal readouts", words.len());
            Ok(vec![words[..per].to_vec(), words[per..].to_vec()])
        };
        let tile = child(false)?;
        let accel = child(true)?;
        assert_eq!(tile.len(), 2);
        assert!(tile.iter().all(|r| !r.is_empty()));
        let mut max_diff = 0.0f32;
        for (a, b) in tile.iter().zip(&accel) {
            max_diff = max_diff.max(max_abs_diff(a, b));
            assert!(cosine(a, b) > 0.999_9, "accelerator and tile readouts disagree: cosine {}", cosine(a, b));
        }
        eprintln!("adjacent short segments: accelerator against tile readout max_abs_diff={max_diff:.6}");
        assert!(max_diff <= 0.05, "accelerator against tile readout max_abs_diff={max_diff}");
        return Ok(());
    }

    let logits = run(&mut engine)?;
    let mut bytes = Vec::new();
    for row in &logits {
        for &v in row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some(out) = std::env::var_os("LUNATIC_TEST_DEC_ATTN_OUT") {
        std::fs::write(out, &bytes)?;
    }
    Ok(())
}

/// The 16-bit weight copies of the dense projections (`LUNATIC_DEC_F16`, PR 465) on a request
/// long enough to read them (at least `DECISION_F16_MIN_TOKENS` tokens): the readout logits must
/// be those of the quantized kernel, bit for bit, on the Q8 synthetic checkpoint (the decode
/// path of the dequantizing dispatch that the Q4_K_M measurements did not cover). The flag is
/// inherited at startup in a child process, so no test changes the environment.
#[test]
fn nemotron_decision_dense_copies_match_the_quantized_kernel_at_1024_tokens() -> Result<()> {
    const CHILD: &str = "LUNATIC_TEST_DEC_F16_FLAG_CHILD";
    let flag = std::env::var_os(CHILD);
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    if flag.is_none() && !cfg!(target_os = "macos") {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("f16_copies.gguf");
    build_synth_decision_gguf(&path, Canonical::Q8, 0.1)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;

    // 1,050 state tokens and a 5-token question: 1,055 packed rows, above the copy floor and
    // above the 1,024-row workspace cap at which the copy scratch is reserved.
    let state: Vec<u32> = (0..1050).map(|i| (i % 50) as u32 + 1).collect();
    let qa: Vec<u32> = vec![10, 11, 12, 13, 14];
    let (ids, pos, segs, ro) = pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &state, &[&qa]);
    assert!(ids.len() as u32 > model::nemotron_decision_gpu::DECISION_F16_MIN_TOKENS);

    let wants_copies = flag.as_deref() == Some(std::ffi::OsStr::new("1"));
    if flag.is_some() {
        assert_eq!(
            model::nemotron_decision_gpu::decision_f16_copies(&gpu),
            wants_copies,
            "the child did not get the copy setting it was started for"
        );
    }
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    let logits = engine.eval_readout_full_logits(&gpu, &g, &ids, &pos, &segs, &ro)?;
    let words: Vec<f32> = logits.iter().flat_map(|r| r.iter().copied()).collect();
    assert!(!words.is_empty() && words.iter().all(|v| v.is_finite()));

    let out_env = "LUNATIC_TEST_DEC_F16_OUT";
    if flag.is_none() {
        let child = |on: bool| -> Result<Vec<f32>> {
            let out = tempfile::NamedTempFile::new()?;
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "nemotron_decision_dense_copies_match_the_quantized_kernel_at_1024_tokens"])
                .env("LUNATIC_DEC_F16", if on { "1" } else { "0" })
                .env(CHILD, if on { "1" } else { "0" })
                .env(out_env, out.path())
                .status()?;
            assert!(status.success(), "the child run with copies {} failed", if on { "on" } else { "off" });
            let bytes = std::fs::read(out.path())?;
            Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let quantized = child(false)?;
        let copies = child(true)?;
        assert_eq!(quantized.len(), copies.len(), "the two children returned different readout sizes");
        assert!(!quantized.is_empty());
        let diff = max_abs_diff(&quantized, &copies);
        eprintln!("dense copies against the quantized kernel at {} rows: max_abs_diff={diff}", ids.len());
        assert!(diff == 0.0, "dense copies against the quantized kernel max_abs_diff={diff}");
        return Ok(());
    }
    if let Some(out) = std::env::var_os(out_env) {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(out, &bytes)?;
    }
    Ok(())
}

/// The 16-bit weight copies of the dense projections (`LUNATIC_DEC_F16`, PR 465) on the tiled
/// workspace (PR 460): a request of 2,049 rows, one full tile and a one-row tail. The full tile
/// reads the copies (its 1,024 rows are the floor) and the tail keeps the quantized pipes, and the
/// readout logits must be those of the all-quantized kernel bit for bit on the Q8 synthetic
/// checkpoint. The flag is inherited at startup in a child process, so no test changes the
/// environment.
#[test]
fn nemotron_decision_dense_copies_match_the_quantized_kernel_in_tiles() -> Result<()> {
    const CHILD: &str = "LUNATIC_TEST_DEC_F16_FLAG_CHILD";
    let flag = std::env::var_os(CHILD);
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    if flag.is_none() && !cfg!(target_os = "macos") {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("f16_copies.gguf");
    build_synth_decision_gguf(&path, Canonical::Q8, 0.1)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;

    // 2,044 state tokens and a 5-token question: 2,049 packed rows, which the workspace serves in
    // tiles of 1,024 rows plus a one-row tail; the tail keeps the quantized pipe.
    let state: Vec<u32> = (0..2044).map(|i| (i % 50) as u32 + 1).collect();
    let qa: Vec<u32> = vec![10, 11, 12, 13, 14];
    let (ids, pos, segs, ro) = pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &state, &[&qa]);
    assert!(ids.len() as u32 > model::nemotron_decision_gpu::DECISION_F16_MIN_TOKENS);

    let wants_copies = flag.as_deref() == Some(std::ffi::OsStr::new("1"));
    if flag.is_some() {
        assert_eq!(
            model::nemotron_decision_gpu::decision_f16_copies(&gpu),
            wants_copies,
            "the child did not get the copy setting it was started for"
        );
    }
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    let logits = engine.eval_readout_full_logits(&gpu, &g, &ids, &pos, &segs, &ro)?;
    let words: Vec<f32> = logits.iter().flat_map(|r| r.iter().copied()).collect();
    assert!(!words.is_empty() && words.iter().all(|v| v.is_finite()));

    let out_env = "LUNATIC_TEST_DEC_F16_OUT";
    if flag.is_none() {
        let child = |on: bool| -> Result<Vec<f32>> {
            let out = tempfile::NamedTempFile::new()?;
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "nemotron_decision_dense_copies_match_the_quantized_kernel_in_tiles"])
                .env("LUNATIC_DEC_F16", if on { "1" } else { "0" })
                .env(CHILD, if on { "1" } else { "0" })
                .env(out_env, out.path())
                .status()?;
            assert!(status.success(), "the child run with copies {} failed", if on { "on" } else { "off" });
            let bytes = std::fs::read(out.path())?;
            Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let quantized = child(false)?;
        let copies = child(true)?;
        assert_eq!(quantized.len(), copies.len(), "the two children returned different readout sizes");
        assert!(!quantized.is_empty());
        let diff = max_abs_diff(&quantized, &copies);
        eprintln!("dense copies against the quantized kernel at {} rows: max_abs_diff={diff}", ids.len());
        assert!(diff == 0.0, "dense copies against the quantized kernel max_abs_diff={diff}");
        return Ok(());
    }
    if let Some(out) = std::env::var_os(out_env) {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        std::fs::write(out, &bytes)?;
    }
    Ok(())
}

#[test]
fn nemotron_decision_workspace_estimate_matches_allocated_delta() -> Result<()> {
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("ws_estimate.gguf");
    build_synth_decision_gguf(&path, Canonical::Q8, 0.1)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;

    // `gpu.allocated` is cumulative: `release` frees the old buffers, then the growth build
    // allocates the new workspace, so the delta equals the new workspace's exact size.
    let before = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let ids: Vec<u32> = (0..301).map(|i| (i % 50) as u32 + 1).collect();
    let pos: Vec<u32> = (0..301).collect();
    let segs = vec![DecisionSegment::new(0, 301, 0, 301, 0, 0)];
    let ro = vec![300u32];
    let _ = engine.eval_readout_hidden(&gpu, &ids, &pos, &segs, &ro)?;
    let after = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let expected_cap = workspace_growth_cap(301, 256);
    assert_eq!(expected_cap, 512);
    let expected = estimate_workspace_bytes(&gpu, &cfg, expected_cap, WORKSPACE_CAP_SEGS, WORKSPACE_CAP_B);
    assert_eq!(after - before, expected, "workspace estimate must match gpu.allocated delta");
    Ok(())
}

#[test]
#[cfg(target_os = "macos")]
fn nemotron_decision_tiled_workspace_preserves_cross_tile_attention() -> Result<()> {
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tiled.gguf");
    build_synth_decision_gguf(&path, Canonical::Q8, 0.1)?;
    let g = Gguf::open(&path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 16_384)?;
    let sc = Sidecar::open(&sp)?;
    let mut engine = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    let layout = DecisionAttnLayoutKind::StateSeesOwnQuestion;
    let state: Vec<_> = (0..1022).map(|i| (i % 60) + 1).collect();
    let qa = [3, 5, 7, 11, 13];
    let qb = [4, 9, 16, 25, 1, 2];
    let mut eval = |suffixes: &[&[u32]]| {
        let (ids, mut pos, segs, readouts) = pack_decision_batch(layout, &state, suffixes);
        for p in &mut pos {
            *p += cfg.rope_orig_ctx.saturating_sub(850);
        }
        engine.eval_readout_full_logits(&gpu, &g, &ids, &pos, &segs, &readouts)
    };

    // Each segment crosses the 1,024-row tile inside a packed request,
    // but evaluating each question alone uses the flat workspace.
    let a = eval(&[&qa])?;
    let b = eval(&[&qb])?;
    let before = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let packed = eval(&[&qa, &qb])?;
    let after = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let cap = model::nemotron_decision_gpu::workspace_growth_cap(state.len() * 2 + qa.len() + qb.len(), 0);
    let expected = model::nemotron_decision_gpu::estimate_workspace_bytes(
        &gpu, &cfg, cap, model::nemotron_decision_gpu::WORKSPACE_CAP_SEGS, model::nemotron_decision_gpu::WORKSPACE_CAP_B,
    );
    assert_eq!(after - before, expected, "fit guard must count the actual tiled workspace");
    assert_eq!(packed[0], a[0]);
    assert_eq!(packed[1], b[0]);
    // Same graph shape, but changed token/position/segment contents on replay.
    let reversed = eval(&[&qb, &qa])?;
    assert_eq!(reversed[0], b[0]);
    assert_eq!(reversed[1], a[0]);
    assert_eq!(eval(&[&qa])?, a);
    Ok(())
}

#[test]
#[ignore = "requires real NVIDIA-Nemotron-3.5-Decision-8B-Q8_0.gguf weight file"]
fn nemotron_decision_real_8b_gpu_vs_cpu_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let Ok(model_path_str) = std::env::var("NEMOTRON_DECISION_GGUF") else {
        return Ok(());
    };
    let model_path = Path::new(&model_path_str);
    if !model_path.exists() {
        return Ok(());
    }
    let g = Gguf::open(model_path)?;
    let cfg = NemotronDecisionConfig::from_gguf(&g)?;
    let sp = model_path.with_extension("qsc");
    let align = if cfg!(target_os = "macos") { 16384 } else { 4096 };
    if !sp.exists() {
        sidecar::build(&g, &sp, align)?;
    }
    let sc = Sidecar::open(&sp)?;

    let mut gpu_eng = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
    let cpu = NemotronDecisionCpu::new(cfg.clone());

    // Short realistic sequence ending with <SPECIAL_100> readout token (id=100) and <SPECIAL_101> (id=101).
    let state_ids = [10u32, 111, 222, 333, 11, 10, 444, 555, 101];
    let suf_ids = [666u32, 777, 11, 10, 12, 13, 100];
    let (ids, pos, segs, ros) =
        pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &state_ids, &[&suf_ids]);

    // Candidate tokens: "A", "B", "C", "D" = 1065..=1068
    let cand_ids = [1065u32, 1066, 1067, 1068];
    let cand_w = read_decision_output_rows(&g, &cfg, &cand_ids)?;

    let gpu_logits =
        gpu_eng.eval_readout_candidate_logits(&gpu, &ids, &pos, &segs, &ros, &cand_w, cand_ids.len())?;
    let cpu_logits = cpu.eval_readouts(&g, &ids, &pos, &segs, &ros, Some(&[&cand_ids]))?;

    let gl = &gpu_logits[0];
    let cl = &cpu_logits[0];
    let cos = cosine(gl, cl);
    let mad = max_abs_diff(gl, cl);
    eprintln!("real 8B Q8_0 parity: gpu={gl:?} cpu={cl:?} cos={cos:.6} mad={mad:.6}");

    let g_arg = gl.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
    let c_arg = cl.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
    assert_eq!(g_arg, c_arg, "argmax mismatch between GPU and CPU on real 8B Q8_0");
    // The int8 activation path adds ~1e-2 logit noise vs the F32 oracle.
    let (min_cos, max_mad) = if decider_b256_active(&gpu) {
        (0.995, 0.8)
    } else if decider_int8_active(&gpu) {
        (0.9995, 0.15)
    } else {
        (0.999, 5e-2)
    };
    assert!(
        cos > min_cos && mad < max_mad,
        "real 8B Q8_0 parity exceeded threshold: cos={cos:.6} mad={mad:.6}"
    );
    Ok(())
}

#[test]
fn nemotron_decision_hf_bf16_and_nvfp4_fp8_import_rope_perm_and_gpu_parity() -> Result<()> {
    use half::bf16;
    use model::nemotron_decision_hf::{
        ensure_nemotron_decision_hf_cache, is_nemotron_decision_hf_dir,
        summarize_nemotron_decision_hf, NemotronDecisionQuant,
    };
    use serde_json::json;

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };

    fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }
    fn write_st(path: &Path, items: Vec<(String, &str, Vec<usize>, Vec<u8>)>) -> Result<()> {
        let mut hdr = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in items {
            let start = data.len();
            data.extend_from_slice(&bytes);
            hdr.insert(name, json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()] }));
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        let mut out = Vec::with_capacity(8 + hb.len() + data.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&data);
        std::fs::write(path, out)?;
        Ok(())
    }
    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        let bits: Vec<u16> = v.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
        bytemuck::cast_slice(&bits).to_vec()
    }
    fn fp8_e4m3_to_f32(b: u8) -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        if exp == 0 {
            sign * (mant as f32) / 512.0
        } else if exp == 15 && mant == 7 {
            0.0
        } else {
            sign * (1.0 + (mant as f32) * 0.125) * (2.0f32).powi(exp as i32 - 7)
        }
    }
    const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

    // Independent HF rotate_half F32 reference for 2-layer Ministral-3 bidirectional model
    let hf_eval = |emb: &[f32],
                   lm_head: &[f32],
                   out_norm: &[f32],
                   layers: &[(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)],
                   cfg: &NemotronDecisionConfig,
                   ids: &[u32],
                   pos: &[u32],
                   segs: &[DecisionSegment],
                   ros: &[u32]|
     -> Vec<Vec<f32>> {
        let e = cfg.n_embd as usize;
        let nh = cfg.n_head as usize;
        let nkv = cfg.n_kv as usize;
        let hd = cfg.head_dim as usize;
        let n_ff = cfg.n_ff as usize;
        let n_tok = ids.len();
        let (inv_f, af) = model::nemotron_decision::yarn_inv_freqs(cfg);
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ss + cfg.rms_eps).sqrt();
            x.iter().zip(w).map(|(&a, &b)| a * inv * b).collect()
        };
        let mm = |x: &[f32], w: &[f32], rows: usize, k: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; n_tok * rows];
            for t in 0..n_tok {
                for r in 0..rows {
                    let mut s = 0.0f64;
                    for j in 0..k {
                        s += x[t * k + j] as f64 * w[r * k + j] as f64;
                    }
                    out[t * rows + r] = s as f32;
                }
            }
            out
        };
        let rope_half = |buf: &mut [f32], n_h: usize| {
            let half = hd / 2;
            for (t, &p) in pos.iter().enumerate() {
                for h in 0..n_h {
                    let sl = &mut buf[(t * n_h + h) * hd..(t * n_h + h + 1) * hd];
                    for k in 0..half {
                        let ang = p as f32 * inv_f[k];
                        let c = ang.cos() * af;
                        let s = ang.sin() * af;
                        let x0 = sl[k];
                        let x1 = sl[half + k];
                        sl[k] = x0 * c - x1 * s;
                        sl[half + k] = x0 * s + x1 * c;
                    }
                }
            }
        };

        let mut h = Vec::with_capacity(n_tok * e);
        for &id in ids {
            h.extend_from_slice(&emb[id as usize * e..(id as usize + 1) * e]);
        }
        for (an, fnw, wq, wk, wv, wo, wg, wu, wd) in layers {
            let mut xn = vec![0.0f32; n_tok * e];
            for t in 0..n_tok {
                xn[t * e..(t + 1) * e].copy_from_slice(&rms(&h[t * e..(t + 1) * e], an));
            }
            let mut q = mm(&xn, wq, nh * hd, e);
            let mut k = mm(&xn, wk, nkv * hd, e);
            let v = mm(&xn, wv, nkv * hd, e);
            rope_half(&mut q, nh);
            rope_half(&mut k, nkv);
            for (t, &p) in pos.iter().enumerate() {
                let l4 = model::nemotron_decision::llama4_q_scale(p, cfg.attn_temp_scale, cfg.rope_orig_ctx);
                for x in &mut q[t * nh * hd..(t + 1) * nh * hd] {
                    *x *= l4;
                }
            }
            let gqa = nh / nkv;
            let sc = (hd as f32).sqrt().recip();
            let mut aout = vec![0.0f32; n_tok * nh * hd];
            for seg in segs {
                let spans = [(seg.k0_start as usize, seg.k0_end as usize), (seg.k1_start as usize, seg.k1_end as usize)];
                for qi in seg.q_start as usize..seg.q_end as usize {
                    for hi in 0..nh {
                        let kh = hi / gqa;
                        let qv = &q[(qi * nh + hi) * hd..(qi * nh + hi + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        let mut scores = Vec::new();
                        for &(ks, ke) in &spans {
                            for ki in ks..ke {
                                let kv = &k[(ki * nkv + kh) * hd..(ki * nkv + kh + 1) * hd];
                                let dot: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * sc;
                                mx = mx.max(dot);
                                scores.push((ki, dot));
                            }
                        }
                        let mut den = 0.0f32;
                        let mut acc = vec![0.0f32; hd];
                        for &(ki, s) in &scores {
                            let w = (s - mx).exp();
                            den += w;
                            let vv = &v[(ki * nkv + kh) * hd..(ki * nkv + kh + 1) * hd];
                            for j in 0..hd { acc[j] += w * vv[j]; }
                        }
                        for j in 0..hd { aout[(qi * nh + hi) * hd + j] = acc[j] / den; }
                    }
                }
            }
            let ao = mm(&aout, wo, e, nh * hd);
            for i in 0..n_tok * e { h[i] += ao[i]; }
            let mut x2 = vec![0.0f32; n_tok * e];
            for t in 0..n_tok {
                x2[t * e..(t + 1) * e].copy_from_slice(&rms(&h[t * e..(t + 1) * e], fnw));
            }
            let g1 = mm(&x2, wg, n_ff, e);
            let u1 = mm(&x2, wu, n_ff, e);
            let mid: Vec<f32> = g1.iter().zip(&u1).map(|(&a, &b)| (a / (1.0 + (-a).exp())) * b).collect();
            let dn = mm(&mid, wd, e, n_ff);
            for i in 0..n_tok * e { h[i] += dn[i]; }
        }
        let vocab = cfg.vocab_size as usize;
        ros.iter()
            .map(|&r| {
                let rn = rms(&h[r as usize * e..(r as usize + 1) * e], out_norm);
                (0..vocab)
                    .map(|vi| rn.iter().zip(&lm_head[vi * e..(vi + 1) * e]).map(|(a, b)| a * b).sum())
                    .collect()
            })
            .collect()
    };

    let e = 256usize;
    let n_ff = 512usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 128usize;
    let vocab = 64usize;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;

    let dir = tempfile::tempdir()?;
    let emb = det_f32(1, vocab * e, 0.25);
    let lm_head = det_f32(2, vocab * e, 0.2);
    let out_norm = vec![1.0f32; e];
    let state_ids = [1u32, 2, 3, 4, 5, 6];
    let suf0 = [7u32, 8, 9];
    let suf1 = [10u32, 11, 12, 13];
    let (ids, pos, segs, ros) =
        pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &state_ids, &[&suf0, &suf1]);

    // 1) Synthetic BF16 HF directory: Native (BF16), Q8_0, Q4_1 + cache hit
    let bf_dir = dir.path().join("nd_hf_bf16");
    std::fs::create_dir_all(&bf_dir)?;
    std::fs::write(
        bf_dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["NemotronForDecision"],
            "model_type": "ministral3",
            "is_causal": false,
            "hidden_size": e,
            "intermediate_size": n_ff,
            "num_hidden_layers": 2,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "rms_norm_eps": 1e-5,
            "vocab_size": vocab,
            "max_position_embeddings": 262144,
            "model_max_length": 131072,
            "mask_token_id": 10,
            "state_end_token_id": 11,
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 16.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "llama_4_scaling_beta": 0.1,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 16384,
                "rope_theta": 5000000.0
            }
        }))?,
    )?;
    std::fs::write(
        bf_dir.join("decision.json"),
        serde_json::to_string_pretty(&json!({
            "labels": { "choice": ["A", "B", "C", "D"], "score": ["A", "B", "C", "D"], "noul": ["A", "B"] },
            "temperature": { "choice": 1.25, "score": 0.9, "noul": 1.1 },
            "readout_token_id": 10,
            "state_end_token_id": 11
        }))?,
    )?;
    std::fs::write(bf_dir.join("tokenizer.json"), "{}")?;

    let mut bf_layers = Vec::new();
    let mut bf_items = vec![
        ("model.embed_tokens.weight".into(), "BF16", vec![vocab, e], bf16_bytes(&emb)),
        ("lm_head.weight".into(), "BF16", vec![vocab, e], bf16_bytes(&lm_head)),
        ("model.norm.weight".into(), "BF16", vec![e], bf16_bytes(&out_norm)),
    ];
    for il in 0..2usize {
        let s = 100 + il as u64 * 20;
        let an = vec![1.0f32; e];
        let fnw = vec![1.0f32; e];
        let wq = det_f32(s + 1, q_dim * e, 0.1);
        let wk = det_f32(s + 2, kv_dim * e, 0.1);
        let wv = det_f32(s + 3, kv_dim * e, 0.1);
        let wo = det_f32(s + 4, e * q_dim, 0.1);
        let wg = det_f32(s + 5, n_ff * e, 0.1);
        let wu = det_f32(s + 6, n_ff * e, 0.1);
        let wd = det_f32(s + 7, e * n_ff, 0.1);
        bf_items.push((format!("model.layers.{il}.input_layernorm.weight"), "BF16", vec![e], bf16_bytes(&an)));
        bf_items.push((format!("model.layers.{il}.post_attention_layernorm.weight"), "BF16", vec![e], bf16_bytes(&fnw)));
        bf_items.push((format!("model.layers.{il}.self_attn.q_proj.weight"), "BF16", vec![q_dim, e], bf16_bytes(&wq)));
        bf_items.push((format!("model.layers.{il}.self_attn.k_proj.weight"), "BF16", vec![kv_dim, e], bf16_bytes(&wk)));
        bf_items.push((format!("model.layers.{il}.self_attn.v_proj.weight"), "BF16", vec![kv_dim, e], bf16_bytes(&wv)));
        bf_items.push((format!("model.layers.{il}.self_attn.o_proj.weight"), "BF16", vec![e, q_dim], bf16_bytes(&wo)));
        bf_items.push((format!("model.layers.{il}.mlp.gate_proj.weight"), "BF16", vec![n_ff, e], bf16_bytes(&wg)));
        bf_items.push((format!("model.layers.{il}.mlp.up_proj.weight"), "BF16", vec![n_ff, e], bf16_bytes(&wu)));
        bf_items.push((format!("model.layers.{il}.mlp.down_proj.weight"), "BF16", vec![e, n_ff], bf16_bytes(&wd)));
        bf_layers.push((an, fnw, wq, wk, wv, wo, wg, wu, wd));
    }
    write_st(&bf_dir.join("model.safetensors"), bf_items)?;

    assert!(is_nemotron_decision_hf_dir(&bf_dir));
    let sum_bf = summarize_nemotron_decision_hf(&bf_dir)?;
    assert!(!sum_bf.is_nvfp4);
    assert_eq!(sum_bf.n_layer, 2);
    assert_eq!(sum_bf.ctx_len, 131_072);

    for qmode in [NemotronDecisionQuant::Native, NemotronDecisionQuant::Q8_0, NemotronDecisionQuant::Q4_1] {
        let cache = ensure_nemotron_decision_hf_cache(&bf_dir, qmode, 4096)?;
        let cache2 = ensure_nemotron_decision_hf_cache(&bf_dir, qmode, 4096)?;
        assert_eq!(cache.qsc_path, cache2.qsc_path);
        let g = Gguf::open(&cache.gguf_path)?;
        let cfg = NemotronDecisionConfig::from_gguf(&g)?;
        assert_eq!(cfg.labels, vec!["A", "B", "C", "D"]);
        assert!((cfg.temp_choice - 1.25).abs() < 1e-6);
        assert!((cfg.temp_score - 0.9).abs() < 1e-6);
        assert!((cfg.temp_noul - 1.1).abs() < 1e-6);
        assert_eq!(cfg.readout_token_id, 10);
        assert_eq!(cfg.state_end_token_id, Some(11));
        let sc = Sidecar::open(&cache.qsc_path)?;
        let mut eng = NemotronDecisionGpu::new(&g, &cfg, &sc, &gpu)?;
        let gpu_logits = eng.eval_readout_full_logits(&gpu, &g, &ids, &pos, &segs, &ros)?;
        let ref_logits = hf_eval(&emb, &lm_head, &out_norm, &bf_layers, &cfg, &ids, &pos, &segs, &ros);
        let min_cos = if qmode == NemotronDecisionQuant::Q4_1 { 0.95 } else { 0.9995 };
        for (gl, rl) in gpu_logits.iter().zip(ref_logits.iter()) {
            let c = cosine(gl, rl);
            assert!(c > min_cos, "HF BF16 quant={qmode:?} cos={c:.6} < {min_cos}");
        }
    }

    // 2) Synthetic mixed NVFP4 + per-tensor FP8 HF directory (matches NVIDIA-Nemotron-3.5-Decision-8B-NVFP4!)
    let nv_dir = dir.path().join("nd_hf_nvfp4");
    std::fs::create_dir_all(&nv_dir)?;
    let mut nv_cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(bf_dir.join("config.json"))?)?;
    nv_cfg["quantization_config"] = json!({"quant_method": "modelopt"});
    std::fs::write(nv_dir.join("config.json"), serde_json::to_string_pretty(&nv_cfg)?)?;
    std::fs::copy(bf_dir.join("decision.json"), nv_dir.join("decision.json"))?;
    std::fs::write(nv_dir.join("tokenizer.json"), "{}")?;

    let mut nv_items = vec![
        ("model.embed_tokens.weight".into(), "BF16", vec![vocab, e], bf16_bytes(&emb)),
        ("lm_head.weight".into(), "BF16", vec![vocab, e], bf16_bytes(&lm_head)),
        ("model.norm.weight".into(), "BF16", vec![e], bf16_bytes(&out_norm)),
    ];
    let mut nv_ref_layers = Vec::new();

    // Helper: make a deterministic FP8 tensor + scalar scale and return exact dequantized f32
    let make_fp8 = |items: &mut Vec<(String, &str, Vec<usize>, Vec<u8>)>, base: String, rows: usize, cols: usize, seed: u64| -> Vec<f32> {
        let mut s = seed ^ 0x517C_C1B7_2722_0A95;
        let sc = 0.08f32;
        let mut raw = vec![0u8; rows * cols];
        let mut f32v = vec![0.0f32; rows * cols];
        for i in 0..rows * cols {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sign = ((s >> 63) as u8) << 7;
            let exp = (((s >> 58) & 0x7) as u8) + 4; // 4..11 (finite small)
            let mant = ((s >> 55) & 0x7) as u8;
            let b = sign | (exp << 3) | mant;
            raw[i] = b;
            f32v[i] = fp8_e4m3_to_f32(b) * sc;
        }
        items.push((format!("{base}.weight"), "F8_E4M3", vec![rows, cols], raw));
        items.push((format!("{base}.weight_scale"), "F32", vec![], sc.to_le_bytes().to_vec()));
        f32v
    };
    // Helper: make a deterministic ModelOpt NVFP4 tensor (U8 + F8_E4M3 weight_scale + F32 weight_scale_2)
    let make_nvfp4 = |items: &mut Vec<(String, &str, Vec<usize>, Vec<u8>)>, base: String, rows: usize, cols: usize, seed: u64| -> Vec<f32> {
        let mut s = seed ^ 0xA5A5_1234_5678_9ABC;
        let s2 = 0.04f32;
        let mut w_u8 = vec![0u8; rows * (cols / 2)];
        let mut sc_u8 = vec![0u8; rows * (cols / 16)];
        let mut f32v = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..cols / 16 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let sb = ((((s >> 60) & 0x3) as u8) + 6) << 3 | (((s >> 57) & 0x7) as u8); // positive E4M3
                sc_u8[r * (cols / 16) + g] = sb;
                let gs = fp8_e4m3_to_f32(sb) * s2;
                for j in 0..8 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let lo = ((s >> 56) & 0x0F) as u8;
                    let hi = ((s >> 52) & 0x0F) as u8;
                    w_u8[r * (cols / 2) + g * 8 + j] = lo | (hi << 4);
                    f32v[r * cols + g * 16 + j * 2] = E2M1[lo as usize] * gs;
                    f32v[r * cols + g * 16 + j * 2 + 1] = E2M1[hi as usize] * gs;
                }
            }
        }
        items.push((format!("{base}.weight"), "U8", vec![rows, cols / 2], w_u8));
        items.push((format!("{base}.weight_scale"), "F8_E4M3", vec![rows, cols / 16], sc_u8));
        items.push((format!("{base}.weight_scale_2"), "F32", vec![], s2.to_le_bytes().to_vec()));
        f32v
    };

    // Layer 0: FP8 everywhere; Layer 1: NVFP4 everywhere (exercises RoPE perm on BOTH FP8 and NVFP4!)
    for il in 0..2usize {
        let an = vec![1.0f32; e];
        let fnw = vec![1.0f32; e];
        nv_items.push((format!("model.layers.{il}.input_layernorm.weight"), "BF16", vec![e], bf16_bytes(&an)));
        nv_items.push((format!("model.layers.{il}.post_attention_layernorm.weight"), "BF16", vec![e], bf16_bytes(&fnw)));
        let (wq, wk, wv, wo, wg, wu, wd) = if il == 0 {
            (
                make_fp8(&mut nv_items, format!("model.layers.{il}.self_attn.q_proj"), q_dim, e, 11),
                make_fp8(&mut nv_items, format!("model.layers.{il}.self_attn.k_proj"), kv_dim, e, 12),
                make_fp8(&mut nv_items, format!("model.layers.{il}.self_attn.v_proj"), kv_dim, e, 13),
                make_fp8(&mut nv_items, format!("model.layers.{il}.self_attn.o_proj"), e, q_dim, 14),
                make_fp8(&mut nv_items, format!("model.layers.{il}.mlp.gate_proj"), n_ff, e, 15),
                make_fp8(&mut nv_items, format!("model.layers.{il}.mlp.up_proj"), n_ff, e, 16),
                make_fp8(&mut nv_items, format!("model.layers.{il}.mlp.down_proj"), e, n_ff, 17),
            )
        } else {
            (
                make_nvfp4(&mut nv_items, format!("model.layers.{il}.self_attn.q_proj"), q_dim, e, 21),
                make_nvfp4(&mut nv_items, format!("model.layers.{il}.self_attn.k_proj"), kv_dim, e, 22),
                make_nvfp4(&mut nv_items, format!("model.layers.{il}.self_attn.v_proj"), kv_dim, e, 23),
                make_nvfp4(&mut nv_items, format!("model.layers.{il}.self_attn.o_proj"), e, q_dim, 24),
                make_nvfp4(&mut nv_items, format!("model.layers.{il}.mlp.gate_proj"), n_ff, e, 25),
                make_nvfp4(&mut nv_items, format!("model.layers.{il}.mlp.up_proj"), n_ff, e, 26),
                make_nvfp4(&mut nv_items, format!("model.layers.{il}.mlp.down_proj"), e, n_ff, 27),
            )
        };
        nv_ref_layers.push((an, fnw, wq, wk, wv, wo, wg, wu, wd));
    }
    write_st(&nv_dir.join("model.safetensors"), nv_items)?;

    assert!(is_nemotron_decision_hf_dir(&nv_dir));
    let sum_nv = summarize_nemotron_decision_hf(&nv_dir)?;
    assert!(sum_nv.is_nvfp4);
    assert!(sum_nv.native_trunk_bytes < sum_nv.bf16_trunk_bytes);

    let nv_cache = ensure_nemotron_decision_hf_cache(&nv_dir, NemotronDecisionQuant::Native, 4096)?;
    let g_nv = Gguf::open(&nv_cache.gguf_path)?;
    let cfg_nv = NemotronDecisionConfig::from_gguf(&g_nv)?;
    let sc_nv = Sidecar::open(&nv_cache.qsc_path)?;
    assert_eq!(sc_nv.tensor("blk.0.attn_q.weight").unwrap().canonical, Canonical::Q8);
    assert_eq!(sc_nv.tensor("blk.1.attn_q.weight").unwrap().canonical, Canonical::Nvfp4);
    let mut eng_nv = NemotronDecisionGpu::new(&g_nv, &cfg_nv, &sc_nv, &gpu)?;
    let gpu_nv = eng_nv.eval_readout_full_logits(&gpu, &g_nv, &ids, &pos, &segs, &ros)?;
    let ref_nv = hf_eval(&emb, &lm_head, &out_norm, &nv_ref_layers, &cfg_nv, &ids, &pos, &segs, &ros);
    for (gl, rl) in gpu_nv.iter().zip(ref_nv.iter()) {
        let c = cosine(gl, rl);
        assert!(c > 0.999, "HF NVFP4+FP8 native GPU vs HF rotate_half oracle cos={c:.6}");
    }
    Ok(())
}
