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
use model::nemotron_decision_gpu::{read_decision_output_rows, NemotronDecisionGpu};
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
    let n_layer = 2u32;
    let d = 256u64;
    let n_ff = 512u64;
    let n_head = 4u32;
    let n_kv = 2u32;
    let head_dim = 64u32;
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

    for (qi, &quant) in quants.iter().enumerate() {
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
                    cos > 0.9999 && mad < 5e-2,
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
    assert!(cos > 0.999 && mad < 5e-2, "real 8B Q8_0 parity exceeded threshold: cos={cos:.6} mad={mad:.6}");
    Ok(())
}
