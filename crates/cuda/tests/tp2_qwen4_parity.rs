#![cfg(feature = "cuda")]
//! End-to-end synthetic `qwen4exp` (Qwen4) GGUF + shard-2 PLE test verifying:
//! 1. `TP=1 (HostPread) == TP=2 (HostPread) == TP=2 (VramSharded)` teacher-forced logits & argmax.
//! 2. Bit-exact `plain M=1 == MTP speculative (n_draft=1)` across CUDA Graph capture & replay + early sink stop.
//! 3. Multi-turn GPU `PrefixSlot` snapshot & restore parity vs cold prefill.

use anyhow::Result;
use cuda::qwen4::PleModePref;
use cuda::runtime::{init, Device};
use cuda::CudaEngine;
use half::f16;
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
fn put_kv_u64_arr(v: &mut Vec<u8>, k: &str, vals: &[u64]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 10);
    put_u64(v, vals.len() as u64);
    for &x in vals {
        put_u64(v, x);
    }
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

fn pack_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_h = f16::from_f32(amax / 127.0);
        let d = d_h.to_f32();
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_h.to_le_bytes());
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

/// Build a faithful miniature `qwen4exp` model:
/// - `n_embd = 64, hc = 4, low_rank = 32, vocab = 96`
/// - `3` trunk blocks (`blk.0` GDN, `blk.1` GDN + PLE, `blk.2` Sparse QSA) + `1` MTP block (`blk.3` Sparse QSA)
/// - GDN: `n_k_heads = 2, n_v_heads = 4, d_state = 128` (`key_dim = 256, val_dim = 512, conv_dim = 1024`)
/// - QSA: `n_head = 4, n_kv = 2, head_dim = 256, rope_dims = 64, idx_n_head = 4, idx_head_dim = 128, top_k = 16, kpool = 4`
/// - MoE: `16` experts, `top_k = 4`, `n_ff_exp = 64, n_ff_shexp = 64`
/// - PLE (layer 1): `ple_n_heads = 4, ple_head_dim = 32` (`ple_emb_dim = 128`), stored in sibling `-00002-of-00002.gguf`!
fn build_toy_qwen4(dir: &Path) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    build_toy_qwen4_parameterized(dir, false)
}

fn build_toy_qwen4_parameterized(dir: &Path, tp4_shapes: bool) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let n_embd = 64usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 256
    let lr = 32usize;
    let vocab = if tp4_shapes { 128usize } else { 96usize };
    let n_trunk = 3usize;
    let block_count = 4usize; // 3 trunk + 1 MTP
    let nk = if tp4_shapes { 4usize } else { 2usize };
    let nv = if tp4_shapes { 8usize } else { 4usize };
    let ds = 128usize;
    let key_dim = nk * ds;
    let val_dim = nv * ds;
    let conv_dim = 2 * key_dim + val_dim;
    let qkvz_dim = conv_dim + val_dim;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let idx_h = 4usize;
    let idx_hd = 128usize;
    let n_exp = 16usize;
    let top_k = 4usize;
    let n_ff = if tp4_shapes { 128usize } else { 64usize };
    let n_ff_sh = if tp4_shapes { 128usize } else { 64usize };
    let ple_n_heads = 4usize;
    let ple_hd = 32usize;
    let ple_emb_dim = ple_n_heads * ple_hd; // 128
    let ple_head_vocabs = [29u64, 31, 37, 41];
    let ple_head_offs = [0u64, 29, 60, 97];
    let ple_total_rows: usize = ple_head_vocabs.iter().map(|&x| x as usize).sum();

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen4"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", block_count as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 1));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_feed_forward_length", n_ff as u32));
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

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 100u64;
    fn push_f32(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        let vals: Vec<f32> = gen_f32(ne, *seed, scale).into_iter().map(|v| v + bias).collect();
        tensors.push(TensorDef {
            name,
            dims,
            ty: 0,
            bytes: bytemuck::cast_slice(&vals).to_vec(),
        });
    }
    fn push_q8(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        let vals = gen_f32(ne, *seed, scale);
        tensors.push(TensorDef {
            name,
            dims,
            ty: 8,
            bytes: pack_q8_0(&vals),
        });
    }
    macro_rules! add_f32 {
        ($n:expr, $d:expr, $s:expr, $b:expr) => {
            push_f32(&mut tensors, &mut seed, $n, $d, $s, $b)
        };
    }
    macro_rules! add_q8 {
        ($n:expr, $d:expr, $s:expr) => {
            push_q8(&mut tensors, &mut seed, $n, $d, $s)
        };
    }

    add_q8!("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.35);
    add_f32!("output_hc_norm.weight".into(), vec![hc_dim as u64], 0.2, 1.0);
    add_q8!("output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 0.08);
    add_q8!("output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 0.08);
    add_q8!("output.weight".into(), vec![n_embd as u64, vocab as u64], if tp4_shapes { 0.45 } else { 0.15 });

    for il in 0..block_count {
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            add_q8!(p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], 0.08);
            add_q8!(p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], 0.08);
            add_f32!(p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_f32!(p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_f32!(p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_f32!(p("ple_conv1d.weight"), vec![4, hc_dim as u64], 0.15, 0.0);
        }
        if il == n_trunk {
            add_f32!(p("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0);
            add_f32!(p("nextn.hnorm.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_q8!(p("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], 0.08);
            add_f32!(p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_q8!(p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], 0.08);
            add_q8!(p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);
        }

        add_f32!(p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        add_q8!(p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.08);
        add_q8!(p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);

        if il < 2 {
            // GDN
            add_q8!(p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], 0.06);
            add_q8!(p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * nv) as u64], 0.1);
            add_f32!(p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.15, 0.0);
            add_f32!(p("ssm_dt.bias"), vec![nv as u64], 0.2, -0.5);
            add_f32!(p("ssm_a"), vec![nv as u64], 0.1, -0.4);
            add_f32!(p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            add_q8!(p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], 0.06);
        } else {
            // Sparse QSA
            add_q8!(p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], 0.05);
            add_q8!(p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.05);
            add_q8!(p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.05);
            add_f32!(p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            add_f32!(p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            add_q8!(p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], 0.05);
            add_q8!(p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], 0.05);
            add_f32!(p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            add_f32!(p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            add_q8!(p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.05);
        }

        add_f32!(p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        add_q8!(p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.08);
        add_q8!(p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);

        add_f32!(p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.15, 0.0);
        add_q8!(p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.06);
        add_q8!(p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.06);
        add_q8!(p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], 0.06);
        add_f32!(p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        add_q8!(p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
        add_q8!(p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
        add_q8!(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], 0.06);
    }

    let shard1 = dir.join("toy-qwen4-00001-of-00002.gguf");
    let shard2 = dir.join("toy-qwen4-00002-of-00002.gguf");
    write_gguf(&shard1, &kv, n_kv, &tensors)?;

    // Shard-2 PLE table (`Q8_0` rows `[ple_hd, ple_total_rows]` + optional `.scale`)
    let ple_vals = gen_f32(ple_total_rows * ple_hd, 9999, 0.25);
    let ple_scale = 1.25f32;
    let ple_tensors = vec![
        TensorDef {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![ple_hd as u64, ple_total_rows as u64],
            ty: 8,
            bytes: pack_q8_0(&ple_vals),
        },
        TensorDef {
            name: "per_layer_token_embd.scale".into(),
            dims: vec![1],
            ty: 0,
            bytes: ple_scale.to_le_bytes().to_vec(),
        },
    ];
    let mut kv2 = Vec::new();
    put_kv_str(&mut kv2, "general.architecture", "qwen4exp");
    write_gguf(&shard2, &kv2, 1, &ple_tensors)?;

    Ok((shard1, shard2))
}

#[test]
fn tp1_and_tp2_qwen4_hostpread_vramsharded_mtp_and_prefix_cache_match() -> Result<()> {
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
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng_tp1 = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        128,
        32,
        1,
        Some(&shard2),
        PleModePref::CpuPread,
        1,
        Some("0"),
    )?;
    assert!(
        matches!(eng_tp1.ple_mode_label(), "HostMmap" | "HostPread"),
        "unexpected host PLE label {}",
        eng_tp1.ple_mode_label()
    );

    let mut eng_tp1_gpu = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        128,
        32,
        1,
        Some(&shard2),
        PleModePref::GpuVram,
        1,
        Some("0"),
    )?;
    assert_eq!(eng_tp1_gpu.ple_mode_label(), "VramSharded");

    let mut eng_tp2_cpu = if count >= 2 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 1, Some(&shard2), PleModePref::CpuPread, 2, None)?
    } else {
        CudaEngine::open_qwen4_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 1, Some(&shard2), PleModePref::CpuPread)?
    };
    assert!(
        matches!(eng_tp2_cpu.ple_mode_label(), "HostMmap" | "HostPread"),
        "unexpected host PLE label {}",
        eng_tp2_cpu.ple_mode_label()
    );

    let mut eng_tp2_gpu = if count >= 2 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 1, Some(&shard2), PleModePref::GpuVram, 2, None)?
    } else {
        CudaEngine::open_qwen4_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 1, Some(&shard2), PleModePref::GpuVram)?
    };
    assert_eq!(eng_tp2_gpu.ple_mode_label(), "VramSharded");

    // 1. Teacher-forced logits parity across 22 tokens (crosses sparse QSA threshold `top_k=16`!)
    let prompt: Vec<u32> = (0..22).map(|i| ((i * 7 + 5) % 90 + 2) as u32).collect();
    let (l_tp1, _) = eng_tp1.eval_logits(&prompt)?;
    let (l_tp1_gpu, _) = eng_tp1_gpu.eval_logits(&prompt)?;
    let (l_tp2_cpu, _) = eng_tp2_cpu.eval_logits(&prompt)?;
    let (l_tp2_gpu, _) = eng_tp2_gpu.eval_logits(&prompt)?;
    assert_eq!(l_tp1.len(), 96);
    assert_eq!(l_tp1_gpu.len(), 96);
    assert_eq!(l_tp2_cpu.len(), 96);
    assert_eq!(l_tp2_gpu.len(), 96);

    let check_cos = |label: &str, a: &[f32], b: &[f32]| {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        let max_d = a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(cos > 0.999 && max_d < 0.05, "{label}: cos={cos:.6} max_diff={max_d:.5}");
    };
    check_cos("TP1(HostPread) vs TP1(VramSharded)", &l_tp1, &l_tp1_gpu);
    check_cos("TP1 vs TP2(HostPread)", &l_tp1, &l_tp2_cpu);
    check_cos("TP1 vs TP2(VramSharded)", &l_tp1, &l_tp2_gpu);

    // 2. Plain M=1 vs MTP speculative greedy parity (and TP=1 vs TP=2 VramSharded) across CUDA Graph capture & replay
    eng_tp1.reset()?;
    let (p1_plain, _) = eng_tp1.generate_stream_plain_qwen4(&prompt, 12, &mut |_| true)?;
    eng_tp1.reset()?;
    let (p1_mtp, st1) = eng_tp1.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(p1_plain, p1_mtp, "TP=1 plain vs MTP mismatch");
    assert!(st1.drafted > 0);

    eng_tp1_gpu.reset()?;
    let (p1_gpu_plain, _) = eng_tp1_gpu.generate_stream_plain_qwen4(&prompt, 12, &mut |_| true)?;
    assert_eq!(p1_plain, p1_gpu_plain, "TP=1 HostPread vs VramSharded greedy token mismatch");

    eng_tp2_gpu.reset()?;
    let (p2_plain, _) = eng_tp2_gpu.generate_stream_plain_qwen4(&prompt, 12, &mut |_| true)?;
    eng_tp2_gpu.reset()?;
    let (p2_mtp, st2) = eng_tp2_gpu.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(p2_plain, p2_mtp, "TP=2(VramSharded) plain vs MTP mismatch");
    assert_eq!(p1_plain, p2_plain, "TP=1 vs TP=2(VramSharded) greedy token mismatch");
    assert!(st2.drafted > 0);

    // 3. Multi-turn PrefixSlot cache hit + bit-exact parity vs cold run on TP=2(VramSharded)
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&p2_mtp);
    turn2.extend_from_slice(&[11, 22, 33, 44]);
    let hit = eng_tp2_gpu.restore_prefix_or_reset(&turn2, true)?;
    assert_eq!(hit, prompt.len() + p2_mtp.len() - 1, "expected full turn1 processed prefix cache hit");
    let (cached_out, _) = eng_tp2_gpu.generate_stream(&turn2[hit..], 8, None, &mut |_| true)?;

    eng_tp2_gpu.reset()?;
    let (cold_out, _) = eng_tp2_gpu.generate_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(cached_out, cold_out, "TP=2 prefix-cache turn2 vs cold mismatch");

    // 4. Early client-disconnect synchronization check on TP=2 (stops after 3 tokens, then serves a follow-up cleanly!)
    eng_tp2_gpu.reset()?;
    let mut seen = 0usize;
    let (early, _) = eng_tp2_gpu.generate_stream(&prompt, 12, None, &mut |_| {
        seen += 1;
        seen < 3
    })?;
    assert_eq!(early.len(), 3);
    // Subsequent full request must not deadlock or lose Rank-0/Rank-1 lockstep!
    let (after_early, _) = eng_tp2_gpu.chat_stream(&prompt, 6, None, &mut |_| true)?;
    assert_eq!(&after_early[..6], &p2_plain[..6]);

    // 5. Multi-chunk prefill (`prompt = 52` tokens across `chunk = 16` -> 4 chunks!) + `n_draft = 2` MTP
    //    vs single-chunk (`chunk = 64`): directly tests pinned-DMA staging synchronization (`ev_stage_dma` / `ev_mtp_dma`)!
    let long_prompt: Vec<u32> = (0..52).map(|i| ((i * 11 + 3) % 90 + 2) as u32).collect();
    let mut eng_single = CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 64, 2, Some(&shard2), PleModePref::CpuPread, 1, Some("0"))?;
    let mut eng_multi = CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 16, 2, Some(&shard2), PleModePref::CpuPread, 1, Some("0"))?;
    let (l_single, _) = eng_single.eval_logits(&long_prompt)?;
    for rep in 0..3 {
        eng_multi.reset()?;
        let (l_multi, _) = eng_multi.eval_logits(&long_prompt)?;
        check_cos(&format!("multi-chunk eval_logits rep={rep}"), &l_single, &l_multi);
    }
    eng_single.reset()?;
    let (tok_single, _) = eng_single.generate_stream(&long_prompt, 12, None, &mut |_| true)?;
    for rep in 0..3 {
        eng_multi.reset()?;
        let (tok_multi, st_m) = eng_multi.generate_stream(&long_prompt, 12, None, &mut |_| true)?;
        assert_eq!(tok_multi, tok_single, "multi-chunk MTP mismatch vs single-chunk at rep={rep}");
        assert!(st_m.drafted > 0);
    }

    // 6. Standalone `.gguf_file` PLE override (e.g. `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file` via `--ple`)!
    let standalone_ple = tmp.path().join("Swift-Qwen4-ngram-Q8_0.gguf_file");
    std::fs::copy(&shard2, &standalone_ple)?;
    let mut eng_ple_ov = CudaEngine::open_qwen4_from_loaded(
        &g,
        &sc,
        128,
        32,
        1,
        Some(&standalone_ple),
        PleModePref::CpuPread,
        1,
        Some("0"),
    )?;
    let (l_ov, _) = eng_ple_ov.eval_logits(&prompt)?;
    check_cos("TP1 standalone .gguf_file --ple override", &l_tp1, &l_ov);

    Ok(())
}

#[test]
fn tp1_and_tp4_qwen4_vramsharded_mtp_prefix_cache_and_sampling_match() -> Result<()> {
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
    let (shard1, shard2) = build_toy_qwen4_parameterized(tmp.path(), true)?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng_tp1 = CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 2, Some(&shard2), PleModePref::GpuVram, 1, Some("0"))?;
    let mut eng_tp4 = if count >= 4 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 2, Some(&shard2), PleModePref::GpuVram, 4, None)?
    } else {
        CudaEngine::open_qwen4_tp4_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 2, Some(&shard2), PleModePref::GpuVram)?
    };
    assert_eq!(eng_tp4.ple_mode_label(), "VramSharded");

    let prompt: Vec<u32> = (0..22).map(|i| ((i * 7 + 5) % 120 + 2) as u32).collect();
    let (l1, _) = eng_tp1.eval_logits(&prompt)?;
    let (l4, _) = eng_tp4.eval_logits(&prompt)?;
    assert_eq!(l1.len(), 128);
    assert_eq!(l4.len(), 128);
    let dot: f64 = l1.iter().zip(&l4).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = l1.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = l4.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let cos = dot / (na * nb);
    let max_d = l1.iter().zip(&l4).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(cos > 0.999 && max_d < 0.05, "TP=1 vs TP=4 eval_logits: cos={cos:.6} max_diff={max_d:.5}");

    eng_tp1.reset()?;
    let (p1_plain, _) = eng_tp1.generate_stream_plain_qwen4(&prompt, 8, &mut |_| true)?;
    eng_tp4.reset()?;
    let (p4_plain, _) = eng_tp4.generate_stream_plain_qwen4(&prompt, 8, &mut |_| true)?;
    eng_tp4.reset()?;
    let (p4_mtp, st4) = eng_tp4.generate_stream(&prompt, 8, None, &mut |_| true)?;
    assert_eq!(p4_plain, p4_mtp, "TP=4(VramSharded) plain vs MTP mismatch");
    assert_eq!(p1_plain, p4_plain, "TP=1 vs TP=4(VramSharded) greedy token mismatch");
    assert!(st4.drafted > 0);

    // Multi-turn prefix cache on TP=4
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&p4_mtp);
    turn2.extend_from_slice(&[11, 22, 33, 44]);
    let hit4 = eng_tp4.restore_prefix_or_reset(&turn2, true)?;
    assert_eq!(hit4, prompt.len() + p4_mtp.len() - 1);
    let (cached4, _) = eng_tp4.generate_stream(&turn2[hit4..], 6, None, &mut |_| true)?;
    eng_tp4.reset()?;
    let (cold4, _) = eng_tp4.generate_stream(&turn2, 6, None, &mut |_| true)?;
    assert_eq!(cached4, cold4, "TP=4 prefix-cache turn2 vs cold mismatch");

    // Early client disconnect + sampled (`T > 0`) 4-rank decode + clean follow-up greedy check
    eng_tp4.reset()?;
    let mut seen4 = 0usize;
    let (early4, _) = eng_tp4.generate_stream(&prompt, 8, None, &mut |_| {
        seen4 += 1;
        seen4 < 3
    })?;
    assert_eq!(early4.len(), 3);
    let samp = cuda::runner::CudaSampleCfg {
        temp: 0.7,
        top_p: 0.9,
        top_k: 8,
        min_p: 0.05,
    };
    let (sampled4, _) = eng_tp4.chat_stream(&prompt, 6, Some((&samp, 42)), &mut |_| true)?;
    assert_eq!(sampled4.len(), 6);
    assert!(sampled4.iter().all(|&t| (t as usize) < 128));
    let (after_sampled4, _) = eng_tp4.chat_stream(&prompt, 6, None, &mut |_| true)?;
    assert_eq!(&after_sampled4[..6], &p4_plain[..6]);

    Ok(())
}

#[test]
fn auto_vram_ple_tp2_policy_protects_24gib_on_bf16_and_q8_and_enables_iq4nl() {
    use cuda::qwen4::should_auto_vram_ple_tp2;
    const GIB: usize = 1 << 30;
    let sharded_iq4xs = 18_500_000_000u64;
    let replicated_iq4xs = 1_000_000_000u64;
    let ple_iq4nl = 12_370_000_000u64;      // ~11.52 GiB (Swift IQ4_NL / UD-IQ4_XS)
    let ple_q8 = 23_360_000_000u64;         // ~21.76 GiB (Swift Q6_K / Q8_0)
    let ple_bf16 = 43_980_000_000u64;       // ~40.96 GiB (Swift GSQ-RCO BF16)

    // 2x RTX 3090 (24 GiB, ~23.2 GiB free): IQ4_XS + 11.52 GiB IQ4_NL PLE @ 128K fits (~18.7 GiB/card) -> VramSharded!
    assert!(should_auto_vram_ple_tp2(23 * GIB, sharded_iq4xs, replicated_iq4xs, ple_iq4nl, 131_072));
    // 2x RTX 3090 + GSQ-RCO-IQ3_S (16.6 GB trunk) + 40.96 GB BF16 PLE -> safe HostPread (would OOM at ~29 GiB/card!)
    assert!(!should_auto_vram_ple_tp2(23 * GIB, 15_500_000_000, 1_100_000_000, ple_bf16, 32_768));
    // 2x RTX 3090 + Q6_K (27.2 GiB trunk) + 21.76 GiB Q8_0 PLE -> safe HostPread (would OOM at ~27 GiB/card!)
    assert!(!should_auto_vram_ple_tp2(23 * GIB, 26_000_000_000, 1_200_000_000, ple_q8, 32_768));
    // 2x RTX 3090 + Q8_0 (35.61 GiB trunk, 38.23 GB) + 20.27 GiB Q8_0 PLE (21.76 GB) -> safe HostPread (~29.1 GiB/card otherwise)
    assert!(!should_auto_vram_ple_tp2(23 * GIB, 36_600_000_000, 1_600_000_000, 21_760_000_000, 32_768));
    // 2x RTX A6000 (48 GiB, ~47 GiB free): BOTH GSQ-RCO BF16 PLE and Q8_0 + Q8_0 PLE fit -> VramSharded!
    assert!(should_auto_vram_ple_tp2(47 * GIB, 15_500_000_000, 1_100_000_000, ple_bf16, 131_072));
    assert!(should_auto_vram_ple_tp2(47 * GIB, 34_000_000_000, 1_600_000_000, ple_q8, 131_072));
}

#[test]
fn auto_vram_ple_tp4_policy_enables_qwen4_q8_on_4x_3090() {
    use cuda::qwen4::should_auto_vram_ple_tp4;
    const GIB: usize = 1 << 30;
    let sharded_q8 = 36_600_000_000u64;
    let replicated_q8 = 1_600_000_000u64;
    let ple_q8 = 21_760_487_616u64; // ~20.27 GiB Q8_0 PLE -> ~5.07 GiB/card across 4 GPUs!
    // 4x RTX 3090 (24 GiB, ~23 GiB free): Q8_0 trunk (~9.6 GiB/card) + Q8_0 PLE/4 (~5.07 GiB/card) @ 128K -> VramSharded (~16.0 GiB/card)!
    assert!(should_auto_vram_ple_tp4(23 * GIB, sharded_q8, replicated_q8, ple_q8, 131_072));
    // Even 40.96 GiB BF16 PLE (~10.24 GiB/card) + IQ4_XS trunk (~5.6 GiB/card) fits on 4x 24 GiB GPUs!
    assert!(should_auto_vram_ple_tp4(23 * GIB, 18_500_000_000, 1_000_000_000, 43_980_000_000, 131_072));
    // Guard against hypothetical 60 GiB trunk + 60 GiB PLE overflowing 24 GiB cards.
    assert!(!should_auto_vram_ple_tp4(23 * GIB, 60_000_000_000, 2_000_000_000, 60_000_000_000, 131_072));
}

#[test]
fn pp_tp_distributed_vram_ple_policy_covers_qwen4_q8_on_2x_and_4x_3090() {
    use cuda::qwen4::should_auto_vram_ple_pp;
    const GIB: usize = 1 << 30;
    // Measured `unsloth/Qwen4-35B-A3B-GGUF` `Q8_0`: 35.61 GiB trunk shard-1 + 20.27 GiB shard-2 Q8_0 PLE.
    let trunk_q8 = 38_232_743_776u64;
    let ple_q8 = 21_760_487_616u64;
    // 4x RTX 3090 `--pp 2 --tp 2` (world 4): per-card trunk ~10.6 GiB + PLE/4 ~5.07 GiB @ 128K Q8 KV -> VramSharded!
    let per_card_trunk_4x = trunk_q8 / 4 + 1_500_000_000;
    assert!(should_auto_vram_ple_pp(23 * GIB, per_card_trunk_4x, ple_q8, 400_000_000, 4));
    // 4x RTX 3090 `--pp 4 --tp 1` (world 4): ~9.6 GiB trunk/card + 5.07 GiB PLE -> VramSharded
    assert!(should_auto_vram_ple_pp(23 * GIB, trunk_q8 / 4 + 700_000_000, ple_q8, 400_000_000, 4));
    // 2x RTX 3090 `--pp 2 --tp 1` (world 2): 17.8 GiB trunk + 10.15 GiB PLE/card -> HostPread (over 23 GiB)
    assert!(!should_auto_vram_ple_pp(23 * GIB, trunk_q8 / 2 + 1_200_000_000, ple_q8, 400_000_000, 2));
    // Empty PLE table or zero free VRAM never auto-selects VRAM PLE.
    assert!(!should_auto_vram_ple_pp(23 * GIB, per_card_trunk_4x, 0, 400_000_000, 4));
    assert!(!should_auto_vram_ple_pp(0, per_card_trunk_4x, ple_q8, 400_000_000, 4));
}

#[test]
fn auto_vram_ple_tp1_policy_fits_48gib_and_protects_24gib_and_512k() {
    use cuda::qwen4::{effective_auto_ple_free_bytes, should_auto_vram_ple_tp1};
    const GIB: usize = 1 << 30;
    let trunk_iq4xs = 19_500_000_000u64; // ~18.2 GiB shard-1 trunk
    let ple_iq4xs = 12_370_000_000u64;   // ~11.52 GiB shard-2 PLE
    assert!(!should_auto_vram_ple_tp1(24 * GIB, 23 * GIB, trunk_iq4xs, ple_iq4xs, 32_768));  // RTX 3090
    assert!(!should_auto_vram_ple_tp1(32 * GIB, 31 * GIB, trunk_iq4xs, ple_iq4xs, 32_768));  // RTX 5090
    // 32 GiB GPU with small PLE (< 7 GiB) MUST still stay false (`total < 40 GiB` contract)
    assert!(!should_auto_vram_ple_tp1(32 * GIB, 31 * GIB, 18 * GIB as u64, 4 * GIB as u64, 32_768));
    // 48 GiB A6000 with IQ4_XS fits @ 32K & 128K
    assert!(should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, trunk_iq4xs, ple_iq4xs, 32_768));
    assert!(should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, trunk_iq4xs, ple_iq4xs, 131_072));
    // 48 GiB A6000 @ 512K or with Q8_0 trunk (35 GiB) + Q8_0 PLE (20 GiB) -> safe HostPread fallback (no OOM!)
    assert!(!should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, trunk_iq4xs, ple_iq4xs, 524_288));
    assert!(!should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, 35 * GIB as u64, 20 * GIB as u64, 4_096));
    assert!(!should_auto_vram_ple_tp1(48 * GIB, 47 * GIB, trunk_iq4xs, 24 * GIB as u64, 32_768));
    // Integrated GB10 with 8 GiB raw cuMemGetInfo free (102 GiB page cache) but 110 GiB reclaimable UMA:
    let eff_gb10 = effective_auto_ple_free_bytes(true, 8 * GIB, Some(110 * GIB));
    assert_eq!(eff_gb10, 110 * GIB);
    assert!(should_auto_vram_ple_tp1(121 * GIB, eff_gb10, 37 * GIB as u64, 21 * GIB as u64, 32_768));
    // Tight cgroup GB10 container (28 GiB reclaimable < 37 + 21 + KV + 2 GiB):
    let eff_tight = effective_auto_ple_free_bytes(true, 24 * GIB, Some(28 * GIB));
    assert_eq!(eff_tight, 28 * GIB);
    assert!(!should_auto_vram_ple_tp1(121 * GIB, eff_tight, 37 * GIB as u64, 21 * GIB as u64, 32_768));
    // Discrete GPU ignores reclaimable_slot_bytes override and uses raw cuMemGetInfo free:
    assert_eq!(effective_auto_ple_free_bytes(false, 23 * GIB, Some(110 * GIB)), 23 * GIB);
}

#[test]
fn tp2_qwen4_host_kv_bank_pinned_base_and_mode_decoupling_bit_exact() -> Result<()> {
    if init().is_err() || Device::count().unwrap_or(0) == 0 {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (shard1, shard2) = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;
    let sc_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let mut eng = if Device::count()? >= 2 {
        CudaEngine::open_qwen4_from_loaded(&g, &sc, 128, 32, 2, Some(&shard2), PleModePref::GpuVram, 2, None)?
    } else {
        CudaEngine::open_qwen4_tp2_simulated_on_single_gpu(&g, &sc, Device::get(0)?, 128, 32, 2, Some(&shard2), PleModePref::GpuVram)?
    };

    // Intentionally use non-multiple-of-4 structural offsets (base_end=21, bp=45) to stress idx_pool + idx_tail!
    let base: Vec<u32> = (0..21).map(|i| ((i * 5 + 3) % 88 + 2) as u32).collect();
    let mut prompt_a = base.clone();
    prompt_a.extend((21..62).map(|i| ((i * 7 + 11) % 88 + 2) as u32));
    let mut prompt_a_turn2 = prompt_a.clone();
    prompt_a_turn2.extend([19, 27, 35, 43, 51, 59, 67]);

    // 1. Cold ground truth for prompt_a_turn2 (logits + greedy MTP tokens).
    eng.reset()?;
    let (cold_logits, cold_hit) = eng.eval_logits(&prompt_a_turn2)?;
    assert_eq!(cold_hit, 0);

    // 2. Populate Session A with PinnedBase(21) + Structural(45) + PromptEnd(62).
    eng.reset()?;
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(21),
        breakpoints: vec![45],
        session_key: Some(101),
        ..Default::default()
    });
    let _ = eng.chat_stream(&prompt_a, 4, None, &mut |_| true)?;
    assert_eq!(eng.last_prefix_hit(), 0);

    // 2b. Live-VRAM restore reference (same chunk splits, need_kv_copy == false!).
    let (live_logits, live_hit) = eng.eval_logits(&prompt_a_turn2)?;
    assert!(live_hit >= 62, "expected live restore >= 62, got {live_hit}");
    let (live_toks, _) = eng.chat_stream(&prompt_a_turn2, 10, None, &mut |_| true)?;
    assert!(eng.last_prefix_hit() >= 62);

    // 3. Overwrite ENTIRE live GPU VRAM KV with an 80-token unrelated prompt (forces host KV bank restore!).
    let churn: Vec<u32> = (0..80).map(|i| ((i * 13 + 41) % 88 + 2) as u32).collect();
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(18),
        breakpoints: Vec::new(),
        session_key: Some(202),
        ..Default::default()
    });
    let _ = eng.chat_stream(&churn, 4, None, &mut |_| true)?;

    // 4. Interleave /v1/decisions-style eval_logits (must NOT poison MTP!).
    let dec_prompt: Vec<u32> = (0..24).map(|i| ((i * 3 + 61) % 88 + 2) as u32).collect();
    let _ = eng.eval_logits(&dec_prompt)?;

    // 5. Resume Session A turn 2 -> MUST restore from pinned host KV bank (`hit >= 62`)!
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(21),
        breakpoints: vec![45],
        session_key: Some(101),
        ..Default::default()
    });
    let (hb_logits, hb_hit) = eng.eval_logits(&prompt_a_turn2)?;
    assert!(hb_hit >= 62, "expected host KV bank restore >= 62, got {hb_hit}");
    let max_d_live = live_logits
        .iter()
        .zip(&hb_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_d_cold = cold_logits
        .iter()
        .zip(&hb_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("Qwen4 TP=2 host-bank restore: max_diff_vs_live={max_d_live:.6} max_diff_vs_cold={max_d_cold:.6}");
    assert!(max_d_live < 1e-4, "host KV bank vs live VRAM restore must be exact: {max_d_live:.6}");
    assert!(max_d_cold < 0.05, "host KV bank vs cold chunking drift too large: {max_d_cold:.6}");

    // Overwrite live VRAM again, then test greedy MTP generation restored from host KV bank!
    let _ = eng.chat_stream(&churn, 4, None, &mut |_| true)?;
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(21),
        breakpoints: vec![45],
        session_key: Some(101),
        ..Default::default()
    });
    let (hb_toks, _) = eng.chat_stream(&prompt_a_turn2, 10, None, &mut |_| true)?;
    assert!(eng.last_prefix_hit() >= 62, "expected host-bank chat hit >= 62, got {}", eng.last_prefix_hit());
    assert_eq!(hb_toks, live_toks, "host KV bank restored MTP tokens differ from live VRAM restore!");

    // 6. Test non-multiple-of-4 Structural(45) restore from host bank (mutate token 46!):
    //    Compare live-VRAM restore at 45 vs host-bank restore at 45!
    let mut mutated_46 = prompt_a.clone();
    mutated_46[46] = if mutated_46[46] == 70 { 71 } else { 70 };
    eng.reset()?;
    eng.set_prompt_hints(prefix_cache::PromptHints {
        base_end: Some(21),
        breakpoints: vec![45],
        session_key: Some(101),
        ..Default::default()
    });
    let _ = eng.chat_stream(&prompt_a, 4, None, &mut |_| true)?;
    let (live_mut_logits, live_mut_hit) = eng.eval_logits(&mutated_46)?;
    assert_eq!(live_mut_hit, 45);
    let _ = eng.chat_stream(&churn, 4, None, &mut |_| true)?; // overwrite VRAM!
    let (mut_logits, mut_hit) = eng.eval_logits(&mutated_46)?;
    assert_eq!(mut_hit, 45, "expected exact Structural(45) anchor hit from host bank, got {mut_hit}");
    let max_d_mut = live_mut_logits
        .iter()
        .zip(&mut_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("Qwen4 TP=2 Structural(45) host-bank vs live: max_diff={max_d_mut:.6}");
    assert!(max_d_mut < 1e-4, "Structural(45) host-bank restore logit drift: max_diff={max_d_mut:.6}");

    // 7. Churn 4 unrelated throwaway sessions -> PinnedBase(21) MUST survive in dedicated base_bank!
    for s in 0..4u32 {
        let u: Vec<u32> = (0..40).map(|i| ((i * (s as usize + 17) + s as usize * 9 + 5) % 88 + 2) as u32).collect();
        eng.set_prompt_hints(prefix_cache::PromptHints {
            base_end: Some(19),
            breakpoints: Vec::new(),
            session_key: Some(300 + s as u64),
            ..Default::default()
        });
        let _ = eng.chat_stream(&u, 3, None, &mut |_| true)?;
    }
    let mut compacted = base.clone();
    compacted.extend([80, 81, 82, 83, 84, 85, 86, 87, 88]);
    let (_, comp_hit) = eng.eval_logits(&compacted)?;
    assert_eq!(comp_hit, 21, "PinnedBase(21) must survive 4 throwaway sessions, got {comp_hit}");
    Ok(())
}

