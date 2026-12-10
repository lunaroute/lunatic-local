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
    let n_embd = 64usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 256
    let lr = 32usize;
    let vocab = 96usize;
    let n_trunk = 3usize;
    let block_count = 4usize; // 3 trunk + 1 MTP
    let nk = 2usize;
    let nv = 4usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 256
    let val_dim = nv * ds; // 512
    let conv_dim = 2 * key_dim + val_dim; // 1024
    let qkvz_dim = conv_dim + val_dim; // 1536
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let idx_h = 4usize;
    let idx_hd = 128usize;
    let n_exp = 16usize;
    let top_k = 4usize;
    let n_ff = 64usize;
    let n_ff_sh = 64usize;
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
    add_q8!("output.weight".into(), vec![n_embd as u64, vocab as u64], 0.15);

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
    assert_eq!(eng_tp1.ple_mode_label(), "HostPread");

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
    assert_eq!(eng_tp2_cpu.ple_mode_label(), "HostPread");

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

    Ok(())
}

#[test]
fn auto_vram_ple_tp1_policy_fits_48gib_and_protects_24gib_and_512k() {
    use cuda::qwen4::should_auto_vram_ple_tp1;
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
}

