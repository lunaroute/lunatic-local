//! GPU parity tests for CUDA NVMe MoE expert streaming (`.moe.qsc` bundles & `direct_gguf` compact mode)
//! across `qwen4exp` (split gate/up/down + MTP + PLE) and `qwen35moe` (fused & split gate/up/down).

#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::engine::CudaEngine;
use cuda::qwen4::PleModePref;
use cuda::runtime::Device;
use half::f16;
use sidecar::MoeBundleOpts;
use std::io::Write;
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
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn pack_q8_0(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for ch in vals.chunks_exact(32) {
        let amax = ch.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        for &v in ch {
            out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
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

fn write_gguf(path: &Path, kv_bytes: &[u8], n_kv: u64, tensors: &[TensorDef]) -> Result<()> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, tensors.len() as u64);
    put_u64(&mut hdr, n_kv);
    hdr.extend_from_slice(kv_bytes);

    let mut off = 0u64;
    let mut offs = Vec::with_capacity(tensors.len());
    for t in tensors {
        let a = (off + 31) & !31;
        offs.push(a);
        off = a + t.bytes.len() as u64;
    }
    for (t, &o) in tensors.iter().zip(offs.iter()) {
        put_str(&mut hdr, &t.name);
        put_u32(&mut hdr, t.dims.len() as u32);
        for &d in &t.dims {
            put_u64(&mut hdr, d);
        }
        put_u32(&mut hdr, t.ty);
        put_u64(&mut hdr, o);
    }
    let data_start = (hdr.len() + 31) & !31;
    hdr.resize(data_start, 0);

    let mut f = std::fs::File::create(path)?;
    f.write_all(&hdr)?;
    let mut written = 0u64;
    for (t, &o) in tensors.iter().zip(offs.iter()) {
        if o > written {
            f.write_all(&vec![0u8; (o - written) as usize])?;
            written = o;
        }
        f.write_all(&t.bytes)?;
        written += t.bytes.len() as u64;
    }
    Ok(())
}

fn build_toy_qwen4(dir: &Path) -> Result<std::path::PathBuf> {
    let n_embd = 64usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd;
    let lr = 32usize;
    let vocab = 96usize;
    let n_trunk = 3usize;
    let block_count = 4usize;
    let nk = 2usize;
    let nv = 4usize;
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
    let n_ff = 64usize;
    let n_ff_sh = 64usize;
    let ple_n_heads = 4usize;
    let ple_hd = 32usize;
    let ple_emb_dim = ple_n_heads * ple_hd;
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
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen4-Stream"));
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

    push_q8(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.35);
    push_f32(&mut tensors, &mut seed, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.2, 1.0);
    push_q8(&mut tensors, &mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 0.08);
    push_q8(&mut tensors, &mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 0.08);
    push_q8(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], 0.15);

    for il in 0..block_count {
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            push_q8(&mut tensors, &mut seed, p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], 0.08);
            push_f32(&mut tensors, &mut seed, p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("ple_conv1d.weight"), vec![4, hc_dim as u64], 0.15, 0.0);
        }
        if il == n_trunk {
            push_f32(&mut tensors, &mut seed, p("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("nextn.hnorm.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], 0.08);
            push_f32(&mut tensors, &mut seed, p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], 0.08);
            push_q8(&mut tensors, &mut seed, p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);
        }
        push_f32(&mut tensors, &mut seed, p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_q8(&mut tensors, &mut seed, p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.08);
        push_q8(&mut tensors, &mut seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);
        if il < 2 {
            push_q8(&mut tensors, &mut seed, p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], 0.06);
            push_q8(&mut tensors, &mut seed, p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * nv) as u64], 0.1);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.15, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.2, -0.5);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![nv as u64], 0.1, -0.4);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], 0.06);
        } else {
            push_q8(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], 0.05);
            push_q8(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.05);
            push_q8(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.05);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], 0.05);
            push_q8(&mut tensors, &mut seed, p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], 0.05);
            push_f32(&mut tensors, &mut seed, p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.05);
        }
        push_f32(&mut tensors, &mut seed, p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_q8(&mut tensors, &mut seed, p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.08);
        push_q8(&mut tensors, &mut seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.15, 0.0);
        push_q8(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.06);
        push_q8(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.06);
        push_q8(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], 0.06);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        push_q8(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
        push_q8(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
        push_q8(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], 0.06);
    }

    let shard1 = dir.join("toy-qwen4-00001-of-00002.gguf");
    let shard2 = dir.join("toy-qwen4-00002-of-00002.gguf");
    write_gguf(&shard1, &kv, n_kv, &tensors)?;

    let ple_vals = gen_f32(ple_total_rows * ple_hd, 9999, 0.25);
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
            bytes: 1.25f32.to_le_bytes().to_vec(),
        },
    ];
    let mut kv2 = Vec::new();
    put_kv_str(&mut kv2, "general.architecture", "qwen4exp");
    write_gguf(&shard2, &kv2, 1, &ple_tensors)?;
    Ok(shard1)
}

fn build_toy_qwen35moe(path: &Path, fused: bool) -> Result<()> {
    let n_embd = 128usize;
    let vocab = 128usize;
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
    let experts = 16u64;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv_cnt += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35moe"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35Moe-Stream"));
    kv!(put_kv_u32(&mut kv, "qwen35moe.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.nextn_predict_layers", 0));
    kv!(put_kv_u32(&mut kv, "qwen35moe.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_count", experts as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_used_count", 4));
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
    kv!(put_kv_u32(&mut kv, "qwen35moe.full_attention_interval", 4));
    kv!(put_kv_u32(&mut kv, "qwen35moe.context_length", 512));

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
    push_f32(&mut tensors, &mut seed, "token_embd.weight".into(), emb_dims.clone(), 0.35, 0.0);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, "output.weight".into(), emb_dims, 0.2);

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
        let (h, ff) = (n_embd as u64, n_ff as u64);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![h, experts], 0.08, 0.0);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![h], 0.08, 0.0);
        push_q8(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![h, ff, experts], 0.08);
        push_q8(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![h, ff, experts], 0.08);
        if fused {
            let up = tensors.pop().unwrap();
            let gate = tensors.pop().unwrap();
            let bpe = gate.bytes.len() / experts as usize;
            let mut bytes = Vec::with_capacity(gate.bytes.len() + up.bytes.len());
            for (g, u) in gate.bytes.chunks_exact(bpe).zip(up.bytes.chunks_exact(bpe)) {
                bytes.extend_from_slice(g);
                bytes.extend_from_slice(u);
            }
            tensors.push(TensorDef {
                name: p("ffn_gate_up_exps.weight"),
                dims: vec![h, 2 * ff, experts],
                ty: gate.ty,
                bytes,
            });
        }
        push_q8(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![ff, h, experts], 0.05);
        push_q8(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![h, ff], 0.08);
        push_q8(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![h, ff], 0.08);
        push_q8(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![ff, h], 0.05);
    }

    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn qwen4_cuda_moe_stream_matches_resident_bundles_and_direct_gguf() -> Result<()> {
    if Device::count().unwrap_or(0) == 0 {
        eprintln!("skip: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let shard1 = build_toy_qwen4(tmp.path())?;
    let g = gguf::Gguf::open(&shard1)?;

    // 1. Resident baseline
    let sc_res_path = shard1.with_extension("qsc");
    sidecar::build(&g, &sc_res_path, 4096)?;
    let sc_res = sidecar::Sidecar::open(&sc_res_path)?;

    let prompt_short: Vec<u32> = vec![3, 7, 11, 19, 23, 29];
    let prompt_long: Vec<u32> = (0..24).map(|i| ((i * 7 + 5) % 90) as u32).collect();

    let mut res_plain = CudaEngine::open_qwen4_from_loaded(
        &g, &sc_res, 256, 64, 0, None, PleModePref::Auto, 1, Some("0"),
    )?;
    let (res_logits, _) = res_plain.eval_logits(&prompt_short)?;
    let (res_gen_plain, _) = res_plain.chat_stream(&prompt_long, 16, None, &mut |_| true)?;
    drop(res_plain);

    let mut res_mtp = CudaEngine::open_qwen4_from_loaded(
        &g, &sc_res, 256, 64, 2, None, PleModePref::Auto, 1, Some("0"),
    )?;
    let (res_gen_mtp, _) = res_mtp.chat_stream(&prompt_short, 16, None, &mut |_| true)?;
    drop(res_mtp);

    // 2. Streamed (both .moe.qsc bundles AND direct_gguf), with tiny slot cap forcing heavy evictions!
    unsafe {
        std::env::set_var("LUNATIC_MOE_CACHE_SLOTS", "8");
        std::env::set_var("LUNATIC_MOE_PROFILE", "off");
    }
    for direct_gguf in [false, true] {
        let sc_moe_path = tmp.path().join(if direct_gguf { "direct.moe.qsc" } else { "bundle.moe.qsc" });
        sidecar::build_moe_streaming(
            &g,
            &sc_moe_path,
            sidecar::BUNDLE_ALIGN,
            MoeBundleOpts {
                pin_params: Some(false),
                disk_orders: None,
                direct_gguf,
            },
        )?;
        let sc_moe = sidecar::Sidecar::open(&sc_moe_path)?;

        let mut st_plain = CudaEngine::open_qwen4_from_loaded(
            &g, &sc_moe, 256, 64, 0, None, PleModePref::Auto, 1, Some("0"),
        )?;
        assert!(st_plain.moe_stream_stats().is_some());
        assert!(st_plain.backend_summary().contains("+moe-stream"));

        let (st_logits, _) = st_plain.eval_logits(&prompt_short)?;
        let diff = max_abs_diff(&res_logits, &st_logits);
        assert!(
            diff <= 1e-4,
            "qwen4 direct_gguf={direct_gguf} eval_logits max_diff={diff}"
        );

        let (st_gen_plain, _) = st_plain.chat_stream(&prompt_long, 16, None, &mut |_| true)?;
        assert_eq!(
            st_gen_plain, res_gen_plain,
            "qwen4 direct_gguf={direct_gguf} plain decode mismatch"
        );
        let stats = st_plain.moe_stream_stats().unwrap();
        assert_eq!(stats.direct_gguf, direct_gguf);
        assert!(stats.hits + stats.misses > 0, "expected decode pool traffic: {stats:?}");
        assert!(stats.bytes_read > 0, "expected disk bytes read: {stats:?}");
        drop(st_plain);

        // MTP verify path (`m = 2..4` sparse pool->stage gather)
        let mut st_mtp = CudaEngine::open_qwen4_from_loaded(
            &g, &sc_moe, 256, 64, 2, None, PleModePref::Auto, 1, Some("0"),
        )?;
        let (st_gen_mtp, _) = st_mtp.chat_stream(&prompt_short, 16, None, &mut |_| true)?;
        assert_eq!(
            st_gen_mtp, res_gen_mtp,
            "qwen4 direct_gguf={direct_gguf} MTP decode mismatch"
        );
        drop(st_mtp);
    }
    unsafe {
        std::env::remove_var("LUNATIC_MOE_CACHE_SLOTS");
        std::env::remove_var("LUNATIC_MOE_PROFILE");
    }
    Ok(())
}

#[test]
fn qwen35moe_cuda_moe_stream_matches_resident_fused_and_split() -> Result<()> {
    if Device::count().unwrap_or(0) == 0 {
        eprintln!("skip: no CUDA GPU");
        return Ok(());
    }
    unsafe {
        std::env::set_var("LUNATIC_MOE_CACHE_SLOTS", "10");
        std::env::set_var("LUNATIC_MOE_PROFILE", "off");
    }
    for fused in [true, false] {
        let tmp = tempfile::tempdir()?;
        let gg_path = tmp.path().join(if fused { "q35-fused.gguf" } else { "q35-split.gguf" });
        build_toy_qwen35moe(&gg_path, fused)?;
        let g = gguf::Gguf::open(&gg_path)?;

        let sc_res_path = gg_path.with_extension("qsc");
        sidecar::build(&g, &sc_res_path, 4096)?;
        let sc_res = sidecar::Sidecar::open(&sc_res_path)?;

        let prompt: Vec<u32> = (0..20).map(|i| ((i * 5 + 3) % 120) as u32).collect();
        let mut res = CudaEngine::open_qwen35_from_loaded(&g, &sc_res, 256, 64, 0, 1, Some("0"))?;
        let (res_logits, _) = res.eval_logits(&prompt)?;
        let (res_gen, _) = res.chat_stream(&prompt, 16, None, &mut |_| true)?;
        drop(res);

        for direct_gguf in [false, true] {
            let sc_moe_path = tmp.path().join(format!("m_{fused}_{direct_gguf}.moe.qsc"));
            sidecar::build_moe_streaming(
                &g,
                &sc_moe_path,
                sidecar::BUNDLE_ALIGN,
                MoeBundleOpts {
                    pin_params: Some(false),
                    disk_orders: None,
                    direct_gguf,
                },
            )?;
            let sc_moe = sidecar::Sidecar::open(&sc_moe_path)?;
            let mut st = CudaEngine::open_qwen35_from_loaded(&g, &sc_moe, 256, 64, 0, 1, Some("0"))?;
            assert!(st.moe_stream_stats().is_some());
            assert!(st.backend_summary().contains("+moe-stream"));

            let (st_logits, _) = st.eval_logits(&prompt)?;
            let diff = max_abs_diff(&res_logits, &st_logits);
            assert!(
                diff <= 1e-4,
                "qwen35moe fused={fused} direct_gguf={direct_gguf} eval_logits max_diff={diff}"
            );
            let (st_gen, _) = st.chat_stream(&prompt, 16, None, &mut |_| true)?;
            assert_eq!(
                st_gen, res_gen,
                "qwen35moe fused={fused} direct_gguf={direct_gguf} decode mismatch"
            );
            drop(st);
        }
    }
    unsafe {
        std::env::remove_var("LUNATIC_MOE_CACHE_SLOTS");
        std::env::remove_var("LUNATIC_MOE_PROFILE");
    }
    Ok(())
}
