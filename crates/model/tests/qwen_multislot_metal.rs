#![cfg(all(feature = "vulkan", target_os = "macos"))]

//! End-to-end macOS Metal multislot (`--slots 2..=8`) parity tests for `Qwen35Gpu` (dense & MoE)
//! and `Qwen4Gpu`, covering:
//! - multi-slot `prefill_ragged_slots` + `step_decode_slots` vs single-slot greedy parity
//!   (including `B = 2` active rows inside an `M = 8` recorded graph),
//! - per-slot prefix snapshot reuse (`batched_slot_hint`),
//! - batched `save_kv_snapshot` / `restore_kv_snapshot` round-trip,
//! - `Qwen4Gpu` fallback to `n_conc_slots` when `lanes == 0` or `slots > lanes::MAX_LANES`.

use std::path::Path;

use anyhow::Result;
use gguf::Gguf;
use model::qwen35::Qwen35Config;
use model::qwen35_gpu::Qwen35Gpu;
use model::qwen4::Qwen4Config;
use model::qwen4_gpu::Qwen4Gpu;
use sidecar::Sidecar;
use vk::Gpu;

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    bytes: Vec<u8>,
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}
fn put_kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    put_str(out, k);
    put_u32(out, 8);
    put_str(out, v);
}
fn put_kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
    put_str(out, k);
    put_u32(out, 4);
    put_u32(out, v);
}
fn put_kv_f32(out: &mut Vec<u8>, k: &str, v: f32) {
    put_str(out, k);
    put_u32(out, 6);
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_kv_bool_arr(out: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_str(out, k);
    put_u32(out, 9);
    put_u32(out, 7);
    put_u64(out, vals.len() as u64);
    for &b in vals {
        out.push(u8::from(b));
    }
}
fn put_kv_u32_arr(out: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_str(out, k);
    put_u32(out, 9);
    put_u32(out, 4);
    put_u64(out, vals.len() as u64);
    for &v in vals {
        put_u32(out, v);
    }
}
fn align32(out: &mut Vec<u8>) {
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
}

fn write_gguf(path: &Path, kv: &[u8], n_kv: u64, tensors: &[TensorDef]) -> Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    put_u32(&mut out, 3);
    put_u64(&mut out, tensors.len() as u64);
    put_u64(&mut out, n_kv);
    out.extend_from_slice(kv);

    let mut cur_off = 0u64;
    let mut offs = Vec::with_capacity(tensors.len());
    for t in tensors {
        offs.push(cur_off);
        cur_off = (cur_off + t.bytes.len() as u64 + 31) & !31;
    }
    for (t, &off) in tensors.iter().zip(offs.iter()) {
        put_str(&mut out, &t.name);
        put_u32(&mut out, t.dims.len() as u32);
        for &d in &t.dims {
            put_u64(&mut out, d);
        }
        put_u32(&mut out, t.ty);
        put_u64(&mut out, off);
    }
    align32(&mut out);
    let data_base = out.len();
    for (t, &off) in tensors.iter().zip(offs.iter()) {
        let want = data_base + off as usize;
        if out.len() < want {
            out.resize(want, 0);
        }
        out.extend_from_slice(&t.bytes);
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn next_u32(s: &mut u64) -> u32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*s >> 32) as u32
}

fn f32_bytes(n: usize, seed: u64, scale: f32, bias: f32) -> Vec<u8> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
        let u = (next_u32(&mut s) as f32 / u32::MAX as f32) * 2.0 - 1.0;
        out.extend_from_slice(&(u * scale + bias).to_le_bytes());
    }
    out
}

fn q8_bytes(ne: usize, seed: u64, scale: f32) -> Vec<u8> {
    assert!(ne.is_multiple_of(32));
    let nb = ne / 32;
    let mut s = seed ^ 0x517c_c1b7_2722_0a95;
    let mut out = Vec::with_capacity(nb * 34);
    for _ in 0..nb {
        let d = half::f16::from_f32(scale / 64.0).to_bits();
        out.extend_from_slice(&d.to_le_bytes());
        for _ in 0..32 {
            let q = ((next_u32(&mut s) % 127) as i32 - 63) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn build_qwen35_toy(path: &Path, is_moe: bool) -> Result<()> {
    let n_embd = 256usize;
    let vocab = 256usize;
    let n_layer = 2usize; // layer 0 = GDN, layer 1 = full attn
    let nk = 2usize;
    let nv = 4usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 256
    let val_dim = nv * ds; // 512
    let conv_dim = 2 * key_dim + val_dim; // 1024
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let n_ff = 256usize;
    let n_exp = 8usize;
    let top_k = 2usize;
    let arch = if is_moe { "qwen35moe" } else { "qwen35" };

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv_cnt += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", arch));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-Metal-MS"));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.block_count"), n_layer as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.embedding_length"), n_embd as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.feed_forward_length"), n_ff as u32));
    if is_moe {
        kv!(put_kv_u32(&mut kv, &format!("{arch}.expert_feed_forward_length"), n_ff as u32));
        kv!(put_kv_u32(&mut kv, &format!("{arch}.expert_shared_feed_forward_length"), n_ff as u32));
        kv!(put_kv_u32(&mut kv, &format!("{arch}.expert_count"), n_exp as u32));
        kv!(put_kv_u32(&mut kv, &format!("{arch}.expert_used_count"), top_k as u32));
    }
    kv!(put_kv_u32(&mut kv, &format!("{arch}.attention.head_count"), nh as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.attention.head_count_kv"), nkv as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.attention.key_length"), hd as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.attention.value_length"), hd as u32));
    kv!(put_kv_f32(&mut kv, &format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.full_attention_interval"), 2));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.rope.dimension_count"), 64));
    kv!(put_kv_f32(&mut kv, &format!("{arch}.rope.freq_base"), 10_000_000.0));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.inner_size"), val_dim as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.state_size"), ds as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.conv_kernel"), 4));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.group_count"), nk as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.ssm.time_step_rank"), nv as u32));
    kv!(put_kv_u32(&mut kv, &format!("{arch}.context_length"), 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = if is_moe { 100u64 } else { 500u64 };
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
    };
    let push_q8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 8, bytes: q8_bytes(ne, *sd, scale) });
    };

    push_q8(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.5);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], 0.5);

    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if il == 0 {
            push_q8(&mut tensors, &mut seed, p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("attn_gate.weight"), vec![n_embd as u64, val_dim as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ssm_beta.weight"), vec![n_embd as u64, nv as u64], 0.1);
            push_q8(&mut tensors, &mut seed, p("ssm_alpha.weight"), vec![n_embd as u64, nv as u64], 0.1);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.2, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.1, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![nv as u64], 0.05, -0.2);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], 0.12);
        } else {
            push_q8(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (2 * nh * hd) as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.12);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.12);
        }
        if is_moe {
            push_q8(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.25);
            push_q8(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], 0.12);
            push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.2, 0.0);
            push_q8(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff as u64, n_embd as u64], 0.12);
        } else {
            push_q8(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 0.12);
        }
    }
    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

fn build_qwen4exp_toy(path: &Path) -> Result<()> {
    let n_embd = 256usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 1024
    let lr = 32usize;
    let vocab = 256usize;
    let n_trunk = 2usize;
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
    let top_k = 8usize;
    let n_ff = 256usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv_cnt += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen4-Metal-MS"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", n_trunk as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.expert_shared_feed_forward_length", n_ff as u32));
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
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 4]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.context_length", 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 2000u64;
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
    };
    let push_q8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: 8, bytes: q8_bytes(ne, *sd, scale) });
    };

    push_q8(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.5);
    push_f32(&mut tensors, &mut seed, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.1, 1.0);
    push_q8(&mut tensors, &mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 0.08);
    push_q8(&mut tensors, &mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 0.08);
    push_q8(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], 0.5);

    for il in 0..n_trunk {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_q8(&mut tensors, &mut seed, p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.08);
        push_q8(&mut tensors, &mut seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);
        if il == 0 {
            push_q8(&mut tensors, &mut seed, p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * nv) as u64], 0.1);
            push_f32(&mut tensors, &mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.2, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.1, 0.0);
            push_f32(&mut tensors, &mut seed, p("ssm_a"), vec![nv as u64], 0.05, -0.2);
            push_f32(&mut tensors, &mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], 0.12);
        } else {
            push_q8(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (2 * nh * hd) as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.12);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], 0.12);
            push_f32(&mut tensors, &mut seed, p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.12);
        }
        push_f32(&mut tensors, &mut seed, p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        push_q8(&mut tensors, &mut seed, p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.08);
        push_q8(&mut tensors, &mut seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 0.08);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.15, 0.0);
        push_q8(&mut tensors, &mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.12);
        push_q8(&mut tensors, &mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.12);
        push_q8(&mut tensors, &mut seed, p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], 0.12);
        push_f32(&mut tensors, &mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.2, 0.0);
        push_q8(&mut tensors, &mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff as u64], 0.12);
        push_q8(&mut tensors, &mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff as u64], 0.12);
        push_q8(&mut tensors, &mut seed, p("ffn_down_shexp.weight"), vec![n_ff as u64, n_embd as u64], 0.12);
    }
    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

#[test]
fn qwen35_dense_and_moe_multislot_matches_single_slot() -> Result<()> {
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    let tmp = std::env::temp_dir().join(format!("lunatic-q35-ms-metal-{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;

    for is_moe in [false, true] {
        let tag = if is_moe { "moe" } else { "dense" };
        let gguf_path = tmp.join(format!("toy-q35-{tag}.gguf"));
        build_qwen35_toy(&gguf_path, is_moe)?;
        let g = Gguf::open(&gguf_path)?;
        let sc_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 16384)?;
        let sc = Sidecar::open(&sc_path)?;
        let cfg = Qwen35Config::from_gguf(&g)?;

        let prompt_a: Vec<u32> = (1..=20).collect();
        let prompt_b: Vec<u32> = (40..=67).collect();
        let prompt_a2: Vec<u32> = prompt_a.iter().copied().chain([101, 102, 103, 104]).collect();

        // Single-slot baseline
        unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
        let mut s1 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 1, false)?;
        let run_single = |eng: &mut Qwen35Gpu, p: &[u32], steps: usize| -> Result<Vec<u32>> {
            eng.reset_state(&gpu)?;
            let mut out = Vec::with_capacity(steps);
            let (mut tok, _) = eng.prefill_fast(&gpu, p, false, false)?;
            out.push(tok);
            for step in 0..steps - 1 {
                tok = eng.step(&gpu, tok, (p.len() + step) as u32)?.0;
                out.push(tok);
            }
            Ok(out)
        };
        let ref_a = run_single(&mut s1, &prompt_a, 5)?;
        let ref_b = run_single(&mut s1, &prompt_b, 5)?;
        let ref_a2 = run_single(&mut s1, &prompt_a2, 4)?;
        drop(s1);

        // Multi-slot (4 slots, running B = 2 active rows inside the M = 8 recorded graph)
        unsafe { std::env::set_var("LUNATIC_SLOTS", "4") };
        let mut ms = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 8, false)?;
        assert_eq!(ms.n_conc_slots(), 4, "{tag}: expected 4 concurrent slots on macOS");

        let mut cur = ms.prefill_ragged_slots(&gpu, &[(0, &prompt_a), (1, &prompt_b)])?;
        let mut got_a = vec![cur[0]];
        let mut got_b = vec![cur[1]];
        for step in 0..4 {
            cur = ms.step_decode_slots(&gpu, &[0, 1], &cur, &[prompt_a.len() + step, prompt_b.len() + step])?;
            got_a.push(cur[0]);
            got_b.push(cur[1]);
        }
        assert_eq!(got_a, ref_a, "{tag}: slot 0 diverged from single-slot");
        assert_eq!(got_b, ref_b, "{tag}: slot 1 diverged from single-slot");

        // Per-slot prefix hint & Turn-2 reuse
        assert_eq!(ms.batched_slot_hint(&prompt_a2, &[0, 1, 2, 3]), Some(0), "{tag}: expected slot 0 hint");
        let t0 = ms.prefill_ragged_slots(&gpu, &[(0, &prompt_a2)])?[0];
        assert!(ms.last_batch_prefix_hit() >= prompt_a.len(), "{tag}: expected Turn-2 prefix hit");
        let mut got_a2 = vec![t0];
        let mut tok = t0;
        for step in 0..3 {
            tok = ms.step_decode_slots(&gpu, &[0], &[tok], &[prompt_a2.len() + step])?[0];
            got_a2.push(tok);
        }
        assert_eq!(got_a2, ref_a2, "{tag}: Turn-2 prefix-reused decode diverged");

        // Batched KV snapshot save & restore
        let snap = tmp.join(format!("q35-{tag}.kv"));
        ms.set_kv_snapshot(Some(snap.clone()), &gguf_path);
        assert!(ms.save_kv_snapshot(&gpu)?, "{tag}: save_kv_snapshot returned false");
        drop(ms);

        let mut ms2 = Qwen35Gpu::new(&g, &cfg, &sc, &gpu, 128, 8, false)?;
        ms2.set_kv_snapshot(Some(snap), &gguf_path);
        assert!(ms2.restore_kv_snapshot(&gpu)?, "{tag}: restore_kv_snapshot returned false");
        let prompt_a3: Vec<u32> = prompt_a2.iter().copied().chain([105, 106]).collect();
        assert_eq!(ms2.batched_slot_hint(&prompt_a3, &[0, 1, 2, 3]), Some(0), "{tag}: restored hint missing");
    }

    unsafe { std::env::remove_var("LUNATIC_SLOTS") };
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen4_multislot_matches_single_slot_and_handles_slots_above_max_lanes() -> Result<()> {
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    let tmp = std::env::temp_dir().join(format!("lunatic-q4-ms-metal-{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let gguf_path = tmp.join("toy-q4.gguf");
    build_qwen4exp_toy(&gguf_path)?;
    let g = Gguf::open(&gguf_path)?;
    let sc_path = gguf_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 16384)?;
    let sc = Sidecar::open(&sc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    let prompt_a: Vec<u32> = (1..=18).collect();
    let prompt_b: Vec<u32> = (30..=55).collect();
    let prompt_a2: Vec<u32> = prompt_a.iter().copied().chain([90, 91, 92, 93]).collect();

    // Single-slot baseline
    let mut s1 = Qwen4Gpu::new_with_lanes(&g, &cfg, &sc, &gpu, 128, 1, None, false, None, 1, 0)?;
    let run_single = |eng: &mut Qwen4Gpu, p: &[u32], steps: usize| -> Result<Vec<u32>> {
        eng.reset_state(&gpu)?;
        let mut out = Vec::with_capacity(steps);
        let (mut tok, _) = eng.prefill_fast(&gpu, p, false)?;
        out.push(tok);
        for step in 0..steps - 1 {
            tok = eng.step(&gpu, tok, (p.len() + step) as u32)?.0;
            out.push(tok);
        }
        Ok(out)
    };
    let ref_a = run_single(&mut s1, &prompt_a, 5)?;
    let ref_b = run_single(&mut s1, &prompt_b, 5)?;
    let ref_a2 = run_single(&mut s1, &prompt_a2, 4)?;
    drop(s1);

    // Multi-slot with lanes = 0 (M1-M4 / non-lanes fallback)
    let mut ms = Qwen4Gpu::new_with_lanes(&g, &cfg, &sc, &gpu, 128, 8, None, false, None, 4, 0)?;
    assert_eq!(ms.max_lanes(), 0);
    assert_eq!(ms.n_conc_slots(), 4, "Qwen4 expected 4 concurrent slots on macOS when lanes == 0");

    let mut cur = ms.prefill_ragged_slots(&gpu, &[(0, &prompt_a), (1, &prompt_b)])?;
    let mut got_a = vec![cur[0]];
    let mut got_b = vec![cur[1]];
    for step in 0..4 {
        cur = ms.step_decode_slots(&gpu, &[0, 1], &cur, &[prompt_a.len() + step, prompt_b.len() + step])?;
        got_a.push(cur[0]);
        got_b.push(cur[1]);
    }
    assert_eq!(got_a, ref_a, "Qwen4 slot 0 diverged from single-slot");
    assert_eq!(got_b, ref_b, "Qwen4 slot 1 diverged from single-slot");

    assert_eq!(ms.batched_slot_hint(&prompt_a2, &[0, 1, 2, 3]), Some(0));
    let t0 = ms.prefill_ragged_slots(&gpu, &[(0, &prompt_a2)])?[0];
    assert!(ms.last_batch_prefix_hit() >= prompt_a.len(), "Qwen4 expected Turn-2 prefix hit");
    let mut got_a2 = vec![t0];
    let mut tok = t0;
    for step in 0..3 {
        tok = ms.step_decode_slots(&gpu, &[0], &[tok], &[prompt_a2.len() + step])?[0];
        got_a2.push(tok);
    }
    assert_eq!(got_a2, ref_a2, "Qwen4 Turn-2 prefix-reused decode diverged");
    drop(ms);

    // slots = 6 (> MAX_LANES = 4) must select n_conc_slots = 6 and max_lanes = 0 even if lanes arg > 0.
    let ms6 = Qwen4Gpu::new_with_lanes(&g, &cfg, &sc, &gpu, 128, 8, None, false, None, 6, 6)?;
    assert_eq!(ms6.max_lanes(), 0);
    assert_eq!(ms6.n_conc_slots(), 6);
    drop(ms6);

    // Regression: batch_m = 16 (e.g. M5+ with DFlash-2 or --n-draft 15) + b = 5 active slots must
    // select cmd_m8 instead of falling through to m_graph = 16 and panicking on frame[24 + 8].
    let mut ms16 = Qwen4Gpu::new_with_lanes(&g, &cfg, &sc, &gpu, 128, 16, None, false, None, 6, 0)?;
    assert_eq!(ms16.n_conc_slots(), 6);
    let p_list: Vec<Vec<u32>> = (0..5u32).map(|k| (1 + k * 5..=16 + k * 5).collect()).collect();
    let reqs: Vec<(usize, &[u32])> = p_list.iter().enumerate().map(|(i, p)| (i, p.as_slice())).collect();
    let toks = ms16.prefill_ragged_slots(&gpu, &reqs)?;
    let positions: Vec<usize> = p_list.iter().map(|p| p.len()).collect();
    let next = ms16.step_decode_slots(&gpu, &[0, 1, 2, 3, 4], &toks, &positions)?;
    assert_eq!(next.len(), 5);

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen35_metal_engine_kv_snapshot_round_trip_dense_and_hunyuan() -> Result<()> {
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    let tmp = std::env::temp_dir().join(format!("lunatic-q35m-kvsnap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    // 1. Dense Qwen3.5 (`Qwen35MetalEngine`) bank + anchor KV snapshot round-trip.
    {
        let gguf_path = tmp.join("toy-q35-metal.gguf");
        build_qwen35_toy(&gguf_path, false)?;
        let g = Gguf::open(&gguf_path)?;
        let sc_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 16384)?;
        let sc = Sidecar::open(&sc_path)?;
        let snap = tmp.join("q35-metal.kv");

        let prefix: Vec<u32> = (1..=24).cycle().take(1_040).collect();
        let full: Vec<u32> = prefix.iter().copied().chain([25, 26, 27, 28]).collect();
        let ctx = 1_053; // Two complete backup pages and a partial tail.

        let mut e1 = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, ctx, None, false)?;
        e1.set_kv_snapshot(Some(snap.clone()), &gguf_path);
        let _ = e1.eval_logits(&gpu, &g, &prefix)?;
        assert!(e1.save_kv_snapshot(&gpu)?, "dense qwen35 save_kv_snapshot returned false");
        let (ref_logits, _) = e1.eval_logits(&gpu, &g, &full)?;
        drop(e1);

        let mut e2 = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, ctx, None, false)?;
        e2.set_kv_snapshot(Some(snap.clone()), &gguf_path);
        assert!(e2.restore_kv_snapshot(&gpu)?, "dense qwen35 restore_kv_snapshot returned false");
        assert_eq!(e2.reusable_prefix_len(&full), prefix.len());
        let (got_logits, hit) = e2.eval_logits(&gpu, &g, &full)?;
        assert_eq!(hit, prefix.len(), "expected prefix hit after restore");
        let max_diff = ref_logits.iter().zip(&got_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "dense qwen35 kv_snapshot max_diff={max_diff}");
        drop(e2);

        // Mismatched ctx and corrupt file rejected cleanly.
        let mut e_ctx = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, ctx + 1, None, false)?;
        e_ctx.set_kv_snapshot(Some(snap.clone()), &gguf_path);
        assert!(!e_ctx.restore_kv_snapshot(&gpu)?);
        let mut bad = std::fs::read(&snap)?;
        bad[0] ^= 0xff;
        std::fs::write(&snap, &bad)?;
        let mut e_bad = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, ctx, None, false)?;
        e_bad.set_kv_snapshot(Some(snap), &gguf_path);
        assert!(!e_bad.restore_kv_snapshot(&gpu)?);
    }

    // 2. Hy-MT3 (`cfg.hunyuan = true` live-KV path on `Qwen35MetalEngine`) snapshot round-trip.
    // (`Config::from_gguf_hunyuan` pins the full 1.8B 32L/120818-vocab geometry, so we test the
    // `cfg.hunyuan` live-KV save/restore path on a tiny 2L all-attention GGUF with `cfg.hunyuan = true`.)
    {
        let gguf_path = tmp.join("toy-hunyuan-metal.gguf");
        let n_embd = 256usize;
        let vocab = 256usize;
        let n_layer = 2usize;
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 128usize;
        let n_ff = 256usize;
        let mut kv = Vec::new();
        let mut n_kv_cnt = 0u64;
        macro_rules! kv {
            ($e:expr) => {{
                $e;
                n_kv_cnt += 1;
            }};
        }
        kv!(put_kv_str(&mut kv, "general.architecture", "qwen35"));
        kv!(put_kv_str(&mut kv, "general.name", "Toy-Hy-MT3-Metal"));
        kv!(put_kv_u32(&mut kv, "qwen35.block_count", n_layer as u32));
        kv!(put_kv_u32(&mut kv, "qwen35.embedding_length", n_embd as u32));
        kv!(put_kv_u32(&mut kv, "qwen35.feed_forward_length", n_ff as u32));
        kv!(put_kv_u32(&mut kv, "qwen35.attention.head_count", nh as u32));
        kv!(put_kv_u32(&mut kv, "qwen35.attention.head_count_kv", nkv as u32));
        kv!(put_kv_u32(&mut kv, "qwen35.attention.key_length", hd as u32));
        kv!(put_kv_u32(&mut kv, "qwen35.attention.value_length", hd as u32));
        kv!(put_kv_f32(&mut kv, "qwen35.attention.layer_norm_rms_epsilon", 1e-5));
        kv!(put_kv_u32(&mut kv, "qwen35.full_attention_interval", 1));
        kv!(put_kv_u32(&mut kv, "qwen35.rope.dimension_count", 64));
        kv!(put_kv_f32(&mut kv, "qwen35.rope.freq_base", 10_000.0));
        kv!(put_kv_u32(&mut kv, "qwen35.ssm.inner_size", 512));
        kv!(put_kv_u32(&mut kv, "qwen35.ssm.state_size", 128));
        kv!(put_kv_u32(&mut kv, "qwen35.ssm.conv_kernel", 4));
        kv!(put_kv_u32(&mut kv, "qwen35.ssm.group_count", 2));
        kv!(put_kv_u32(&mut kv, "qwen35.ssm.time_step_rank", 4));
        kv!(put_kv_u32(&mut kv, "qwen35.context_length", 512));

        let mut tensors = Vec::<TensorDef>::new();
        let mut seed = 4100u64;
        let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
            let ne: usize = dims.iter().product::<u64>() as usize;
            *sd += 1;
            ts.push(TensorDef { name, dims, ty: 0, bytes: f32_bytes(ne, *sd, scale, bias) });
        };
        let push_q8 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32| {
            let ne: usize = dims.iter().product::<u64>() as usize;
            *sd += 1;
            ts.push(TensorDef { name, dims, ty: 8, bytes: q8_bytes(ne, *sd, scale) });
        };
        push_q8(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.5);
        push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
        push_q8(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], 0.5);
        for il in 0..n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (2 * nh * hd) as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.12);
            push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            push_q8(&mut tensors, &mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 0.12);
            push_q8(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 0.12);
        }
        write_gguf(&gguf_path, &kv, n_kv_cnt, &tensors)?;
        let g = Gguf::open(&gguf_path)?;
        let sc_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 16384)?;
        let sc = Sidecar::open(&sc_path)?;
        let snap = tmp.join("hy-metal.kv");

        let prefix: Vec<u32> = (1..=20).collect();
        let full: Vec<u32> = prefix.iter().copied().chain([21, 22, 23, 24]).collect();

        let mut e1 = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, 128, None, false)?;
        e1.cfg.hunyuan = true;
        e1.set_kv_snapshot(Some(snap.clone()), &gguf_path);
        let _ = e1.eval_logits(&gpu, &g, &prefix)?;
        assert!(e1.save_kv_snapshot(&gpu)?, "hunyuan save_kv_snapshot returned false");
        let (ref_logits, _) = e1.eval_logits(&gpu, &g, &full)?;
        drop(e1);

        let mut e2 = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, 128, None, false)?;
        e2.cfg.hunyuan = true;
        e2.set_kv_snapshot(Some(snap.clone()), &gguf_path);
        assert!(e2.restore_kv_snapshot(&gpu)?, "hunyuan restore_kv_snapshot returned false");
        assert_eq!(e2.reusable_prefix_len(&full), prefix.len());
        let (got_logits, hit) = e2.eval_logits(&gpu, &g, &full)?;
        assert_eq!(hit, prefix.len(), "hunyuan expected prefix hit after restore");
        let max_diff = ref_logits.iter().zip(&got_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "hunyuan kv_snapshot max_diff={max_diff}");
        drop(e2);

        // Non-hunyuan engine must reject hunyuan snapshot header.
        let mut e_wrong = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, 128, None, false)?;
        e_wrong.set_kv_snapshot(Some(snap.clone()), &gguf_path);
        assert!(!e_wrong.restore_kv_snapshot(&gpu)?);

        let mut bad = std::fs::read(&snap)?;
        bad[0] ^= 0xff;
        std::fs::write(&snap, &bad)?;
        let mut e_bad = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, 128, None, false)?;
        e_bad.cfg.hunyuan = true;
        e_bad.set_kv_snapshot(Some(snap), &gguf_path);
        assert!(!e_bad.restore_kv_snapshot(&gpu)?);
    }

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
