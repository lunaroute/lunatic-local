#![cfg(feature = "vulkan")]
//! End-to-end GPU parity & profile persistence tests for NVMe MoE expert streaming (`.moe.qsc` v2 + `<model>.moe.prof`)
//! across `Qwen4Gpu` (`qwen4exp` mixed `Q4_K`+`Q6_K`) and `Qwen35Gpu` (`qwen35moe`).

use anyhow::Result;
use gguf::Gguf;
use half::f16;
use model::qwen35::Qwen35Config;
use model::qwen35_gpu::Qwen35Gpu;
use model::qwen4::Qwen4Config;
use model::qwen4_gpu::Qwen4Gpu;
use sidecar::{MoeBundleOpts, Sidecar};
use std::path::{Path, PathBuf};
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

fn pack_bf16(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = ((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn pack_q5_0(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((vals.len() / 32) * 22);
    for blk in vals.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_h = f16::from_f32(amax / 16.0);
        let d = d_h.to_f32();
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_h.to_le_bytes());
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for j in 0..16 {
            let q0 = ((blk[j] * inv) + 16.5).floor().clamp(0.0, 31.0) as u8;
            let q1 = ((blk[j + 16] * inv) + 16.5).floor().clamp(0.0, 31.0) as u8;
            qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            qh |= u32::from((q0 >> 4) & 1) << j;
            qh |= u32::from((q1 >> 4) & 1) << (j + 16);
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

fn pack_q8_0(n_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    let nb = n_elems / 32;
    let mut out = vec![0u8; nb * 34];
    let mut s = seed | 1;
    for b in 0..nb {
        let off = b * 34;
        let d = f16::from_f32(scale * 0.05).to_le_bytes();
        out[off..off + 2].copy_from_slice(&d);
        for j in 2..34 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out[off + j] = (((s >> 24) as i8) / 2) as u8;
        }
    }
    out
}

fn pack_q4_k(n_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    let nb = n_elems / 256;
    let mut out = vec![0u8; nb * 144];
    let mut s = seed | 1;
    for b in 0..nb {
        let off = b * 144;
        let d = f16::from_f32(scale * 0.08).to_le_bytes();
        let dm = f16::from_f32(scale * 0.04).to_le_bytes();
        out[off..off + 2].copy_from_slice(&d);
        out[off + 2..off + 4].copy_from_slice(&dm);
        for j in 4..144 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out[off + j] = if j < 16 { ((s >> 24) as u8) & 0x1F } else { (s >> 24) as u8 };
        }
    }
    out
}

fn pack_q6_k(n_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    let nb = n_elems / 256;
    let mut out = vec![0u8; nb * 210];
    let mut s = seed | 1;
    for b in 0..nb {
        let off = b * 210;
        for j in 0..192 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out[off + j] = (s >> 24) as u8;
        }
        for j in 192..208 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out[off + j] = (((s >> 24) as i8) / 8) as u8;
        }
        let d = f16::from_f32(scale * 0.04).to_le_bytes();
        out[off + 208..off + 210].copy_from_slice(&d);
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

fn build_toy_qwen4_moe(dir: &Path) -> Result<PathBuf> {
    build_toy_qwen4_moe_ex(dir, 16, 256)
}

fn build_toy_qwen4_moe_ex(dir: &Path, n_exp: usize, n_ff: usize) -> Result<PathBuf> {
    let n_embd = 256usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd;
    let lr = 256usize;
    let vocab = 256usize;
    let block_count = 3usize;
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
    let top_k = 4usize;
    let n_ff_sh = 256usize;
    let ple_n_heads = 8usize;
    let ple_hd = 32usize;
    let ple_emb_dim = ple_n_heads * ple_hd;
    let ple_head_vocabs = [29u64, 31, 37, 41, 43, 47, 53, 59];
    let mut ple_head_offs = [0u64; 8];
    let mut running = 0u64;
    for i in 0..8 {
        ple_head_offs[i] = running;
        running += ple_head_vocabs[i];
    }
    let ple_total_rows = running as usize;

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
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 0));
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
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 4]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[1]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.ngram_size", 3));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.heads_per_ngram", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length_per_layer_input", ple_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.eos_token_id", 1));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[17, 31, 53]));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &ple_head_offs));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocabs));
    kv!(put_kv_u32(&mut kv, "qwen4exp.context_length", 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 100u64;
    fn push_f32(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        let vals: Vec<f32> = gen_f32(ne, *seed, scale).into_iter().map(|v| v + bias).collect();
        tensors.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    }
    fn push_bf16(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        tensors.push(TensorDef { name, dims, ty: 30, bytes: pack_bf16(&gen_f32(ne, *seed, scale)) });
    }
    fn push_q4k(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        tensors.push(TensorDef { name, dims, ty: 12, bytes: pack_q4_k(ne, *seed, scale) });
    }
    fn push_q6k(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        tensors.push(TensorDef { name, dims, ty: 14, bytes: pack_q6_k(ne, *seed, scale) });
    }
    macro_rules! add_f32 { ($n:expr, $d:expr, $s:expr, $b:expr) => { push_f32(&mut tensors, &mut seed, $n, $d, $s, $b) }; }
    macro_rules! add_bf16 { ($n:expr, $d:expr, $s:expr) => { push_bf16(&mut tensors, &mut seed, $n, $d, $s) }; }
    macro_rules! add_q4k { ($n:expr, $d:expr, $s:expr) => { push_q4k(&mut tensors, &mut seed, $n, $d, $s) }; }
    macro_rules! add_q6k { ($n:expr, $d:expr, $s:expr) => { push_q6k(&mut tensors, &mut seed, $n, $d, $s) }; }

    add_q4k!("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.35);
    add_f32!("output_hc_norm.weight".into(), vec![hc_dim as u64], 0.15, 1.0);
    add_bf16!("output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 0.05);
    add_bf16!("output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 0.05);
    add_q6k!("output.weight".into(), vec![n_embd as u64, vocab as u64], 0.15);

    let ple_vals = gen_f32(ple_total_rows * ple_hd, 9999, 0.25);
    tensors.push(TensorDef {
        name: "per_layer_token_embd.weight".into(),
        dims: vec![ple_hd as u64, ple_total_rows as u64],
        ty: 6,
        bytes: pack_q5_0(&ple_vals),
    });

    for il in 0..block_count {
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            add_q4k!(p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], 0.08);
            add_q4k!(p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], 0.08);
            add_f32!(p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_f32!(p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_f32!(p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_bf16!(p("ple_conv1d.weight"), vec![4, hc_dim as u64], 0.12);
        }
        add_f32!(p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        add_bf16!(p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.05);
        add_bf16!(p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], 0.05);

        if il < 2 {
            add_q4k!(p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], 0.06);
            add_bf16!(p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * nv) as u64], 0.08);
            add_f32!(p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.12, 0.0);
            add_f32!(p("ssm_dt.bias"), vec![nv as u64], 0.2, -0.5);
            add_f32!(p("ssm_a"), vec![nv as u64], 0.1, -0.4);
            add_f32!(p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0);
            add_q4k!(p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], 0.06);
        } else {
            add_q4k!(p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], 0.05);
            add_q4k!(p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.05);
            add_q6k!(p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.05);
            add_f32!(p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            add_f32!(p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            add_bf16!(p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], 0.05);
            add_bf16!(p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], 0.05);
            add_f32!(p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            add_f32!(p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0);
            add_q4k!(p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.05);
        }

        add_f32!(p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        add_bf16!(p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.05);
        add_bf16!(p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 0.05);

        add_f32!(p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.25, 0.0);
        add_q4k!(p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.06);
        add_q4k!(p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.06);
        if il % 2 == 0 {
            add_q6k!(p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], 0.06);
            add_q6k!(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], 0.06);
        } else {
            add_q4k!(p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], 0.06);
            add_q4k!(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], 0.06);
        }
        add_f32!(p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        add_q4k!(p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
        add_q4k!(p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
    }

    let path = dir.join("Qwen4-Stream-Toy.gguf");
    write_gguf(&path, &kv, n_kv, &tensors)?;
    Ok(path)
}

fn build_toy_qwen35_moe(dir: &Path) -> Result<PathBuf> {
    build_toy_qwen35_moe_ex(dir, 16, 256)
}

fn build_toy_qwen35_moe_mtp(dir: &Path) -> Result<PathBuf> {
    build_toy_qwen35_moe_impl(dir, 16, 256, true)
}

fn build_toy_qwen35_moe_ex(dir: &Path, n_exp: usize, n_ff_exp: usize) -> Result<PathBuf> {
    build_toy_qwen35_moe_impl(dir, n_exp, n_ff_exp, false)
}

fn build_toy_qwen35_moe_impl(dir: &Path, n_exp: usize, n_ff_exp: usize, with_mtp: bool) -> Result<PathBuf> {
    let n_embd = 256usize;
    let vocab = 256usize;
    let n_layer = 2usize;
    let block_count = n_layer + usize::from(with_mtp);
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let dt_rank = 4usize;
    let d_state = 128usize;
    let d_inner = dt_rank * d_state;
    let n_group = 2usize;
    let conv_dim = d_inner + 2 * n_group * d_state;
    let top_k = 4usize;
    let n_ff_sh = 256usize;

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv {
        ($e:expr) => {{
            $e;
            n_kv += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen35moe"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen35-MoE-Stream"));
    kv!(put_kv_u32(&mut kv, "qwen35moe.block_count", block_count as u32));
    if with_mtp {
        kv!(put_kv_u32(&mut kv, "qwen35moe.nextn_predict_layers", 1));
    }
    kv!(put_kv_u32(&mut kv, "qwen35moe.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.feed_forward_length", n_ff_sh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_feed_forward_length", n_ff_exp as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_shared_feed_forward_length", n_ff_sh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_count", n_exp as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.expert_used_count", top_k as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "qwen35moe.rope.dimension_count", 64));
    kv!(put_kv_f32(&mut kv, "qwen35moe.rope.freq_base", 1_000_000.0));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.state_size", d_state as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.group_count", n_group as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.time_step_rank", dt_rank as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.ssm.inner_size", d_inner as u32));
    kv!(put_kv_u32(&mut kv, "qwen35moe.full_attention_interval", 2));
    kv!(put_kv_u32(&mut kv, "qwen35moe.context_length", 512));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 500u64;
    fn push35_f32(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        let vals: Vec<f32> = gen_f32(ne, *seed, scale).into_iter().map(|v| v + bias).collect();
        tensors.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    }
    fn push35_q8(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        tensors.push(TensorDef { name, dims, ty: 8, bytes: pack_q8_0(ne, *seed, scale) });
    }
    fn push35_q4k(tensors: &mut Vec<TensorDef>, seed: &mut u64, name: String, dims: Vec<u64>, scale: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *seed += 1;
        tensors.push(TensorDef { name, dims, ty: 12, bytes: pack_q4_k(ne, *seed, scale) });
    }
    macro_rules! add_f32 { ($n:expr, $d:expr, $s:expr, $b:expr) => { push35_f32(&mut tensors, &mut seed, $n, $d, $s, $b) }; }
    macro_rules! add_q8 { ($n:expr, $d:expr, $s:expr) => { push35_q8(&mut tensors, &mut seed, $n, $d, $s) }; }
    macro_rules! add_q4k { ($n:expr, $d:expr, $s:expr) => { push35_q4k(&mut tensors, &mut seed, $n, $d, $s) }; }

    add_q8!("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.3);
    add_f32!("output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    add_q4k!("output.weight".into(), vec![n_embd as u64, vocab as u64], 0.15);

    for il in 0..block_count {
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == n_layer && with_mtp {
            add_f32!(p("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0);
            add_f32!(p("nextn.hnorm.weight"), vec![n_embd as u64], 0.1, 1.0);
            add_q4k!(p("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], 0.06);
            add_f32!(p("nextn.shared_head_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        }
        add_f32!(p("attn_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        if il == 0 {
            add_q4k!(p("attn_qkv.weight"), vec![n_embd as u64, conv_dim as u64], 0.06);
            add_q4k!(p("attn_gate.weight"), vec![n_embd as u64, d_inner as u64], 0.06);
            add_q8!(p("ssm_beta.weight"), vec![n_embd as u64, dt_rank as u64], 0.08);
            add_q8!(p("ssm_alpha.weight"), vec![n_embd as u64, dt_rank as u64], 0.08);
            add_f32!(p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.2, 0.0);
            add_f32!(p("ssm_dt.bias"), vec![dt_rank as u64], 0.2, -0.5);
            add_f32!(p("ssm_a"), vec![dt_rank as u64], 0.1, -0.5);
            add_f32!(p("ssm_norm.weight"), vec![d_state as u64], 0.1, 1.0);
            add_q4k!(p("ssm_out.weight"), vec![d_inner as u64, n_embd as u64], 0.06);
        } else {
            add_q4k!(p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], 0.05);
            add_q8!(p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.05);
            add_q8!(p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], 0.05);
            add_f32!(p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
            add_f32!(p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
            add_q4k!(p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.05);
        }
        add_f32!(p("post_attention_norm.weight"), vec![n_embd as u64], 0.1, 1.0);
        add_q8!(p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.25);
        add_f32!(p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        add_q4k!(p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], 0.06);
        add_q4k!(p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], 0.06);
        add_q4k!(p("ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], 0.06);
        add_q4k!(p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
        add_q4k!(p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
        add_q4k!(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], 0.06);
    }

    let path = dir.join("Qwen35-MoE-Stream-Toy.gguf");
    write_gguf(&path, &kv, n_kv, &tensors)?;
    Ok(path)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn compact_q6kp_build_peak() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("q6.gguf");
    let mut kv = vec![];
    put_kv_str(&mut kv, "general.architecture", "qwen35moe");
    write_gguf(&path, &kv, 1, &[
        TensorDef { name: "output.weight".into(), dims: vec![256, 16384], ty: 14, bytes: vec![0; 210 * 16384] },
        TensorDef { name: "blk.0.ffn_gate_up_exps.weight".into(), dims: vec![256, 512, 2], ty: 12, bytes: vec![0; 144 * 1024] },
        TensorDef { name: "blk.0.ffn_down_exps.weight".into(), dims: vec![256, 256, 2], ty: 12, bytes: vec![0; 144 * 512] },
    ])?;
    let g = Gguf::open(&path)?;
    let plan = sidecar::plan_moe_streaming(&g, 16384, &MoeBundleOpts { direct_gguf: true, ..Default::default() })?;
    let out = &plan.header.tensors[0];
    assert!(out.name.ends_with(".q6kp"));
    assert!(plan.peak_scratch_bytes >= 3 * out.codes_len + out.params_len);
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn qwen35_moe_streaming_mtp_parity() -> Result<()> {
    use model::moe_stream::{MoeStreamMode, linux::{Feature, LoadRequest, open_planned_sidecar, plan_load}, plan::PoolBudget};
    let Ok(gpu) = Gpu::new() else { return Ok(()); };
    if !gpu.is_integrated() { return Ok(()); }
    let tmp = tempfile::tempdir()?;
    let path = build_toy_qwen35_moe_mtp(tmp.path())?;
    let g = Gguf::open(&path)?;
    let cfg = Qwen35Config::from_gguf(&g)?;
    assert!(cfg.has_mtp_block());
    let mut req = LoadRequest::from_env(128, 1, 2)?;
    req.mode = MoeStreamMode::On;
    req.pool = Some(PoolBudget::SlotsPerClass(16));
    req.mtp = true;
    req.draft = Feature { bytes: 1 << 20, required: true };
    let plan = plan_load(&g, &gpu, &req)?;
    assert!(plan.pool.is_some() && plan.draft, "streaming plan must keep MTP");
    let sc = open_planned_sidecar(&g, &plan)?;
    let mut model = Qwen35Gpu::new_planned(&g, &cfg, &sc, &gpu, 128, 2, true, None, Some(&plan))?;
    assert!(model.has_mtp, "streaming Qwen35 MoE must load MTP");
    let prompt = [3u32, 17, 42, 99, 7, 128, 4, 55];
    let mut mtp = Vec::new();
    model.generate_stream_mtp(&gpu, &prompt, 6, 1, &mut |t| { mtp.push(t); mtp.len() < 6 })?;
    model.reset_state(&gpu)?;
    let mut plain = Vec::new();
    model.generate_stream(&gpu, &prompt, 6, None, &mut |t| { plain.push(t); plain.len() < 6 })?;
    assert_eq!(mtp.len(), 6);
    assert_eq!(mtp, plain, "streaming MTP diverged from plain M=1");
    Ok(())
}

#[test]
fn moe_plan_keeps_mtp_layer_experts_resident() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("mtp.gguf");
    let mut kv = vec![];
    put_kv_str(&mut kv, "general.architecture", "qwen35moe");
    put_kv_u32(&mut kv, "qwen35moe.block_count", 3);
    put_kv_u32(&mut kv, "qwen35moe.nextn_predict_layers", 1);
    let exps = |il: u32| {
        ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].map(|n| TensorDef {
            name: format!("blk.{il}.{n}"),
            dims: vec![256, 256, 2],
            ty: 12,
            bytes: vec![0; 144 * 512],
        })
    };
    let mut tensors = Vec::new();
    for il in 0..3 {
        tensors.extend(exps(il));
    }
    write_gguf(&path, &kv, 3, &tensors)?;
    let g = Gguf::open(&path)?;
    let plan = sidecar::plan_moe_streaming(&g, 16384, &MoeBundleOpts { direct_gguf: true, ..Default::default() })?;
    let layers: Vec<u32> = plan.header.bundles.iter().map(|b| b.layer_idx).collect();
    assert_eq!(layers, [0, 1], "MTP layer 2 experts must not be streamed");
    assert!(plan.header.tensors.iter().any(|t| t.name == "blk.2.ffn_down_exps.weight"));
    let (trunk, routed) = model::moe_stream::split_gguf_moe_bytes(&g);
    assert!(trunk >= 144 * 512 * 3 && routed == 144 * 512 * 6);
    Ok(())
}

#[test]
fn compact_retains_secondary_gguf_after_replacement() -> Result<()> {
    use model::moe_stream::HostEmbTable;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy-00001-of-00002.gguf");
    let shard = tmp.path().join("toy-00002-of-00002.gguf");
    std::fs::rename(build_toy_qwen35_moe(tmp.path())?, &path)?;
    let tensor = |b| TensorDef { name: "secondary.weight".into(), dims: vec![8], ty: 0, bytes: vec![b; 32] };
    write_gguf(&shard, &[], 0, &[tensor(13)])?;
    let g = Gguf::open(&path)?;
    let other = tmp.path().join("replacement");
    write_gguf(&other, &[], 0, &[tensor(42)])?;
    std::fs::rename(other, &shard)?;
    let emb = HostEmbTable::load(&g, "secondary.weight", true)?;
    assert_eq!(emb.as_bytes(), &[13; 32]);
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn resident_mtp_geometry() -> Result<()> {
    use model::moe_stream::{MoeStreamMode, linux::{Feature, LoadRequest, plan_load}};
    let Ok(mut gpu) = Gpu::new() else { return Ok(()) };
    if !gpu.is_integrated() { return Ok(()) }
    let tmp = tempfile::tempdir()?;
    for q4 in [false, true] {
        let path = if q4 { build_toy_qwen4_moe(tmp.path())? } else { build_toy_qwen35_moe(tmp.path())? };
        let g = Gguf::open(&path)?;
        let attn = if q4 { model::qwen4::Qwen4Config::from_gguf(&g)?.n_qsa_layers() }
            else { model::qwen35::Qwen35Config::from_gguf(&g)?.n_attn() };
        let mut r = LoadRequest::from_env(4096, 1, if q4 { 8 } else { 1 })?;
        r.mode = MoeStreamMode::Off;
        let per_layer = r.ctx * 4 * if q4 { 512 } else { 272 };
        gpu.props.limits.max_storage_buffer_range = attn * per_layer;
        let base = plan_load(&g, &gpu, &r)?.non_pool;
        r.mtp = true;
        if !q4 { r.width = 2; }
        r.draft = Feature { bytes: 1, required: true };
        assert!(plan_load(&g, &gpu, &r).is_err(), "MTP KV exceeds the descriptor (q4={q4})");
        r.draft.required = false;
        let omitted = plan_load(&g, &gpu, &r)?;
        assert!(!omitted.draft && !omitted.omissions.is_empty());
        assert_eq!(base, omitted.non_pool);
        gpu.props.limits.max_storage_buffer_range += per_layer;
        let active = plan_load(&g, &gpu, &r)?;
        assert!(active.draft && active.non_pool > base + per_layer as u64 + 1);
        // Streaming mode allows MTP now; an oversized automatic MTP request still falls back to no draft.
        r.mode = MoeStreamMode::On;
        r.pool = Some(model::moe_stream::plan::PoolBudget::SlotsPerClass(64));
        r.draft = Feature { bytes: 64 << 20, required: true };
        let streamed = plan_load(&g, &gpu, &r)?;
        assert!(streamed.pool.is_some() && streamed.draft, "streaming MTP must be planned (q4={q4})");
        assert!(streamed.summary().contains("+mtp"), "{}", streamed.summary());
        r.draft.required = false;
        let huge = plan_load(&g, &gpu, &LoadRequest {
            draft: Feature { bytes: 1 << 60, required: false },
            ..r
        })?;
        assert!(huge.pool.is_some() && !huge.draft);
        assert!(!huge.summary().contains("+mtp"), "{}", huge.summary());
        assert!(huge.omissions.iter().any(|s| s.contains("MTP")), "omissions: {:?}", huge.omissions);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn planned_layout_rejects_changed_scale_pinning() -> Result<()> {
    use model::moe_stream::{MoeStreamMode, linux::{LoadRequest, open_planned_sidecar, plan_load}};
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    if !gpu.is_integrated() { return Ok(()) }
    let tmp = tempfile::tempdir()?;
    let path = build_toy_qwen35_moe(tmp.path())?;
    let g = Gguf::open(&path)?;
    let sp = sidecar::moe_sidecar_path(&path);
    let build = |pin| sidecar::build_moe_streaming(&g, &sp, 16384, MoeBundleOpts {
        pin_params: Some(pin), direct_gguf: false, ..Default::default()
    });
    build(false)?;
    let mut request = LoadRequest::from_env(256, 1, 1)?;
    request.mode = MoeStreamMode::On;
    let plan = plan_load(&g, &gpu, &request)?;
    open_planned_sidecar(&g, &plan)?;
    build(true)?;
    assert!(open_planned_sidecar(&g, &plan).is_err(), "accepted unbudgeted pinned scales");
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn moe_stage_wrap() -> Result<()> {
    use model::moe_stream::{ModelMoeStreamer, PrefillMoeSource};
    if std::env::var("LUNATIC_MOE_FORCE_FULL_PF").as_deref() != Ok("1") {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--nocapture", "--exact", "moe_stage_wrap"])
            .env("LUNATIC_MOE_FORCE_FULL_PF", "1").status()?;
        assert!(status.success());
        return Ok(());
    }
    let Ok(gpu) = Gpu::new() else { eprintln!("skipping: no Vulkan GPU"); return Ok(()) };
    if !gpu.is_integrated() { eprintln!("skipping: not UMA"); return Ok(()); }
    let tmp = tempfile::tempdir()?;
    let path = build_toy_qwen4_moe(tmp.path())?;
    let g = Gguf::open(&path)?;
    let sp = sidecar::moe_sidecar_path(&path);
    sidecar::build_moe_streaming(&g, &sp, 16384, MoeBundleOpts::default())?;
    let sc = Sidecar::open(&sp)?;
    let mut keep = vec![gpu.alloc(16)?];
    let mut streamer = ModelMoeStreamer::new(&gpu, &g, &sc, &mut keep, 0, 3, 4, 1, 0, None)?;
    let mut table = vec![16u32];
    for eid in 0..16 { table.extend([eid, eid, 1]); }
    let ttab = gpu.alloc(256)?;
    let out = gpu.alloc_readback(256)?;
    let stages = streamer.layer_bindings(0).w13.stage_ci;
    let mut first = [0u8; 64];
    for fail in [true, false] {
        gpu.write_buf(&ttab, bytemuck::cast_slice(&table))?;
        let mut events = vec![];
        let result = streamer.run_prefill_layer_pipelined(&gpu, &keep, &ttab, 0, 40, |gpu, source, _| {
            events.push(source);
            let mut current = [0u8; 64];
            gpu.read_buf(&keep[stages[0]], &mut current)?;
            match events.len() {
                1 => first = current,
                2 => assert_eq!(first, current, "refill A started before retiring A and submitting B"),
                3 => assert_ne!(first, current, "stage A was not refilled"),
                _ => unreachable!(),
            }
            if fail && events.len() == 2 { anyhow::bail!("cancelled stage"); }
            // SAFETY: both buffers outlive the prefill call, which drains each consumer.
            let tk = unsafe { gpu.run_items_async(&[vk::Item::Copy(&ttab, 0, &out, 0, 256)])? };
            assert!(tk.0 != 0, "stage submission was synchronous");
            Ok(tk)
        });
        if fail { assert!(result.unwrap_err().to_string().contains("cancelled stage")); }
        else {
            result?;
            assert_eq!(events, [PrefillMoeSource::Stage(0), PrefillMoeSource::Stage(1), PrefillMoeSource::Stage(0)]);
        }
    }
    // Buffered reads can fail synchronously before a ticket exists.
    std::fs::OpenOptions::new().write(true).open(&sp)?.set_len(sc.bundles()[0].file_off)?;
    gpu.write_buf(&ttab, bytemuck::cast_slice(&table))?;
    assert!(streamer.run_prefill_layer_pipelined(&gpu, &keep, &ttab, 0, 40, |_, _, _| unreachable!()).is_err());
    gpu.write_buf(&ttab, &[0; 4])?;
    let retry = streamer.run_prefill_layer_pipelined(&gpu, &keep, &ttab, 0, 40, |_, _, _| unreachable!());
    assert!(retry.unwrap_err().to_string().contains("reload required"));
    assert!(streamer.flush_profile().is_err());
    Ok(())
}

macro_rules! check_segmented_stream {
    ($gpu:ident, $stream:ident, $oracle:ident, $prefix:expr) => {{
        let prefix: &[u32] = $prefix;
        let short = &[2, 8, 15][..];
        let long = &[1, 2, 3, 4, 5, 6, 7, 8][..];
        $stream.set_prefill_chunk_cap(Some(prefix.len()));
        $oracle.set_prefill_chunk_cap(Some(prefix.len()));
        $stream.reset_state(&$gpu)?;
        $oracle.reset_state(&$gpu)?;
        let suffixes = [short, long, long, short];
        let (baseline, _) = $oracle.eval_logits_batch(&$gpu, prefix, &suffixes)?;
        let (fwd, _) = $stream.eval_logits_batch(&$gpu, prefix, &suffixes)?;
        let (rev, _) = $stream.eval_logits_batch(&$gpu, prefix, &[long, short])?;
        assert_eq!(fwd[0], fwd[3]);
        assert_eq!(fwd[1], fwd[2]);
        assert_eq!(fwd[0], rev[1]);
        assert_eq!(fwd[1], rev[0]);
        for ((suffix, got), resident) in suffixes.iter().zip(&fwd).zip(&baseline) {
            assert!(max_abs_diff(resident, got) < 1e-5);
            let full = [prefix, *suffix].concat();
            $oracle.reset_state(&$gpu)?;
            $stream.reset_state(&$gpu)?;
            let (expected, _) = $oracle.eval_logits(&$gpu, &full)?;
            let (sequential, _) = $stream.eval_logits(&$gpu, &full)?;
            assert!(max_abs_diff(&expected, &sequential) < 1e-3);
            // Qwen4 executes a short tail with M=1 GEMV, not the segmented cooperative matrix.
            if suffix.len() >= 8 {
                assert!(max_abs_diff(&expected, got) < 1e-3);
            }
        }
        assert!($stream.eval_logits_batch(&$gpu, prefix, &[])?.0.is_empty());
        assert!($stream.eval_logits_batch(&$gpu, prefix, &[&[]]).is_err());
        assert!($stream.eval_logits_batch(&$gpu, prefix, &[&[1; 256]]).is_err());
        assert_eq!($stream.eval_logits_batch(&$gpu, &[], &[short])?.0.len(), 1);
        for prompt in [[prefix, short].concat(), vec![3, 8, 5, 9, 11, 2]] {
            $stream.reset_state(&$gpu)?;
            $oracle.reset_state(&$gpu)?;
            $stream.eval_logits_batch(&$gpu, prefix, &suffixes)?;
            $oracle.eval_logits_batch(&$gpu, prefix, &suffixes)?;
            let mut generated = Vec::new();
            let mut expected = Vec::new();
            $stream.generate_stream(&$gpu, &prompt, 4, None, &mut |t| { generated.push(t); generated.len() < 2 })?;
            $oracle.generate_stream(&$gpu, &prompt, 4, None, &mut |t| { expected.push(t); expected.len() < 2 })?;
            assert!(!generated.is_empty());
            assert_eq!(generated, expected);
        }
    }};
}

#[cfg(target_os = "linux")]
#[test]
fn imported_direct_bundle_parity_on_qualified_uma() -> Result<()> {
    use model::moe_stream::{
        MoeStreamMode,
        linux::{Feature, LoadRequest, open_planned_sidecar, plan_load, supports_direct_bundle_io},
        plan::PoolBudget,
    };
    let Ok(gpu) = Gpu::new() else {
        eprintln!("skipping direct bundle parity: no Vulkan GPU");
        return Ok(());
    };
    if !gpu.is_integrated() || !supports_direct_bundle_io(gpu.props.vendor_id, gpu.props.device_id) {
        eprintln!(
            "skipping direct bundle parity: device {:04x}:{:04x} is not a qualified direct-IO UMA target",
            gpu.props.vendor_id, gpu.props.device_id
        );
        return Ok(());
    }
    if gpu.subgroup.2 < 32 || !Qwen35Gpu::supports_prefill(&gpu) {
        eprintln!("skipping direct bundle parity: no supported subgroup-32 prefill");
        return Ok(());
    }
    // Place fixture on the workspace's disk-backed `target/` directory rather than tmpfs `/tmp` so `O_DIRECT` activates.
    let disk_parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
    let tmp = if disk_parent.is_dir() {
        tempfile::tempdir_in(&disk_parent)?
    } else {
        tempfile::tempdir()?
    };

    // 1. Qwen4Gpu (`qwen4exp`) via planned oversized direct bundle load (`direct_candidate = true`)
    {
        let gguf_path = build_toy_qwen4_moe_ex(tmp.path(), 256, 512)?;
        let g = Gguf::open(&gguf_path)?;
        let cfg = Qwen4Config::from_gguf(&g)?;

        let mut probe_req = LoadRequest::from_env(256, 1, 4)?;
        probe_req.mode = MoeStreamMode::Off;
        let res_plan = plan_load(&g, &gpu, &probe_req)?;
        assert!(res_plan.available > res_plan.non_pool);

        let mut req = LoadRequest::from_env(256, 1, 4)?;
        req.mode = MoeStreamMode::Auto;
        req.pool = Some(PoolBudget::SlotsPerClass(16));
        // Reserve enough mandatory headroom that 256-expert resident is oversized while 16-slot streamed pool fits.
        req.vision = Feature {
            bytes: res_plan.available - res_plan.non_pool + (4 << 20),
            required: true,
        };
        let plan = plan_load(&g, &gpu, &req)?;
        assert!(plan.pool.is_some(), "expected oversized load to select streaming");
        let sc_str = open_planned_sidecar(&g, &plan)?;
        let mut streamed = Qwen4Gpu::new_planned(&g, &cfg, &sc_str, &gpu, 256, 4, None, false, None, 1, Some(&plan))?;

        let qsc_v1_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &qsc_v1_path, 16384)?;
        let sc_res = Sidecar::open(&qsc_v1_path)?;
        let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc_res, &gpu, 256, 4, None, false, None, 1)?;
        assert!(streamed.moe_stream_stats().is_some());

        let prompt: Vec<u32> = (0..36).map(|i| ((i * 13 + 7) % 250) as u32).collect();
        let (pf_ref, _) = oracle.eval_logits(&gpu, &prompt)?;
        let (pf_str, _) = streamed.eval_logits(&gpu, &prompt)?;
        assert!(max_abs_diff(&pf_ref, &pf_str) < 1e-4, "Qwen4 direct-IO prefill diff {}", max_abs_diff(&pf_ref, &pf_str));

        oracle.reset_state(&gpu)?;
        streamed.reset_state(&gpu)?;
        for (pos, tok) in [5u32, 19, 43, 87, 12, 109, 201, 34].into_iter().enumerate() {
            let (t_ref, l_ref, _) = oracle.step_logits(&gpu, tok, pos as u32)?;
            let (t_str, l_str, _) = streamed.step_logits(&gpu, tok, pos as u32)?;
            assert!(max_abs_diff(&l_ref, &l_str) < 1e-5);
            assert_eq!(t_ref, t_str);
        }
        let draft = [41u32, 82, 123, 164];
        let (v_ref, _) = oracle.step_verify_slice(&gpu, &draft, 8, None)?;
        let (v_str, _) = streamed.step_verify_slice(&gpu, &draft, 8, None)?;
        assert_eq!(v_ref, v_str);
        check_segmented_stream!(gpu, streamed, oracle, &prompt[..16]);
    }

    // 2. Qwen35Gpu (`qwen35moe`) via planned oversized direct bundle load (`direct_candidate = true`)
    {
        let sub = tempfile::tempdir_in(tmp.path())?;
        let gguf_path = build_toy_qwen35_moe_ex(sub.path(), 256, 512)?;
        let g = Gguf::open(&gguf_path)?;
        let cfg = Qwen35Config::from_gguf(&g)?;

        let mut probe_req = LoadRequest::from_env(256, 1, 2)?;
        probe_req.mode = MoeStreamMode::Off;
        let res_plan = plan_load(&g, &gpu, &probe_req)?;

        let mut req = LoadRequest::from_env(256, 1, 2)?;
        req.mode = MoeStreamMode::Auto;
        req.pool = Some(PoolBudget::SlotsPerClass(8));
        req.vision = Feature {
            bytes: res_plan.available - res_plan.non_pool + (4 << 20),
            required: true,
        };
        let plan = plan_load(&g, &gpu, &req)?;
        assert!(plan.pool.is_some());
        let sc_str = open_planned_sidecar(&g, &plan)?;
        let mut streamed = Qwen35Gpu::new_planned(&g, &cfg, &sc_str, &gpu, 256, 2, false, None, Some(&plan))?;

        let qsc_v1_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &qsc_v1_path, 16384)?;
        let sc_res = Sidecar::open(&qsc_v1_path)?;
        let mut oracle = Qwen35Gpu::new(&g, &cfg, &sc_res, &gpu, 256, 2, false)?;
        assert!(streamed.moe_stream_stats().is_some());

        let prompt: Vec<u32> = (0..32).map(|i| ((i * 11 + 5) % 240) as u32).collect();
        let (pf_ref, _) = oracle.eval_logits(&gpu, &prompt)?;
        let (pf_str, _) = streamed.eval_logits(&gpu, &prompt)?;
        assert!(max_abs_diff(&pf_ref, &pf_str) < 1e-4, "Qwen35 direct-IO prefill diff {}", max_abs_diff(&pf_ref, &pf_str));
        check_segmented_stream!(gpu, streamed, oracle, &prompt[..16]);
    }
    Ok(())
}

#[test]
fn qwen4_and_qwen35_moe_nvme_streaming_decode_verify_prefill_batch_and_profile_warm_start() -> Result<()> {
    let Ok(case) = std::env::var("MOE_PARITY_CASE") else {
        for (case, slots) in [("eviction", "8"), ("verify", "16")] {
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--nocapture", "--exact", "qwen4_and_qwen35_moe_nvme_streaming_decode_verify_prefill_batch_and_profile_warm_start"])
                .env("MOE_PARITY_CASE", case)
                .env("LUNATIC_MOE_CACHE_SLOTS", slots)
                .env("LUNATIC_MOE_FORCE_FULL_PF", if case == "verify" { "1" } else { "0" })
                .status()?;
            assert!(status.success(), "{case} failed");
        }
        return Ok(());
    };
    let Ok(gpu) = Gpu::new() else {
        eprintln!("skipping MoE parity: no GPU");
        return Ok(());
    };
    if gpu.subgroup.2 < 32 || (!cfg!(target_os = "macos") && !Qwen35Gpu::supports_prefill(&gpu)) {
        eprintln!("skipping MoE parity: no supported prefill with subgroup 32");
        return Ok(());
    }
    eprintln!("Qwen4 and Qwen35 streaming parity: {}", gpu.info().lines().next().unwrap_or("GPU"));

    let width = if case == "eviction" { 1 } else { 4 };

    // ==================== 1. Qwen4Gpu (`qwen4exp` mixed Q4_K + Q6_K) ====================
    {
        let tmp = tempfile::tempdir()?;
        let gguf_path = build_toy_qwen4_moe(tmp.path())?;
        let g = Gguf::open(&gguf_path)?;
        let cfg = Qwen4Config::from_gguf(&g)?;

        let qsc_v1_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &qsc_v1_path, 16384)?;
        let sc_res = Sidecar::open(&qsc_v1_path)?;

        let moe_qsc_path = sidecar::moe_sidecar_path(&gguf_path);
        sidecar::build_moe_streaming(&g, &moe_qsc_path, 16384, MoeBundleOpts::default())?;
        let sc_str = Sidecar::open(&moe_qsc_path)?;

        let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc_res, &gpu, 256, width, None, false, None, 1)?;
        let mut streamed = Qwen4Gpu::new_with_slots(&g, &cfg, &sc_str, &gpu, 256, width, None, false, None, 1)?;
        assert!(streamed.moe_stream_stats().is_some(), "streaming engine must activate ModelMoeStreamer");

        // 1a. M = 1 sequential decode parity (`12` steps forcing cache evictions across 8 slots)
        oracle.reset_state(&gpu)?;
        streamed.reset_state(&gpu)?;
        for (pos, tok) in [5u32, 19, 43, 87, 12, 109, 201, 34, 77, 155, 62, 9].into_iter().enumerate() {
            let (t_ref, l_ref, _) = oracle.step_logits(&gpu, tok, pos as u32)?;
            let (t_str, l_str, _) = streamed.step_logits(&gpu, tok, pos as u32)?;
            let diff = max_abs_diff(&l_ref, &l_str);
            assert!(diff < 1e-5, "Qwen4 M=1 step {pos} logit diff {diff}");
            assert_eq!(t_ref, t_str, "Qwen4 M=1 step {pos} token mismatch");
        }

        if width == 1 {
            let stats = streamed.moe_stream_stats().unwrap();
            assert!(stats.misses > stats.total_slots, "tight pool never evicted");
            return Ok(());
        }

        // 1b. M = 4 speculative verification (`step_verify_slice`) + partial `commit_state(2)` parity
        let draft_slice = [41u32, 82, 123, 164];
        let (v_ref, _) = oracle.step_verify_slice(&gpu, &draft_slice, 12, None)?;
        let (v_str, _) = streamed.step_verify_slice(&gpu, &draft_slice, 12, None)?;
        assert_eq!(v_ref, v_str, "Qwen4 M=4 verify argmax mismatch");
        oracle.commit_state(&gpu, 2)?;
        streamed.commit_state(&gpu, 2)?;
        // Check that `total_decode_tokens` after 12 M=1 steps + 2 accepted (out of 4 proposed) == 14 (NOT 16!)
        assert!(streamed.flush_moe_profile()?);
        let prof_path = moe_cache::resolve_profile_path(&gguf_path, &sc_str.header().hparams_fp, None).unwrap();
        let mid_prof = moe_cache::MoeProfile::load_checked(&prof_path, &sc_str.header().hparams_fp, 3, 16)?;
        assert_eq!(mid_prof.total_decode_tokens, 14, "rejected speculative draft tokens must not increment decode_tokens");

        // 1c. Chunked prefill (`40` tokens -> touches >8 experts/layer -> triggers sequential full-layer prefill!)
        let long_prompt: Vec<u32> = (0..40).map(|i| ((i * 13 + 7) % 250) as u32).collect();
        let (pf_ref, _) = oracle.eval_logits(&gpu, &long_prompt)?;
        let (pf_str, _) = streamed.eval_logits(&gpu, &long_prompt)?;
        assert!(max_abs_diff(&pf_ref, &pf_str) < 1e-4, "Qwen4 40-tok prefill diff {}", max_abs_diff(&pf_ref, &pf_str));

        // 1d. All 5 `eval_logits_batch` segmented batching invariants!
        let prefix: Vec<u32> = (0..18).map(|i| ((i * 9 + 3) % 240) as u32).collect();
        let s0 = vec![11u32, 22, 33, 44, 55, 66];
        let s1 = vec![77u32, 88, 99, 110, 121, 132, 143, 154];
        let s2 = vec![15u32, 30];
        let s3 = vec![205u32];
        let suffixes: [&[u32]; 4] = [&s0, &s1, &s2, &s3];
        let rev_suffixes: [&[u32]; 4] = [&s3, &s2, &s1, &s0];

        oracle.set_prefill_chunk_cap(Some(14));
        streamed.set_prefill_chunk_cap(Some(14)); // force multiple sub-batches ([6,8] + [2,1])!
        let (bat_ref, _) = oracle.eval_logits_batch(&gpu, &prefix, &suffixes)?;
        let (bat_fwd, _) = streamed.eval_logits_batch(&gpu, &prefix, &suffixes)?;
        let (bat_rev, _) = streamed.eval_logits_batch(&gpu, &prefix, &rev_suffixes)?;
        for i in 0..suffixes.len() {
            let d_seq = max_abs_diff(&bat_ref[i], &bat_fwd[i]);
            let d_ord = max_abs_diff(&bat_fwd[i], &bat_rev[suffixes.len() - 1 - i]);
            assert!(d_seq < 1e-5, "Qwen4 eval_logits_batch[{i}] diff vs resident={d_seq}");
            assert!(d_ord < 1e-6, "Qwen4 eval_logits_batch[{i}] order delta={d_ord}");
        }
        assert_eq!(streamed.eval_logits_batch(&gpu, &prefix, &[])?.0.len(), 0);
        assert!(streamed.eval_logits_batch(&gpu, &prefix, &[&[]]).is_err());

        // 1e. Flush `<model>.moe.prof` after prefill & batching, verify CRC32C, and reload a warm-started engine!
        let _ = streamed.flush_moe_profile()?;
        assert!(prof_path.exists(), "expected profile at {}", prof_path.display());
        let loaded_prof = moe_cache::MoeProfile::load_checked(&prof_path, &sc_str.header().hparams_fp, 3, 16)?;
        assert_eq!(loaded_prof.total_decode_tokens, 18);
        assert!(loaded_prof.total_prefill_tokens > 0);

        let mut warm_eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc_str, &gpu, 256, 4, None, false, None, 1)?;
        warm_eng.reset_state(&gpu)?;
        let (_, l_warm, _) = warm_eng.step_logits(&gpu, 5, 0)?;
        oracle.reset_state(&gpu)?;
        let (_, l_ora0, _) = oracle.step_logits(&gpu, 5, 0)?;
        assert!(max_abs_diff(&l_warm, &l_ora0) < 1e-5);
        let st_warm = warm_eng.moe_stream_stats().unwrap();
        assert!(st_warm.hits > 0, "warm-started engine must hit prewarmed experts on step 0");
        assert!(streamed.moe_stream_stats().unwrap().full_layer_prefills > 0);
        check_segmented_stream!(gpu, streamed, oracle, &prefix);
    }

    // ==================== 2. Qwen35Gpu (`qwen35moe`) ====================
    {
        let tmp = tempfile::tempdir()?;
        let gguf_path = build_toy_qwen35_moe(tmp.path())?;
        let g = Gguf::open(&gguf_path)?;
        let cfg = Qwen35Config::from_gguf(&g)?;

        let qsc_v1_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &qsc_v1_path, 16384)?;
        let sc_res = Sidecar::open(&qsc_v1_path)?;

        let moe_qsc_path = sidecar::moe_sidecar_path(&gguf_path);
        sidecar::build_moe_streaming(&g, &moe_qsc_path, 16384, MoeBundleOpts::default())?;
        let sc_str = Sidecar::open(&moe_qsc_path)?;

        let mut oracle = Qwen35Gpu::new(&g, &cfg, &sc_res, &gpu, 256, 2, false)?;
        let mut streamed = Qwen35Gpu::new(&g, &cfg, &sc_str, &gpu, 256, 2, false)?;
        assert!(streamed.moe_stream_stats().is_some());

        let prompt: Vec<u32> = (0..32).map(|i| ((i * 11 + 5) % 240) as u32).collect();
        let (pf_ref, _) = oracle.eval_logits(&gpu, &prompt)?;
        let (pf_str, _) = streamed.eval_logits(&gpu, &prompt)?;
        assert!(max_abs_diff(&pf_ref, &pf_str) < 1e-4, "Qwen35MoE prefill diff {}", max_abs_diff(&pf_ref, &pf_str));

        let mut gen_ref = Vec::new();
        let mut gen_str = Vec::new();
        oracle.reset_state(&gpu)?;
        streamed.reset_state(&gpu)?;
        oracle.generate_stream(&gpu, &prompt[..12], 8, None, &mut |t| { gen_ref.push(t); true })?;
        streamed.generate_stream(&gpu, &prompt[..12], 8, None, &mut |t| { gen_str.push(t); true })?;
        assert_eq!(gen_ref, gen_str, "Qwen35MoE streamed 8-token generation mismatch");

        let s0 = vec![4u32, 8, 12, 16];
        let s1 = vec![21u32, 42, 63];
        let (b_ref, _) = oracle.eval_logits_batch(&gpu, &prompt[..16], &[&s0, &s1])?;
        let (b_str, _) = streamed.eval_logits_batch(&gpu, &prompt[..16], &[&s0, &s1])?;
        assert!(max_abs_diff(&b_ref[0], &b_str[0]) < 1e-3);
        assert!(max_abs_diff(&b_ref[1], &b_str[1]) < 1e-3);
        assert!(streamed.moe_stream_stats().unwrap().full_layer_prefills > 0);
        check_segmented_stream!(gpu, streamed, oracle, &prompt[..16]);

        drop(streamed);
        let prof_path = moe_cache::resolve_profile_path(&gguf_path, &sc_str.header().hparams_fp, None).unwrap();
        assert!(prof_path.exists(), "Drop must flush Qwen35MoE <model>.moe.prof");

        // 2b. Verify compact `direct_gguf: true` trunk-only `.moe.qsc` (10x smaller on disk!) matches resident oracle!
        let direct_qsc_path = tmp.path().join("direct.moe.qsc");
        sidecar::build_moe_streaming(
            &g,
            &direct_qsc_path,
            16384,
            MoeBundleOpts { pin_params: Some(false), disk_orders: None, direct_gguf: true },
        )?;
        assert!(
            std::fs::metadata(&direct_qsc_path)?.len() * 2 < std::fs::metadata(&moe_qsc_path)?.len(),
            "direct_gguf .moe.qsc must omit routed expert weights from disk"
        );
        let sc_dir = Sidecar::open(&direct_qsc_path)?;
        let mut dir_eng = Qwen35Gpu::new(&g, &cfg, &sc_dir, &gpu, 256, 2, false)?;
        let (pf_dir, _) = dir_eng.eval_logits(&gpu, &prompt)?;
        assert!(max_abs_diff(&pf_ref, &pf_dir) < 1e-4, "direct_gguf prefill diff {}", max_abs_diff(&pf_ref, &pf_dir));
        let mut gen_dir = Vec::new();
        dir_eng.reset_state(&gpu)?;
        dir_eng.generate_stream(&gpu, &prompt[..12], 8, None, &mut |t| { gen_dir.push(t); true })?;
        assert_eq!(gen_ref, gen_dir, "direct_gguf 8-token generation mismatch");

        // An I/O failure after a slot is reserved must not turn into an all-ready hit.
        let broken_dir = tempfile::tempdir_in(tmp.path())?;
        let broken = build_toy_qwen35_moe(broken_dir.path())?;
        let bg = Gguf::open(&broken)?;
        let path = broken.with_extension("moe.qsc");
        let mut hdr = sidecar::build_moe_streaming(&bg, &path, 16384, MoeBundleOpts { direct_gguf: true, ..Default::default() })?;
        // Point a projection past EOF instead of truncating an active mmap.
        hdr.bundles[0].pinned_params_offs[0] = broken.metadata()?.len();
        std::os::unix::fs::FileExt::write_all_at(&std::fs::OpenOptions::new().write(true).open(&path)?, &hdr.to_bytes(), 0)?;
        let bs = Sidecar::open(&path)?;
        match Qwen35Gpu::new(&bg, &cfg, &bs, &gpu, 256, 1, false) {
            Err(e) => assert!(format!("{e:#}").contains("compact MoE shard"), "unexpected construction failure: {e:#}"),
            Ok(mut failing) => {
                for _ in 0..2 {
                    assert!(failing.step_logits(&gpu, 5, 0).is_err(), "compact read error was ignored");
                }
                assert!(failing.flush_moe_profile().is_err());
            }
        }
    }

    Ok(())
}
