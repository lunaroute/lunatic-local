#![cfg(feature = "vulkan")]

//! End-to-end GPU parity & regression test for `ggml-org/Qwen4-35B-A3B-Q4_K_M.gguf` mixed quantization:
//! - Mixed `Q4_K` (`gate_exps`, `up_exps`) + `Q6_K` (`down_exps`, `down_shexp`, `attn_v`, `output.weight`)
//! - Quantized `Q4_K` Layer-1 `ple_key.weight` & `ple_value.weight`
//! - Embedded single-file `Q5_0` `per_layer_token_embd.weight`
//! - `BF16` hyper-connection (`hc_*`), `ssm_beta_alpha`, `indexer.*`, and `ple_conv1d` weights
//! - Verifies 3-way numerical agreement across:
//!   1. `M=1` sequential decode (`step_logits`: `gemv_kq` + `gemv_id_misc` + `QUANT` PLE)
//!   2. Batched `Qwen4Prefill` (`eval_logits`: `qwen4_mm` + `qwen4_moe_mm` CoopMat / `simdgroup_matrix`)
//!   3. Batched `M=2` MTP speculative decode (`step_batch` + `generate_stream_mtp`)

mod common;
use anyhow::Result;
use gguf::Gguf;
use half::f16;
use model::qwen4::Qwen4Config;
use model::qwen4_gpu::Qwen4Gpu;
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
    assert_eq!(vals.len() % 32, 0);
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

fn pack_q4_k(n_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    assert_eq!(n_elems % 256, 0);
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
    assert_eq!(n_elems % 256, 0);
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
    ty: u32, // 0=F32, 6=Q5_0, 12=Q4_K, 14=Q6_K, 30=BF16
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

fn build_single_file_qwen4_q4km(dir: &Path) -> Result<std::path::PathBuf> {
    build_q4km_with_output(dir, false)
}

fn build_q4km_with_output(dir: &Path, tied_q6kp: bool) -> Result<std::path::PathBuf> {
    build_q4km(dir, tied_q6kp, false)
}

fn build_q4km(dir: &Path, tied_q6kp: bool, bf16_ple: bool) -> Result<std::path::PathBuf> {
    build_q4km_wide(dir, tied_q6kp, bf16_ple, 256, 4)
}

/// `n_embd` and the attention's query heads, over 2 KV heads. The M5 attention kernels take only 8 to a KV head, for which
/// the prefill's buffers need the real 2048 dimensions.
fn build_q4km_wide(dir: &Path, tied_q6kp: bool, bf16_ple: bool, n_embd: usize, nh: usize) -> Result<std::path::PathBuf> {
    // Keeps activations at the narrow model's size.
    let gain = (256.0 / n_embd as f32).sqrt();
    // Loud enough in the wide model that the logits show what the attention does.
    let attn_gain = if nh == 4 { 0.05 } else { 8.0 };
    // The experts' outputs would reach 200,000 in the wide model, past F16, which the prefill stores them in. The real
    // model's stay below 100.
    let down_gain = if nh == 4 { 0.06 } else { 2e-5 };
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 1024
    let lr = 256usize;
    let vocab = if tied_q6kp { 16_384usize } else { 256 };
    // Two attention layers in the wide model: the prefill prepares the last trunk layer's in another way than the others'.
    let n_trunk = if nh == 4 { 3usize } else { 4 };
    let block_count = n_trunk + 1; // and an MTP block
    let nk = 2usize;
    let nv = 4usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 256
    let val_dim = nv * ds; // 512
    let conv_dim = 2 * key_dim + val_dim; // 1024
    let qkvz_dim = conv_dim + val_dim; // 1536
    let nkv = 2usize;
    let hd = 256usize;
    let idx_h = 4usize;
    let idx_hd = 128usize;
    let n_exp = 16usize;
    let top_k = 8usize;
    let n_ff = 256usize;
    let n_ff_sh = 256usize;
    let ple_n_heads = 8usize;
    let ple_hd = 32usize;
    let ple_emb_dim = ple_n_heads * ple_hd; // 256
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
        ($e:expr_2021) => {{
            $e;
            n_kv += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen4-Q4_K_M"));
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
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, false, false, false][..block_count]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 4, 4, 4][..block_count]));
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
        let vals = gen_f32(ne, *seed, scale);
        tensors.push(TensorDef { name, dims, ty: 30, bytes: pack_bf16(&vals) });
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
    macro_rules! add_f32 { ($n:expr_2021, $d:expr_2021, $s:expr_2021, $b:expr_2021) => { push_f32(&mut tensors, &mut seed, $n, $d, $s, $b) }; }
    macro_rules! add_bf16 { ($n:expr_2021, $d:expr_2021, $s:expr_2021) => { push_bf16(&mut tensors, &mut seed, $n, $d, $s * gain) }; }
    macro_rules! add_q4k { ($n:expr_2021, $d:expr_2021, $s:expr_2021) => { push_q4k(&mut tensors, &mut seed, $n, $d, $s * gain) }; }
    macro_rules! add_q6k { ($n:expr_2021, $d:expr_2021, $s:expr_2021) => { push_q6k(&mut tensors, &mut seed, $n, $d, $s * gain) }; }

    // Match ggml-org/Qwen4-35B-A3B-Q4_K_M.gguf tensor types 1:1
    add_q4k!("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.35);
    add_f32!("output_hc_norm.weight".into(), vec![hc_dim as u64], 0.15, 1.0);
    add_bf16!("output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 0.05);
    add_bf16!("output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 0.05);
    add_q6k!("output.weight".into(), vec![n_embd as u64, vocab as u64], 0.15);

    if tied_q6kp {
        // Every score ties across the two vocabulary halves, including the maximum.
        let bytes = &mut tensors.last_mut().unwrap().bytes;
        let half = bytes.len() / 2;
        bytes.copy_within(..half, half);
    }

    // Embedded Q5_0 PLE table inside the same single GGUF file!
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
            if bf16_ple {
                add_bf16!(p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], 1.0);
                add_bf16!(p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], 1.0);
            } else {
                add_q4k!(p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], 0.08);
                add_q4k!(p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], 0.08);
            }
            add_f32!(p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_f32!(p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_f32!(p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_bf16!(p("ple_conv1d.weight"), vec![4, hc_dim as u64], 0.12);
        }
        if il == n_trunk {
            add_f32!(p("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0);
            add_f32!(p("nextn.hnorm.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_q4k!(p("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], 0.08);
            add_f32!(p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
            add_bf16!(p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], 0.05);
            add_bf16!(p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], 0.05);
        }

        add_f32!(p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        add_bf16!(p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.05);
        add_bf16!(p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], 0.05);

        if il < 2 {
            if il == 0 {
                add_q6k!(p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], 0.06);
            } else {
                add_q4k!(p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], 0.06);
            }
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
            add_q4k!(p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], attn_gain);
        }

        add_f32!(p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        add_bf16!(p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.05);
        add_bf16!(p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 0.05);

        add_f32!(p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.15, 0.0);
        add_q4k!(p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.06);
        add_q4k!(p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], 0.06);
        if il % 2 == 0 {
            add_q6k!(p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], down_gain);
            add_q6k!(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], down_gain);
        } else {
            add_q4k!(p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], down_gain);
            add_q4k!(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], down_gain);
        }
        add_f32!(p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0);
        add_q4k!(p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
        add_q4k!(p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], 0.06);
    }

    let path = dir.join("Qwen4-Toy-Q4_K_M.gguf");
    write_gguf(&path, &kv, n_kv, &tensors)?;
    Ok(path)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-20)
}

static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn interleaved_metal_slots_restore_logits() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };
    let tmp = std::env::temp_dir().join(format!("lunatic_q4_banks_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir(&tmp)?;
    let g = Gguf::open(&build_single_file_qwen4_q4km(&tmp)?)?;
    let path = tmp.join("toy.qsc");
    sidecar::build(&g, &path, 16384)?;
    let sc = Sidecar::open(&path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 256, 1, None, false, None, 8)?;
    let prefixes: Vec<Vec<u32>> = (0..8)
        .map(|a| (0..65 + a).map(|i| (i * 7 + a * 13) % 120).collect())
        .collect();
    // Compare identical prefill/decode splits with and without intervening agents.
    let mut expected = Vec::new();
    for prefix in &prefixes {
        assert_eq!(eng.prime_prefix(&gpu, prefix)?, 0);
        let (_, logits, _) = eng.step_logits(&gpu, 11, prefix.len() as u32)?;
        expected.push(logits);
    }
    for (prefix, reference) in prefixes.iter().zip(&expected) {
        let mut turn = prefix.clone();
        turn.push(11);
        let (actual, hit) = eng.eval_logits(&gpu, &turn)?;
        assert_eq!(hit, prefix.len());
        assert!(cosine(reference, &actual) > 0.99999);
        eng.save_prefix_ckpt(&gpu, false)?;
    }
    // A read, even without a save, protects the first history from eviction.
    let replay_of = |i: usize| [prefixes[i].as_slice(), &[11, 2]].concat();
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &replay_of(0), false)?, prefixes[0].len() + 1);
    assert_eq!(eng.prime_prefix(&gpu, &[119; 70])?, 0);
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &replay_of(1), false)?, 0);
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &replay_of(0), false)?, prefixes[0].len() + 1);
    eng.reset_state(&gpu)?;
    let mut replay = prefixes[0].clone();
    replay.extend_from_slice(&[11, 2]);
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &replay, false)?, 0);

    // The server enters the speculative dispatcher even with --no-draft.
    // A reserialized assistant message need not match the generated suffix.
    let mut generated = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &prefixes[0], 3, 0, None, None, &[], &mut |t| {
        generated.push(t);
        true
    })?;
    replay[prefixes[0].len()] = (generated[0] + 1) % 120;
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &replay, false)?, prefixes[0].len());
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// `--kv-snapshot` round trip on the toy model: the restored bank covers the saved prompt and reproduces the
/// next token's logits; a corrupt snapshot is refused and leaves the cache cold.
#[test]
fn kv_snapshot_round_trip_restores_prefix_and_logits() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_kv_snapshot")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let snap = tmp.join("toy.kv");
    let _env = EnvRestore::set(&[("LUNATIC_KV_SNAPSHOT", Some(snap.to_str().unwrap()))]);
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 8, None, true, None, 1)?;
    eng.enable_auto_history_banks(&gpu, 2)?;
    let prompt: Vec<u32> = (0..200u32).map(|i| (i * 7 % 120) + 1).collect();
    let _ = eng.prefill_fast(&gpu, &prompt, true)?;
    eng.save_prefix_ckpt(&gpu, true)?;
    let (_, reference, _) = eng.step_logits(&gpu, 11, prompt.len() as u32)?;
    assert!(eng.save_kv_snapshot(&gpu)?);

    // A fresh process starts empty and reloads the bank from the snapshot file.
    eng.reset_state(&gpu)?;
    assert!(eng.restore_kv_snapshot(&gpu)?);
    let mut turn = prompt.clone();
    turn.push(11);
    let (logits, hit) = eng.eval_logits(&gpu, &turn)?;
    assert_eq!(hit, prompt.len(), "restored bank did not cover the saved prompt");
    assert!(cosine(&reference, &logits) > 0.99999, "restored prefix changed the next-token logits");

    // Another model's or a corrupt snapshot is ignored and the cache stays cold.
    let mut bytes = std::fs::read(&snap)?;
    bytes[8] ^= 0xff;
    std::fs::write(&snap, &bytes)?;
    eng.reset_state(&gpu)?;
    assert!(!eng.restore_kv_snapshot(&gpu)?);
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &turn, true)?, 0);
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen4_multislot_branching_periodic_anchors_exact_retry_and_mtp_parity() -> Result<()> {
    use model::sample::SampleCfg;

    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };
    let tmp = std::env::temp_dir().join(format!("lunatic_q4_branch_mtp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir(&tmp)?;
    let g = Gguf::open(&build_single_file_qwen4_q4km(&tmp)?)?;
    let path = tmp.join("toy.qsc");
    sidecar::build(&g, &path, 16384)?;
    let sc = Sidecar::open(&path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    // Cold oracle engine (`slots = 1`, `--no-draft`)
    let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 1, None, false, None, 1)?;
    let mut run_cold = |prompt: &[u32], max_new: usize| -> Result<Vec<u32>> {
        oracle.reset_state(&gpu)?;
        let mut out = Vec::new();
        oracle.generate_stream(&gpu, prompt, max_new, None, &mut |t| {
            out.push(t);
            true
        })?;
        Ok(out)
    };

    // Multi-slot speculative engine (`slots = 4`, `batch_m = 8`, `load_mtp = true`, `--chunk 16` -> periodic anchors every 64 tokens!)
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 8, None, true, None, 4)?;
    eng.set_prefill_chunk_cap(Some(16));
    assert!(eng.has_mtp, "expected inline MTP block active with --slots 4");

    // 1. Agent 0 prefills a 140-token prompt (emits periodic anchors at 64 & 128 + prompt_end at 140 + turn_end at 148)
    let agent0_t1: Vec<u32> = (0..140).map(|i| ((i * 17 + 5) % 120) as u32).collect();
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &agent0_t1, true)?, 0);
    let mut a0_out1 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &agent0_t1, 8, 1, None, None, &[], &mut |t| {
        a0_out1.push(t);
        true
    })?;
    assert_eq!(a0_out1, run_cold(&agent0_t1, 8)?, "Agent 0 Turn 1 MTP diverged from cold oracle");

    // 2. Identical prompt retry (`l == prompt.len()`): 100% cache hit (`hit == 140`, 0 prefill tokens) for BOTH T > 0 & greedy!
    let scfg = SampleCfg { temp: 0.85, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let retry_hit_t = eng.restore_prefix_or_reset(&gpu, &agent0_t1, true)?;
    assert_eq!(retry_hit_t, agent0_t1.len());
    let mut retry_sampled = Vec::new();
    eng.generate_stream_spec(
        &gpu,
        Some(&sc),
        &agent0_t1[retry_hit_t..],
        6,
        1,
        Some((&scfg, 4242)),
        None,
        &[],
        &mut |t| {
            retry_sampled.push(t);
            true
        },
    )?;
    assert_eq!(retry_sampled.len(), 6);

    let retry_hit = eng.restore_prefix_or_reset(&gpu, &agent0_t1, true)?;
    assert_eq!(retry_hit, agent0_t1.len(), "expected 100% identical-retry cache hit");
    let mut retry_out = Vec::new();
    let retry_stats = eng.generate_stream_spec(
        &gpu,
        Some(&sc),
        &agent0_t1[retry_hit..],
        8,
        1,
        None,
        None,
        &[],
        &mut |t| {
            retry_out.push(t);
            true
        },
    )?;
    assert_eq!(retry_out, a0_out1, "identical-retry MTP output diverged from cold Turn 1");
    assert!(retry_stats.prefill_secs < 0.005, "identical retry should do 0 GPU prefill");

    // 3. Interleave Agent 1 (sharing the first 75 tokens of Agent 0's system/tools prefix!) -> hits periodic anchor at 64!
    let mut agent1_t1 = agent0_t1[..75].to_vec();
    agent1_t1.extend((0..35).map(|i| ((i * 23 + 31) % 120) as u32));
    let a1_hit = eng.restore_prefix_or_reset(&gpu, &agent1_t1, true)?;
    assert_eq!(a1_hit, 64, "Agent 1 sharing 75-tok system prefix should hit 64-tok periodic anchor");
    let mut a1_out1 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &agent1_t1[a1_hit..], 8, 1, None, None, &[], &mut |t| {
        a1_out1.push(t);
        true
    })?;
    assert_eq!(a1_out1, run_cold(&agent1_t1, 8)?, "Agent 1 forked from periodic anchor diverged from cold oracle");

    // 4. Advance Agent 0 through Turn 2 (`140 + 8 + 30 = 178` -> hits `turn_end` = `147` or `148`!),
    //    then test a BRANCH from Agent 0's Turn 1 (`140` tokens + different continuation)!
    let mut agent0_t2 = agent0_t1.clone();
    agent0_t2.extend_from_slice(&a0_out1);
    agent0_t2.extend((0..30).map(|i| ((i * 19 + 3) % 120) as u32));
    let a0_t2_hit = eng.restore_prefix_or_reset(&gpu, &agent0_t2, true)?;
    assert!(
        a0_t2_hit >= agent0_t1.len() + a0_out1.len() - 1,
        "Agent 0 Turn 2 should hit Turn-1 end anchor (>= {}), got {a0_t2_hit}",
        agent0_t1.len() + a0_out1.len() - 1
    );
    let mut a0_out2 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &agent0_t2[a0_t2_hit..], 8, 1, None, None, &[], &mut |t| {
        a0_out2.push(t);
        true
    })?;
    assert_eq!(a0_out2, run_cold(&agent0_t2, 8)?, "Agent 0 Turn 2 MTP diverged from cold oracle");

    // 5. Branch conversation from Agent 0's older Turn 1 (`140` tokens) AFTER Agent 0 already moved to `186` tokens!
    let mut branch_from_t1 = agent0_t1.clone();
    branch_from_t1.extend((0..28).map(|i| ((i * 41 + 9) % 120) as u32));
    let branch_hit = eng.restore_prefix_or_reset(&gpu, &branch_from_t1, true)?;
    assert_eq!(
        branch_hit,
        agent0_t1.len(),
        "branch from older Turn 1 should hit preserved 140-token Turn-1 anchor (NOT 0!)"
    );
    let mut branch_out = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &branch_from_t1[branch_hit..], 8, 1, None, None, &[], &mut |t| {
        branch_out.push(t);
        true
    })?;
    assert_eq!(branch_out, run_cold(&branch_from_t1, 8)?, "branched conversation MTP diverged from cold oracle");

    // 6. Verify Agent 0's Turn 2 state (`178+` tokens) was NOT overwritten by the branch (Agent 0 Turn 3 still hits >= 178)!
    let mut agent0_t3 = agent0_t2.clone();
    agent0_t3.extend_from_slice(&a0_out2);
    agent0_t3.extend((0..20).map(|i| ((i * 13 + 7) % 120) as u32));
    let a0_t3_hit = eng.restore_prefix_or_reset(&gpu, &agent0_t3, true)?;
    assert!(
        a0_t3_hit >= agent0_t2.len(),
        "Agent 0 Turn 3 should still hit >= {} after sibling branch forked into separate bank, got {a0_t3_hit}",
        agent0_t2.len()
    );
    let mut a0_out3 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &agent0_t3[a0_t3_hit..], 6, 1, None, None, &[], &mut |t| {
        a0_out3.push(t);
        true
    })?;
    assert_eq!(a0_out3, run_cold(&agent0_t3, 6)?, "Agent 0 Turn 3 MTP diverged from cold oracle");
    let (l_eng, hit_l) = eng.eval_logits(&gpu, &agent0_t3)?;
    assert!(hit_l >= agent0_t2.len());
    oracle.reset_state(&gpu)?;
    let (l_cold, _) = oracle.eval_logits(&gpu, &agent0_t3)?;
    assert!(cosine(&l_eng, &l_cold) > 0.99995, "Agent 0 Turn 3 logits diverged from cold oracle");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Eight busy agents must not strip each other's branch anchors: after 4 interleaved rounds each, forking agent 0
/// back to its round-1 prompt still resumes at (at least) that prompt, with output equal to a cold run.
/// Decode slices: a generation stopped mid-answer and parked (`park_turn_end`) resumes through the prefix cache as
/// `prompt + tokens written so far`, and the segments together are the tokens one uninterrupted run writes, even
/// when enough other prompts run in between to take every unpinned history bank.
#[test]
fn qwen4_parked_generation_resumes_in_segments_identically_to_one_run() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };
    let tmp = std::env::temp_dir().join(format!("lunatic_q4_park_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir(&tmp)?;
    let g = Gguf::open(&build_single_file_qwen4_q4km(&tmp)?)?;
    let path = tmp.join("toy.qsc");
    sidecar::build(&g, &path, 16384)?;
    let sc = Sidecar::open(&path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    const TOTAL: usize = 24;
    const SLICE: usize = 6;
    let prompt: Vec<u32> = (0..140).map(|i| ((i * 17 + 5) % 120) as u32).collect();
    let other = |k: usize| -> Vec<u32> { (0..90).map(|i| ((i * (29 + 2 * k) + 7 * k + 11) % 120) as u32).collect() };

    // One uninterrupted run on a cold single-slot engine without drafting: the reference.
    let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 1, None, false, None, 1)?;
    let mut straight = Vec::new();
    oracle.generate_stream(&gpu, &prompt, TOTAL, None, &mut |t| {
        straight.push(t);
        true
    })?;
    assert_eq!(straight.len(), TOTAL);

    for use_mtp in [true, false] {
        let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, if use_mtp { 8 } else { 1 }, None, use_mtp, None, 4)?;
        eng.set_prefill_chunk_cap(Some(16));
        assert!(eng.can_park(), "4 banks: room for the parked answer, the running one and a free bank");

        let mut ids = prompt.clone();
        let mut written: Vec<u32> = Vec::new();
        let mut park = None;
        let mut round = 0usize;
        while written.len() < TOTAL {
            drop(park.take());
            let hit = eng.restore_prefix_or_reset(&gpu, &ids, use_mtp)?;
            if round > 0 {
                assert!(hit + 1 >= ids.len(), "segment {round} should resume from the parked point, hit {hit} of {}", ids.len());
            }
            let left = TOTAL - written.len();
            let mut seg: Vec<u32> = Vec::new();
            let mut sink = |t: u32| {
                seg.push(t);
                seg.len() < SLICE.min(left)
            };
            if use_mtp {
                eng.generate_stream_spec(&gpu, Some(&sc), &ids[hit..], left, 1, None, None, &[], &mut sink)?;
            } else {
                eng.generate_stream(&gpu, &ids[hit..], left, None, &mut sink)?;
            }
            assert_eq!(seg.len(), SLICE.min(left));
            written.extend_from_slice(&seg);
            ids.extend_from_slice(&seg);
            if written.len() == TOTAL {
                break;
            }
            park = eng.park_turn_end();
            // An identical second writer leaves while the original still waits.
            drop(eng.park_turn_end().expect("the checkpoint can have two writers"));
            assert!(park.is_some(), "segment {round}: the turn-end point should be in a bank");
            // Four other prompts run to completion before the parked answer resumes: more than the three banks
            // it does not hold, so an unpinned answer would have been evicted.
            for k in 0..4 {
                let p = other(round * 4 + k);
                let h = eng.restore_prefix_or_reset(&gpu, &p, use_mtp)?;
                let mut n = 0usize;
                let mut sink = |_t: u32| {
                    n += 1;
                    n < 5
                };
                if use_mtp {
                    eng.generate_stream_spec(&gpu, Some(&sc), &p[h..], 5, 1, None, None, &[], &mut sink)?;
                } else {
                    eng.generate_stream(&gpu, &p[h..], 5, None, &mut sink)?;
                }
            }
            round += 1;
        }
        assert_eq!(written, straight, "segments (mtp={use_mtp}) differ from one uninterrupted run");
        // Every pin was released by the resume: all four banks can be parked against again.
        assert!(park.is_none());
        assert!(eng.can_park());
    }
    Ok(())
}

#[test]
fn qwen4_eight_agents_keep_branch_anchors_through_interleaved_rounds() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_eight_agents")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 2, None, false, None, 1)?;
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 2, None, false, None, 8)?;
    eng.set_prefill_chunk_cap(Some(16));
    let turn = |eng: &mut Qwen4Gpu, prompt: &[u32]| -> Result<(usize, Vec<u32>)> {
        let hit = eng.restore_prefix_or_reset(&gpu, prompt, false)?;
        let mut out = Vec::new();
        eng.generate_stream(&gpu, &prompt[hit..], 4, None, &mut |t| {
            out.push(t);
            true
        })?;
        Ok((hit, out))
    };
    let mut hist: Vec<Vec<u32>> = (0..8u32).map(|a| (0..70u32).map(|i| (i * 7 + a * 13 + 1) % 120).collect()).collect();
    let mut round1: Vec<u32> = Vec::new();
    for r in 0..4u32 {
        for a in 0..8usize {
            let (_, out) = turn(&mut eng, &hist[a])?;
            if a == 0 && r == 1 {
                round1 = hist[0].clone();
            }
            hist[a].extend_from_slice(&out);
            hist[a].extend((0..10u32).map(|i| (i * 11 + r * 5 + a as u32) % 120));
        }
    }
    let mut branch = round1.clone();
    branch.extend((0..10u32).map(|i| (i * 29 + 3) % 120));
    let (hit, out) = turn(&mut eng, &branch)?;
    assert!(hit >= round1.len(), "branch from agent 0's round-1 prompt resumed at {hit}, expected >= {}", round1.len());
    oracle.reset_state(&gpu)?;
    let mut cold = Vec::new();
    oracle.generate_stream(&gpu, &branch, 4, None, &mut |t| {
        cold.push(t);
        true
    })?;
    assert_eq!(out, cold, "branched output diverged from a cold run");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A second agent sharing a system prefix resumes at the last chunk end inside the shared prefix, not the last
/// 4-chunk boundary (with chunk 16 and 90 shared tokens: 80, not 64).
#[test]
fn qwen4_shared_prefix_resumes_at_last_chunk_end() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_shared_prefix")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 2, None, false, None, 4)?;
    eng.set_prefill_chunk_cap(Some(16));
    let shared: Vec<u32> = (0..90u32).map(|i| (i * 7 + 1) % 120).collect();
    let mut a = shared.clone();
    a.extend((0..30u32).map(|i| (i * 11 + 2) % 120));
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &a, false)?, 0);
    eng.generate_stream(&gpu, &a, 4, None, &mut |_| true)?;
    let mut b = shared.clone();
    b.extend((0..30u32).map(|i| (i * 23 + 5) % 120));
    assert_eq!(eng.restore_prefix_or_reset(&gpu, &b, false)?, 80);
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen4_q4km_q6k_experts_and_quantized_ple_3way_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };

    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_q4km_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let gguf_path = build_single_file_qwen4_q4km(&tmp)?;
    let qsc_path = tmp.join("Qwen4-Toy-Q4_K_M.qsc");

    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 256, 2, None, true)?;
    let prompt: Vec<u32> = (0..20).map(|i| ((i * 7 + 3) % 120) as u32).collect();

    // 1. Sequential M=1 step_logits reference
    eng.reset_state(&gpu)?;
    let mut seq_arg = 0u32;
    let mut seq_logits = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        let (a, lg, _) = eng.step_logits(&gpu, t, i as u32)?;
        seq_arg = a;
        seq_logits = lg;
    }
    assert!(seq_logits.iter().all(|v| v.is_finite()), "non-finite M=1 logits");

    // 2. Batched M=2 step_batch + commit_state reference (exercises M=2 dedup Q6_K/Q4_K + M=2 QUANT PLE)
    eng.reset_state(&gpu)?;
    let mut batch_arg = 0u32;
    for (ci, chunk) in prompt.chunks_exact(2).enumerate() {
        let (args, _) = eng.step_batch(&gpu, chunk, (ci * 2) as u32)?;
        eng.commit_state(&gpu, 2)?;
        batch_arg = args[1];
    }
    assert_eq!(batch_arg, seq_arg, "M=2 batched decode argmax mismatch vs M=1");

    // 3. Batched CoopMat / simdgroup_matrix prefill (`eval_logits`: `qwen4_mm` + `qwen4_moe_mm` Q6_K/Q4_K)
    eng.reset_state(&gpu)?;
    let (pf_logits, cached) = eng.eval_logits(&gpu, &prompt)?;
    assert_eq!(cached, 0);
    assert!(pf_logits.iter().all(|v| v.is_finite()), "non-finite prefill logits");
    let cos = cosine(&seq_logits, &pf_logits);
    let pf_arg = pf_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32;
    eprintln!(
        "Qwen4 Q4_K_M (Q6_K down_exps + Q4_K PLE + Q5_0 embedded Engram): cos={cos:.6}, m1_arg={seq_arg}, m2_arg={batch_arg}, pf_arg={pf_arg}"
    );
    assert!(cos > 0.995, "prefill vs M=1 cosine too low: {cos}");
    assert_eq!(pf_arg, seq_arg, "prefill vs M=1 argmax mismatch");

    // 4. Greedy plain vs MTP speculative streaming generation parity
    eng.reset_state(&gpu)?;
    let mut plain_toks = Vec::new();
    eng.generate_stream(&gpu, &prompt, 8, None, &mut |t| {
        plain_toks.push(t);
        true
    })?;
    eng.reset_state(&gpu)?;
    let mut mtp_toks = Vec::new();
    let stats = eng.generate_stream_mtp(&gpu, &prompt, 8, 1, &mut |t| {
        mtp_toks.push(t);
        true
    })?;
    eprintln!(
        "Qwen4 Q4_K_M greedy plain={plain_toks:?} mtp={mtp_toks:?} (accepted={}/{})",
        stats.accepted, stats.drafted
    );
    assert_eq!(plain_toks, mtp_toks, "MTP speculative decode diverged from plain greedy decode");

    // 5. Warm GPU PrefixSlot restore parity (`restore_prefix_or_reset` on extended multi-turn prompt)
    let mut ext_prompt = prompt.clone();
    ext_prompt.extend_from_slice(&[7, 19, 43, 91]);
    let hit = eng.restore_prefix_or_reset(&gpu, &ext_prompt, false)?;
    assert_eq!(hit, prompt.len(), "expected 20-token GPU PrefixSlot hit");
    let mut warm_toks = Vec::new();
    eng.generate_stream(&gpu, &ext_prompt[hit..], 4, None, &mut |t| {
        warm_toks.push(t);
        true
    })?;
    eng.reset_state(&gpu)?;
    let mut cold_toks = Vec::new();
    eng.generate_stream(&gpu, &ext_prompt, 4, None, &mut |t| {
        cold_toks.push(t);
        true
    })?;
    assert_eq!(warm_toks, cold_toks, "warm PrefixSlot restore diverged from cold prefill");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// The other toys have 2 query heads a KV head, which the M5 attention kernels don't take, so only this test runs those in
/// the engine: prompts against M=1 and batches of questions against each alone, dense and (past 18 tokens) through lists.
#[test]
fn qwen4_prefill_with_real_attention_heads_matches_single_steps() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };
    let tmp = tempfile::tempdir()?;
    let g = Gguf::open(&build_q4km_wide(tmp.path(), false, false, 2048, 16)?)?;
    let qsc = tmp.path().join("toy.qsc");
    sidecar::build(&g, &qsc, 16384)?;
    let sc = Sidecar::open(&qsc)?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 256, 8, None, false)?;
    // With these tokens the kernels of other GPUs keep to M=1 at every length from 9 to 200 too. Others leave some lengths
    // at a near-tie of experts, where a rounding decides.
    let toks: Vec<u32> = (0..200).map(|i| ((i * 11 + 5) % 120) as u32).collect();
    eng.reset_state(&gpu)?;
    let mut want = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        want.push(eng.step_logits(&gpu, t, i as u32)?.1);
    }
    for n in [9usize, 16, 18, 33, 47, 64, 101, 200] {
        eng.reset_state(&gpu)?;
        let (got, _) = eng.eval_logits(&gpu, &toks[..n])?;
        let cos = cosine(&want[n - 1], &got);
        eprintln!("16 heads, prompt of {n}: logit cosine vs M=1 {cos:.6}");
        assert!(cos > 0.9995, "prompt of {n}: prefill logits diverge from M=1 (cosine {cos})");
    }
    for pre in [17usize, 62] {
        let questions: Vec<Vec<u32>> = [9u32, 17, 12, 30].iter().map(|&n| (0..n).map(|j| (j * 17 + n) % 120).collect()).collect();
        let refs: Vec<&[u32]> = questions.iter().map(|q| q.as_slice()).collect();
        let (batch, _) = eng.eval_logits_batch(&gpu, &toks[..pre], &refs)?;
        for (q, got) in questions.iter().zip(&batch) {
            let (alone, hit) = eng.eval_logits(&gpu, &[&toks[..pre], q].concat())?;
            assert_eq!(hit, pre);
            let apart = alone.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(apart < 1e-3, "question of {} tokens after {pre}: {apart} from its own run", q.len());
        }
    }
    Ok(())
}

/// Prefill against M=1 with the shaders macOS 15 compiles, whose MoE tiles take other sizes and read other inputs.
#[cfg(target_os = "macos")]
#[test]
fn qwen4_prefill_matches_single_steps_as_on_macos_15() {
    common::rerun_as_macos_15("qwen4_q4km_q6k_experts_and_quantized_ple_3way_parity");
}

/// Teacher-forced verify at M=2/4/8 against M=1, with quantized and with BF16 PLE projections (as in the UD GGUFs).
/// The M5 verify tiles once ran every BF16 projection on quantized activations, which nothing writes for a BF16 PLE.
#[test]
fn qwen4_verify_widths_match_single_step_logits() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };
    for bf16_ple in [false, true] {
        let tmp = tempfile::tempdir()?;
        let g = Gguf::open(&build_q4km(tmp.path(), false, bf16_ple)?)?;
        let qsc = tmp.path().join("toy.qsc");
        sidecar::build(&g, &qsc, 16384)?;
        let sc = Sidecar::open(&qsc)?;
        let cfg = Qwen4Config::from_gguf(&g)?;
        let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 256, 8, None, true)?;
        let toks: Vec<u32> = (0..48).map(|i| ((i * 7 + 3) % 120) as u32).collect();
        eng.reset_state(&gpu)?;
        let mut want = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            want.push(eng.step_logits(&gpu, t, i as u32)?.1);
        }
        for m in [2usize, 4, 8] {
            eng.reset_state(&gpu)?;
            let mut cos = Vec::new();
            for (c, chunk) in toks.chunks_exact(m).enumerate() {
                let mut lg = Vec::new();
                eng.step_verify_slice(&gpu, chunk, (c * m) as u32, Some(&mut lg))?;
                eng.commit_state(&gpu, m)?;
                for (j, got) in lg.chunks_exact(cfg.vocab_size as usize).enumerate() {
                    cos.push(cosine(&want[c * m + j], got));
                }
            }
            let worst = cos.iter().fold(1.0, |a: f64, &b| a.min(b));
            eprintln!("bf16_ple={bf16_ple} M={m}: worst logit cosine vs M=1 {worst:.6}");
            assert!(worst > 0.985, "bf16_ple={bf16_ple} M={m}: verify logits diverge from M=1 (cosine {worst})");
        }
    }
    Ok(())
}

/// Synthesize well-scaled valid raw ggml bytes for any of the 22 canonical formats (`rows * k`).
fn synth_raw_ggml(canon: quant::Canonical, rows: usize, k: usize, seed: u64) -> Vec<u8> {
    use quant::Canonical::*;
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let nb = k / be;
    let mut raw = vec![0u8; rows * nb * bb];
    let mut s = seed | 1;
    let mut next_b = || -> u8 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 24) as u8
    };
    for idx in 0..(rows * nb) {
        let off = idx * bb;
        let d_small = f16::from_f32(0.015 + 0.002 * ((idx % 5) as f32)).to_le_bytes();
        let m_small = f16::from_f32(-0.01 + 0.003 * ((idx % 3) as f32)).to_le_bytes();
        match canon {
            F32 => {
                let v = (((idx * 31) % 100) as f32 - 50.0) * 0.005;
                raw[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
            F16 => {
                let v = f16::from_f32((((idx * 31) % 100) as f32 - 50.0) * 0.005);
                raw[off..off + 2].copy_from_slice(&v.to_le_bytes());
            }
            Bf16 => {
                let v = (((idx * 31) % 100) as f32 - 50.0) * 0.005;
                let bits = (v.to_bits() >> 16) as u16;
                raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
            Q8 | Iq4Nl => {
                let d_q8 = f16::from_f32(0.0005 + 0.0001 * ((idx % 5) as f32)).to_le_bytes();
                raw[off..off + 2].copy_from_slice(&d_q8);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Q4_0 | Iq2Xxs | Iq3Xxs => {
                let d_iq = f16::from_f32(0.002 + 0.0003 * ((idx % 5) as f32)).to_le_bytes();
                raw[off..off + 2].copy_from_slice(&d_iq);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Q4_1 => {
                raw[off..off + 2].copy_from_slice(&d_small);
                raw[off + 2..off + 4].copy_from_slice(&m_small);
                for j in 4..bb {
                    raw[off + j] = next_b();
                }
            }
            Q5_0 => {
                raw[off..off + 2].copy_from_slice(&d_small);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Q5_1 => {
                raw[off..off + 2].copy_from_slice(&d_small);
                raw[off + 2..off + 4].copy_from_slice(&m_small);
                for j in 4..bb {
                    raw[off + j] = next_b();
                }
            }
            Q2K => {
                for j in 0..80 {
                    raw[off + j] = next_b();
                }
                raw[off + 80..off + 82].copy_from_slice(&d_small);
                raw[off + 82..off + 84].copy_from_slice(&f16::from_f32(0.008).to_le_bytes());
            }
            Q3K => {
                for j in 0..108 {
                    raw[off + j] = next_b();
                }
                raw[off + 108..off + 110].copy_from_slice(&d_small);
            }
            Q4K | Q5K => {
                raw[off..off + 2].copy_from_slice(&d_small);
                raw[off + 2..off + 4].copy_from_slice(&f16::from_f32(0.008).to_le_bytes());
                for j in 4..bb {
                    raw[off + j] = next_b();
                }
            }
            Q6K => {
                for j in 0..192 {
                    raw[off + j] = next_b();
                }
                for j in 192..208 {
                    raw[off + j] = ((next_b() as i8) / 8) as u8;
                }
                raw[off + 208..off + 210].copy_from_slice(&d_small);
            }
            Iq3S => {
                let d_iq3 = f16::from_f32(0.001 + 0.0002 * ((idx % 5) as f32)).to_le_bytes();
                raw[off..off + 2].copy_from_slice(&d_iq3);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Iq4Xs => {
                let d_iq4 = f16::from_f32(0.0002 + 0.00005 * ((idx % 5) as f32)).to_le_bytes();
                raw[off..off + 2].copy_from_slice(&d_iq4);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Iq2Xs | Iq2S => {
                let d_iq2 = f16::from_f32(0.003 + 0.0005 * ((idx % 5) as f32)).to_le_bytes();
                raw[off..off + 2].copy_from_slice(&d_iq2);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Iq1S => {
                let d_iq1 = f16::from_f32(0.003 + 0.0005 * ((idx % 5) as f32)).to_le_bytes();
                raw[off..off + 2].copy_from_slice(&d_iq1);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Iq1M => {
                for j in 0..48 {
                    raw[off + j] = next_b();
                }
                // Pack valid f16 `d` into high 4 bits of each of the 4 u16 scale words!
                let d_bits = f16::from_f32(0.003 + 0.0005 * ((idx % 5) as f32)).to_bits();
                for si in 0..4 {
                    let lo12 = (u16::from(next_b()) | (u16::from(next_b()) << 8)) & 0x0FFF;
                    let hi4 = ((d_bits >> (4 * si)) & 0xF) << 12;
                    let w = lo12 | hi4;
                    raw[off + 48 + si * 2..off + 50 + si * 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            Mxfp4 => {
                raw[off] = 120u8 + (idx as u8 & 0x07u8);
                for j in 1..bb {
                    raw[off + j] = next_b();
                }
            }
            Nvfp4 => unreachable!(),
        }
    }
    raw
}

fn split_streams(canon: quant::Canonical, raw: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let bb = canon.block_bytes() as usize;
    let mut codes = Vec::new();
    let mut params = Vec::new();
    for blk in raw.chunks_exact(bb) {
        for &(st, start, len) in quant::segments(canon) {
            let seg = &blk[start as usize..(start + len) as usize];
            if st == quant::STREAM_CODES {
                codes.extend_from_slice(seg);
            } else {
                params.extend_from_slice(seg);
            }
        }
    }
    (codes, params)
}

#[test]
fn all_21_qwen4_formats_kernel_parity_against_cpu_dequant() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use kernels::inkling::*;
    use kernels::qwen4::*;
    use quant::Canonical::*;
    use vk::Item;

    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };

    let tab = kernels::tables_u32();
    let b_tab = gpu.alloc((tab.len() * 4) as u64)?;
    gpu.write_buf(&b_tab, bytemuck::cast_slice(&tab))?;
    let b_dummy = gpu.alloc(64)?;

    let formats = [
        (Q4_0, MISC_Q4_0, Q4_MM_Q4_0, Q4_MOE_Q4_0),
        (Q4_1, MISC_Q4_1, Q4_MM_Q4_1, Q4_MOE_Q4_1),
        (Q5_0, MISC_Q5_0, Q4_MM_Q5_0, Q4_MOE_Q5_0),
        (Q5_1, MISC_Q5_1, Q4_MM_Q5_1, Q4_MOE_Q5_1),
        (Iq4Nl, MISC_IQ4_NL, Q4_MM_IQ4NL, Q4_MOE_IQ4NL),
        (Iq4Xs, MISC_IQ4_XS, Q4_MM_IQ4XS, Q4_MOE_IQ4XS),
        (Q2K, MISC_Q2_K, Q4_MM_Q2K, Q4_MOE_Q2K),
        (Q3K, MISC_Q3_K, Q4_MM_Q3K, Q4_MOE_Q3K),
        (Q4K, MISC_Q4_K, Q4_MM_Q4K, Q4_MOE_Q4K),
        (Q5K, MISC_Q5_K, Q4_MM_Q5K, Q4_MOE_Q5K),
        (Q6K, MISC_Q6_K, Q4_MM_Q6K, Q4_MOE_Q6K),
        (Q8, MISC_Q8_0, Q4_MM_Q8, Q4_MOE_Q8),
        (Iq3S, MISC_IQ3_S, Q4_MM_IQ3S, Q4_MOE_IQ3S),
        (Iq3Xxs, MISC_IQ3_XXS, Q4_MM_IQ3XXS, Q4_MOE_IQ3XXS),
        (Iq2S, MISC_IQ2_S, Q4_MM_IQ2S, Q4_MOE_IQ2S),
        (Iq2Xs, MISC_IQ2_XS, Q4_MM_IQ2XS, Q4_MOE_IQ2XS),
        (Iq2Xxs, MISC_IQ2_XXS, Q4_MM_IQ2XXS, Q4_MOE_IQ2XXS),
        (Iq1S, MISC_IQ1_S, Q4_MM_IQ1S, Q4_MOE_IQ1S),
        (Iq1M, MISC_IQ1_M, Q4_MM_IQ1M, Q4_MOE_IQ1M),
        (Bf16, MISC_BF16, Q4_MM_BF16, Q4_MOE_BF16),
        (F16, MISC_F16, Q4_MM_F16, Q4_MOE_F16),
    ];

    let rows = 128usize;
    let k = 512usize;
    let n_tok = 8usize;
    let x_f32: Vec<f32> = (0..n_tok * k).map(|i| ((i as f32) * 0.017).sin() * 0.6).collect();
    let x_f16_bits: Vec<u16> = x_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let x_f16_deq: Vec<f32> = x_f16_bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let (qa, sa) = quant::quantize_acts(&x_f32[..k]);
    let x_q8_deq: Vec<f32> = (0..k).map(|i| qa[i] as f32 * sa[i / 32]).collect();

    let b_q8 = gpu.alloc(qa.len() as u64)?;
    gpu.write_buf(&b_q8, bytemuck::cast_slice(&qa))?;
    let b_sa = gpu.alloc((sa.len() * 4) as u64)?;
    gpu.write_buf(&b_sa, bytemuck::cast_slice(&sa))?;
    let b_xf16 = gpu.alloc((x_f16_bits.len() * 2) as u64)?;
    gpu.write_buf(&b_xf16, bytemuck::cast_slice(&x_f16_bits))?;
    let b_ids = gpu.alloc(16)?;
    gpu.write_buf(&b_ids, bytemuck::cast_slice(&[0u32; 4]))?;
    let b_rw = gpu.alloc(16)?;
    gpu.write_buf(&b_rw, bytemuck::cast_slice(&[1.0f32; 4]))?;

    // Tile table for 1-expert 128-row MoE GEMM over `n_tok` slots (`k_exp = 1`: slot == tok)
    let sslots: Vec<u32> = (0..n_tok as u32).collect();
    let ttab: Vec<u32> = vec![1, 0, 0, n_tok as u32];
    let b_sslots = gpu.alloc((sslots.len() * 4) as u64)?;
    gpu.write_buf(&b_sslots, bytemuck::cast_slice(&sslots))?;
    let b_ttab = gpu.alloc((ttab.len() * 4) as u64)?;
    gpu.write_buf(&b_ttab, bytemuck::cast_slice(&ttab))?;

    for (fi, &(canon, misc_id, mm_id, moe_id)) in formats.iter().enumerate() {
        let raw = synth_raw_ggml(canon, rows, k, 700 + fi as u64);
        let (codes, params) = split_streams(canon, &raw);
        let row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
        let mut w_f32 = vec![0.0f32; rows * k];
        for r in 0..rows {
            quant::dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut w_f32[r * k..(r + 1) * k]);
        }

        let b_codes = gpu.alloc((codes.len().next_multiple_of(4).max(4)) as u64)?;
        let mut cpad = vec![0u8; codes.len().next_multiple_of(4).max(4)];
        cpad[..codes.len()].copy_from_slice(&codes);
        gpu.write_buf(&b_codes, &cpad)?;
        let b_params = gpu.alloc((params.len().next_multiple_of(4).max(4)) as u64)?;
        if !params.is_empty() {
            let mut ppad = vec![0u8; params.len().next_multiple_of(4).max(4)];
            ppad[..params.len()].copy_from_slice(&params);
            gpu.write_buf(&b_params, &ppad)?;
        }

        // 1. gemv_id_misc parity vs CPU dequant_row * x_q8_deq
        let b_out = gpu.alloc((rows * 4) as u64)?;
        let nb = if matches!(canon, Bf16 | F16) {
            (k / 32) as u32
        } else {
            (k / canon.block_elems() as usize) as u32
        };
        let p_misc = pipe_id_misc_m_tab(&gpu, misc_id, 1, &b_codes, &b_params, &b_q8, &b_sa, &b_ids, &b_rw, &b_out, &b_tab)?;
        let pc_misc = PcIdMisc { n_rows: rows as u32, n_blocks: nb, act_stride_u32: 0, sa_stride: 0, apply_rw: 0 };
        gpu.run_items(&[Item::Dispatch2(&p_misc, bytemuck::bytes_of(&pc_misc), (rows as u32).div_ceil(8), 1, false)], 1)?;
        let mut gpu_misc = vec![0.0f32; rows];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut gpu_misc))?;
        let cpu_misc: Vec<f32> = (0..rows)
            .map(|r| w_f32[r * k..(r + 1) * k].iter().zip(&x_q8_deq).map(|(&w, &x)| w * x).sum())
            .collect();
        let cos_misc = cosine(&cpu_misc, &gpu_misc);
        assert!(cos_misc > 0.9999, "gemv_id_misc {canon:?} cosine too low: {cos_misc}");

        // 2. qwen4_mm + qwen4_moe_mm hardware-matrix prefill parity (both Vulkan CoopMat and Metal 4!)
        if gpu.coopmat.supported {
            let wr = &w_f32;
            let cpu_mm: Vec<f32> = (0..n_tok)
                .flat_map(|t| {
                    let xt = &x_f16_deq[t * k..(t + 1) * k];
                    (0..rows).map(move |r| wr[r * k..(r + 1) * k].iter().zip(xt).map(|(&w, &x)| w * x).sum::<f32>())
                })
                .collect();

            let b_mm_out = gpu.alloc((n_tok * rows * 4) as u64)?;
            let p_mm = pipe_q4_mm(&gpu, mm_id, true, 0, 64, 64, &b_codes, &b_params, &b_xf16, &b_mm_out, &b_tab, &b_dummy)?;
            let pc_mm = PcQ4Mm { m: rows as u32, n: n_tok as u32, k: k as u32, split_k: 1, hc: 1 };
            gpu.run_items(&[Item::Dispatch3(&p_mm, bytemuck::bytes_of(&pc_mm), (rows as u32).div_ceil(64), (n_tok as u32).div_ceil(64), 1, false)], 1)?;
            let mut gpu_mm = vec![0.0f32; n_tok * rows];
            gpu.read_buf(&b_mm_out, bytemuck::cast_slice_mut(&mut gpu_mm))?;
            let cos_mm = cosine(&cpu_mm, &gpu_mm);
            assert!(cos_mm > 0.9995, "qwen4_mm {canon:?} cosine too low: {cos_mm}");

            // qwen4_moe_mm MODE=0 writes packed FP16 `[n_tok, rows]`
            let b_moe_out = gpu.alloc((n_tok * rows * 2) as u64)?;
            let p_moe = pipe_q4_moe_mm_ws(&gpu, 0, moe_id, 32, true, &b_codes, &b_params, &b_xf16, &b_sslots, &b_ttab, &b_dummy, &b_moe_out, &b_tab)?;
            let pc_moe = PcQ4MoeMm { m: rows as u32, k: k as u32, k_exp: 1 };
            gpu.run_items(&[Item::Dispatch2(&p_moe, bytemuck::bytes_of(&pc_moe), 1, (rows as u32).div_ceil(128), false)], 1)?;
            let mut gpu_moe_f16 = vec![0u16; n_tok * rows];
            gpu.read_buf(&b_moe_out, bytemuck::cast_slice_mut(&mut gpu_moe_f16))?;
            for mrep in 0..8 {
                gpu.run_items(&[Item::Dispatch2(&p_moe, bytemuck::bytes_of(&pc_moe), 1, (rows as u32).div_ceil(128), false)], 1)?;
                let mut g2 = vec![0u16; n_tok * rows];
                gpu.read_buf(&b_moe_out, bytemuck::cast_slice_mut(&mut g2))?;
                assert_eq!(g2, gpu_moe_f16, "qwen4_moe_mm MODE=0 {canon:?} non-det on mrep {mrep}");
            }
            let gpu_moe: Vec<f32> = gpu_moe_f16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let cos_moe = cosine(&cpu_mm, &gpu_moe);
            assert!(cos_moe > 0.9995, "qwen4_moe_mm {canon:?} cosine too low: {cos_moe}");
        }
    }
    eprintln!("ALL 21 Qwen4 formats passed gemv_id_misc + qwen4_mm + qwen4_moe_mm parity on GPU!");
    Ok(())
}

#[test]
fn qwen4_3shard_split_and_exotic_quants_end_to_end_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use quant::Canonical::*;
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };

    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_3shard_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    // Build ggml-org style 3-shard split:
    // - shard 1 (`-00001-of-00003.gguf`): metadata only (`0` tensors!)
    // - shard 2 (`-00002-of-00003.gguf`): token_embd + blk.0 + blk.1 + Q4_0 per_layer_token_embd.weight
    // - shard 3 (`-00003-of-00003.gguf`): blk.2 + blk.3 (MTP) + output head
    // Exercising IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q3_K, Q4_0, Q4_1, Q5_1, IQ4_NL, BF16, F16!
    let (n_embd, hc, lr, vocab, n_trunk, block_count) = (256usize, 4usize, 256usize, 256usize, 3usize, 4usize);
    let hc_dim = hc * n_embd;
    let (nk, nv, ds) = (2usize, 4usize, 128usize);
    let (val_dim, conv_dim) = (nv * ds, 2 * nk * ds + nv * ds);
    let qkvz_dim = conv_dim + val_dim;
    let (nh, nkv, hd, idx_h, idx_hd) = (4usize, 2usize, 256usize, 4usize, 128usize);
    let (n_exp, top_k, n_ff, n_ff_sh) = (16usize, 8usize, 256usize, 256usize);
    let (ple_n_heads, ple_hd) = (8usize, 32usize);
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
    macro_rules! kv { ($e:expr_2021) => {{ $e; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen4-3Shard-AllQuants"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", n_trunk as u32));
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

    fn ggml_id(c: quant::Canonical) -> u32 {
        use quant::Canonical::*;
        match c {
            F32 => 0, F16 => 1, Q4_0 => 2, Q4_1 => 3, Q5_0 => 6, Q5_1 => 7, Q8 => 8,
            Q2K => 10, Q3K => 11, Q4K => 12, Q5K => 13, Q6K => 14,
            Iq2Xxs => 16, Iq2Xs => 17, Iq3Xxs => 18, Iq1S => 19, Iq4Nl => 20,
            Iq3S => 21, Iq2S => 22, Iq4Xs => 23, Iq1M => 29, Bf16 => 30, Mxfp4 => 39, Nvfp4 => 40,
        }
    }
    fn mk_t(seed: &mut u64, name: String, dims: Vec<u64>, canon: quant::Canonical) -> TensorDef {
        *seed += 1;
        let k = dims[0] as usize;
        let rows: usize = dims[1..].iter().product::<u64>().max(1) as usize;
        TensorDef { name, dims, ty: ggml_id(canon), bytes: synth_raw_ggml(canon, rows, k, *seed) }
    }
    fn mk_f32(seed: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32) -> TensorDef {
        *seed += 1;
        let ne: usize = dims.iter().product::<u64>() as usize;
        let vals: Vec<f32> = gen_f32(ne, *seed, scale).into_iter().map(|v| v + bias).collect();
        TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() }
    }

    let mut seed = 900u64;
    let mut s2 = Vec::<TensorDef>::new();
    let mut s3 = Vec::<TensorDef>::new();
    let mut s_mtp = Vec::<TensorDef>::new();

    s2.push(mk_t(&mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Iq4Nl));
    // Q4_0 PLE table inside shard 2 (alongside blk.0 & blk.1 — exact ggml-org 3-shard layout!)
    s2.push(mk_t(&mut seed, "per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_total_rows as u64], Q4_0));

    let exp_triples = [
        (Iq1S, Iq1M, Iq2S),       // blk.0: 1-bit & 2-bit IQ routed experts!
        (Iq2Xxs, Iq2Xs, Iq3Xxs),  // blk.1: 2-bit & 3-bit IQ routed experts!
        (Q2K, Q3K, Bf16),         // blk.2: Q2_K, Q3_K, and unquantized BF16 routed experts!
        (Q4_0, Q4_1, Q5_1),       // blk.3 (MTP): legacy Q4_0 / Q4_1 / Q5_1 routed experts!
    ];
    let sh_triples = [
        (Q4_0, Q4_1, Q5_1),
        (Iq2S, Iq3S, Iq4Nl),
        (Q2K, Q3K, F16),
        (Iq1M, Iq2Xs, Bf16),
    ];

    for il in 0..block_count {
        let dst = if il < 2 {
            &mut s2
        } else if il < n_trunk {
            &mut s3
        } else {
            &mut s_mtp
        };
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            dst.push(mk_t(&mut seed, p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], Q4_0));
            dst.push(mk_t(&mut seed, p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], Q5_1));
            dst.push(mk_f32(&mut seed, p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("ple_conv1d.weight"), vec![4, hc_dim as u64], F16));
        }
        if il == n_trunk {
            dst.push(mk_f32(&mut seed, p("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("nextn.hnorm.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], Q4_0));
            dst.push(mk_f32(&mut seed, p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], Q4_0));
            dst.push(mk_t(&mut seed, p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], Q4_1));
        }

        dst.push(mk_f32(&mut seed, p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
        dst.push(mk_t(&mut seed, p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], if il == 3 { Q4_0 } else { Bf16 }));
        dst.push(mk_t(&mut seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], Bf16));

        if il < 2 {
            dst.push(mk_t(&mut seed, p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], if il == 0 { Q3K } else { Iq3Xxs }));
            dst.push(mk_t(&mut seed, p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * nv) as u64], Bf16));
            dst.push(mk_f32(&mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.12, 0.0));
            dst.push(mk_f32(&mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.2, -0.5));
            dst.push(mk_f32(&mut seed, p("ssm_a"), vec![nv as u64], 0.1, -0.4));
            dst.push(mk_f32(&mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], if il == 0 { Iq4Nl } else { Bf16 }));
        } else {
            dst.push(mk_t(&mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], Q4_0));
            dst.push(mk_t(&mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], Q4_1));
            dst.push(mk_t(&mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], Q5_1));
            dst.push(mk_f32(&mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], Bf16));
            dst.push(mk_t(&mut seed, p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], Bf16));
            dst.push(mk_f32(&mut seed, p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], Q2K));
        }

        dst.push(mk_f32(&mut seed, p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
        dst.push(mk_t(&mut seed, p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], Bf16));
        dst.push(mk_t(&mut seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], Bf16));

        let (eg, eu, ed) = exp_triples[il];
        let (sg, su, sd) = sh_triples[il];
        dst.push(mk_f32(&mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.15, 0.0));
        dst.push(mk_t(&mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], eg));
        dst.push(mk_t(&mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], eu));
        dst.push(mk_t(&mut seed, p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], ed));
        dst.push(mk_f32(&mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0));
        dst.push(mk_t(&mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], sg));
        dst.push(mk_t(&mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], su));
        dst.push(mk_t(&mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], sd));
    }

    s3.push(mk_f32(&mut seed, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.15, 1.0));
    s3.push(mk_t(&mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], Bf16));
    s3.push(mk_t(&mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], Bf16));
    s3.push(mk_t(&mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q8));

    let p1 = tmp.join("Qwen4-AllQuants-00001-of-00003.gguf");
    let p2 = tmp.join("Qwen4-AllQuants-00002-of-00003.gguf");
    let p3 = tmp.join("Qwen4-AllQuants-00003-of-00003.gguf");
    let p_mtp = tmp.join("mtp-Qwen4-AllQuants-Q4_0.gguf");
    let mut min_kv = Vec::new();
    put_kv_str(&mut min_kv, "general.architecture", "qwen4exp");
    write_gguf(&p1, &kv, n_kv, &[])?;
    write_gguf(&p2, &min_kv, 1, &s2)?;
    write_gguf(&p3, &min_kv, 1, &s3)?;
    write_gguf(&p_mtp, &min_kv, 1, &s_mtp)?;

    let g = Gguf::open(&p1)?;
    // `per_layer_token_embd.weight` in secondary shard 2 must NOT be duplicated into `.qsc`!
    assert!(
        !g.tensors.iter().any(|t| t.name == "per_layer_token_embd.weight"),
        "secondary-shard PLE table should stay out of .qsc sidecar"
    );
    let qsc_path = tmp.join("Qwen4-AllQuants.qsc");
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    assert_eq!(cfg.nextn_layers, 0, "base 3-shard model has external MTP only");

    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 256, 2, None, true)?;
    assert!(eng.has_mtp, "expected external mtp-*.gguf auto-discovery to enable MTP!");
    let prompt: Vec<u32> = (0..18).map(|i| ((i * 11 + 5) % 120) as u32).collect();

    // 1. M=1 sequential
    eng.reset_state(&gpu)?;
    let mut seq_arg = 0u32;
    let mut seq_logits = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        let (a, lg, _) = eng.step_logits(&gpu, t, i as u32)?;
        seq_arg = a;
        seq_logits = lg;
    }

    // 2. M=2 batched decode
    eng.reset_state(&gpu)?;
    let mut batch_arg = 0u32;
    for (ci, chunk) in prompt.chunks_exact(2).enumerate() {
        let (args, _) = eng.step_batch(&gpu, chunk, (ci * 2) as u32)?;
        eng.commit_state(&gpu, 2)?;
        batch_arg = args[1];
    }
    assert_eq!(batch_arg, seq_arg, "3-shard AllQuants M=2 vs M=1 argmax mismatch");

    // 3. Hardware-matrix prefill (`simdgroup_matrix` across IQ1/IQ2/IQ3/Q2K/Q3K/Q4_0/Q4_1/Q5_1/BF16/F16!)
    eng.reset_state(&gpu)?;
    let (pf_logits, _) = eng.eval_logits(&gpu, &prompt)?;
    let cos = cosine(&seq_logits, &pf_logits);
    let pf_arg = pf_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32;
    eprintln!("Qwen4 3-Shard All-Quants (IQ1_S..BF16): cos={cos:.6}, m1={seq_arg}, m2={batch_arg}, pf={pf_arg}");
    assert!(cos > 0.995, "3-shard AllQuants prefill cosine too low: {cos}");
    assert_eq!(pf_arg, seq_arg, "3-shard AllQuants prefill vs M=1 argmax mismatch");

    // 4. Plain vs MTP speculative parity
    eng.reset_state(&gpu)?;
    let mut plain_toks = Vec::new();
    eng.generate_stream(&gpu, &prompt, 6, None, &mut |t| {
        plain_toks.push(t);
        true
    })?;
    eng.reset_state(&gpu)?;
    let mut mtp_toks = Vec::new();
    eng.generate_stream_mtp(&gpu, &prompt, 6, 1, &mut |t| {
        mtp_toks.push(t);
        true
    })?;
    assert_eq!(plain_toks, mtp_toks, "3-shard AllQuants MTP diverged from plain greedy");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

fn build_toy_dflash2_gguf(dir: &Path) -> Result<std::path::PathBuf> {
    build_toy_dflash2(dir, 1.0)
}

/// `out_norm` scales the drafter's output: at 1 the toy is all but certain of one token, near 0 it knows nothing.
fn build_toy_dflash2(dir: &Path, out_norm: f32) -> Result<std::path::PathBuf> {
    use quant::Canonical::*;
    let h = 256usize;
    let inter = 512usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 128usize;
    let q_dim = nh * hd; // 512
    let kv_dim = nkv * hd; // 256
    let n_layer = 2usize;
    let conv_k = 2usize;
    let conv_gs = 16usize;
    let dyn_dim = 2 * conv_k * (h / conv_gs); // 64
    let rank = 64usize;
    let vocab = 256usize;
    let n_taps = 2usize; // target_layers = [0, 2]

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv {
        ($e:expr_2021) => {{
            $e;
            n_kv += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "dflash"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Qwen4-DFlash2"));
    kv!(put_kv_u32(&mut kv, "dflash.block_count", n_layer as u32));
    kv!(put_kv_u32(&mut kv, "dflash.embedding_length", h as u32));
    kv!(put_kv_u32(&mut kv, "dflash.feed_forward_length", inter as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.head_count", nh as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.head_count_kv", nkv as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "dflash.attention.sliding_window", 256));
    kv!(put_kv_f32(&mut kv, "dflash.attention.layer_norm_rms_epsilon", 1e-6));
    kv!(put_kv_u32(&mut kv, "dflash.rope.dimension_count", hd as u32));
    kv!(put_kv_f32(&mut kv, "dflash.rope.freq_base", 10_000_000.0));
    kv!(put_kv_u32(&mut kv, "dflash.block_size", 8));
    kv!(put_kv_u32(&mut kv, "dflash.conv_kernel_size", conv_k as u32));
    kv!(put_kv_u32(&mut kv, "dflash.conv_group_size", conv_gs as u32));
    kv!(put_kv_u32(&mut kv, "dflash.selector_rank", rank as u32));
    kv!(put_kv_u32(&mut kv, "dflash.selector_top_k", 16));
    kv!(put_kv_f32(&mut kv, "dflash.logit_scale", 1.0));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", 127));
    kv!(put_kv_u32_arr(&mut kv, "dflash.target_layers", &[0, 2]));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 1700u64;
    macro_rules! push_f32 {
        ($name:expr_2021, $dims:expr_2021, $scale:expr_2021, $bias:expr_2021) => {{
            seed += 1;
            let dims: Vec<u64> = $dims;
            let ne: usize = dims.iter().product::<u64>() as usize;
            let vals: Vec<f32> = gen_f32(ne, seed, $scale).into_iter().map(|v| v + $bias).collect();
            tensors.push(TensorDef { name: $name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
        }};
    }
    macro_rules! push_q4k {
        ($name:expr_2021, $dims:expr_2021) => {{
            seed += 1;
            let dims: Vec<u64> = $dims;
            let k = dims[0] as usize;
            let rows: usize = dims[1..].iter().product::<u64>().max(1) as usize;
            tensors.push(TensorDef { name: $name, dims, ty: 12, bytes: pack_q4_k(rows * k, seed, 0.05) });
        }};
    }
    macro_rules! push_q8 {
        ($name:expr_2021, $dims:expr_2021) => {{
            seed += 1;
            let dims: Vec<u64> = $dims;
            let k = dims[0] as usize;
            let rows: usize = dims[1..].iter().product::<u64>().max(1) as usize;
            tensors.push(TensorDef { name: $name, dims, ty: 8, bytes: synth_raw_ggml(Q8, rows, k, seed) });
        }};
    }

    push_q4k!("fc.weight".into(), vec![(n_taps * h) as u64, h as u64]);
    push_f32!("enc.output_norm.weight".into(), vec![h as u64], 0.1, 1.0);
    push_f32!("output_norm.weight".into(), vec![h as u64], 0.1 * out_norm, out_norm);
    push_q4k!("selector_hidden.weight".into(), vec![h as u64, rank as u64]);
    push_q8!("selector_predecessor.weight".into(), vec![rank as u64, vocab as u64]);
    push_q8!("selector_successor.weight".into(), vec![rank as u64, vocab as u64]);

    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32!(p("attn_norm.weight"), vec![h as u64], 0.1, 1.0);
        push_f32!(p("ffn_norm.weight"), vec![h as u64], 0.1, 1.0);
        push_f32!(p("attn_conv_base"), vec![h as u64, conv_k as u64, 2], 0.08, 0.0);
        push_q4k!(p("attn_conv_proj.weight"), vec![h as u64, dyn_dim as u64]);
        push_q4k!(p("attn_q.weight"), vec![h as u64, q_dim as u64]);
        push_q4k!(p("attn_k.weight"), vec![h as u64, kv_dim as u64]);
        push_q4k!(p("attn_v.weight"), vec![h as u64, kv_dim as u64]);
        push_q4k!(p("attn_output.weight"), vec![q_dim as u64, h as u64]);
        push_f32!(p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32!(p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0);
        push_f32!(p("ffn_conv_base"), vec![h as u64, conv_k as u64, 2], 0.08, 0.0);
        push_q4k!(p("ffn_conv_proj.weight"), vec![h as u64, dyn_dim as u64]);
        push_q4k!(p("ffn_gate.weight"), vec![h as u64, inter as u64]);
        push_q4k!(p("ffn_up.weight"), vec![h as u64, inter as u64]);
        push_q4k!(p("ffn_down.weight"), vec![inter as u64, h as u64]);
    }

    let mtp_dir = dir.join("MTP");
    std::fs::create_dir_all(&mtp_dir)?;
    let df_path = mtp_dir.join("dflash-Qwen4-Toy-Q4_K_M.gguf");
    write_gguf(&df_path, &kv, n_kv, &tensors)?;
    Ok(df_path)
}

#[test]
fn qwen4_dflash2_replay_ssm_burst_edit_and_rejection_sampling_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use model::sample::SampleCfg;

    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(_) => return Ok(()),
    };
    if !gpu.coopmat.supported {
        return Ok(());
    }

    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_df2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    let gguf_path = build_single_file_qwen4_q4km(&tmp)?;
    let _df2_path = build_toy_dflash2_gguf(&tmp)?;
    let qsc_path = tmp.join("Qwen4-Toy-Q4_K_M.qsc");
    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    // Auto-discovers `MTP/dflash-Qwen4-Toy-Q4_K_M.gguf`, skips MTP to save UMA, enables batch_m=8 + FP16 GDN + ReplaySSM!
    let mut eng = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 256, 8, None, true, None)?;
    assert!(eng.dflash2.is_some(), "expected auto-discovered MTP/dflash-*.gguf to load Qwen4DFlash2Gpu");
    assert!(!eng.has_mtp, "expected inline MTP to be skipped when DFlash2 is active");
    assert_eq!(eng.batch_m, 8);
    if cfg!(target_os = "macos") {
        assert!(eng.gdn_f16 && eng.replay_ssm);
    }

    let prompt: Vec<u32> = (0..20).map(|i| ((i * 9 + 7) % 110) as u32).collect();

    // 1. Plain greedy reference (`M=1` after prefill)
    eng.reset_state(&gpu)?;
    let mut plain_toks = Vec::new();
    eng.generate_stream(&gpu, &prompt, 12, None, &mut |t| {
        plain_toks.push(t);
        true
    })?;

    // 2. DFlash 2 block-8 speculative decoding (`propose_block` + bilinear Markov walk + `M=8` `ReplaySSM` verify + tap commit)!
    eng.reset_state(&gpu)?;
    let mut df2_toks = Vec::new();
    let st_df2 = eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 12, 7, None, None, &[], &mut |t| {
        df2_toks.push(t);
        true
    })?;
    eprintln!(
        "Qwen4 DFlash2 greedy: plain={plain_toks:?} df2={df2_toks:?} (rounds={}, drafted={}, accepted={})",
        st_df2.rounds, st_df2.drafted, st_df2.accepted
    );
    assert!(st_df2.rounds > 0 && st_df2.drafted >= 7, "expected DFlash2 block-8 rounds to execute");
    assert_eq!(plain_toks, df2_toks, "DFlash2 block-8 speculative greedy diverged from plain M=1 greedy!");
    // Confirm DFlash 2 drafter actually computed real finite non-zero proposals (not CN==0 zeroed GEMMs or NaN!).
    {
        let mut df_probe = Vec::new();
        let anchor_emb = gen_f32(cfg.n_embd as usize, 9991, 0.25);
        eng.dflash2.as_mut().unwrap().propose_block(&gpu, plain_toks[0], &anchor_emb, prompt.len() as u32, &mut df_probe)?;
        eprintln!("Qwen4 DFlash2 probe block: {df_probe:?}");
        assert_eq!(df_probe.len(), 8);
        assert!(
            df_probe[1..].iter().any(|&t| t != 0),
            "expected non-degenerate DFlash2 block-8 draft proposals, got {df_probe:?}"
        );
    }

    // 3. OpenAI `"prediction"` / `ShadowBurstDrafter` fast path: feed `[prompt_tail | plain_toks]` as `prediction`
    //    and verify 100% burst acceptance + bit-identical output!
    let mut pred_hint = prompt[prompt.len() - 3..].to_vec();
    pred_hint.extend_from_slice(&plain_toks);
    eng.reset_state(&gpu)?;
    let mut burst_toks = Vec::new();
    let st_burst = eng.generate_stream_spec(
        &gpu,
        Some(&sc),
        &prompt,
        12,
        7,
        None,
        Some(&pred_hint),
        &[],
        &mut |t| {
            burst_toks.push(t);
            true
        },
    )?;
    eprintln!(
        "Qwen4 DFlash2 + Predicted-Outputs BurstEdit: rounds={}, accepted={}/{} ({:.1}%)",
        st_burst.rounds,
        st_burst.accepted,
        st_burst.drafted,
        100.0 * st_burst.accepted as f64 / st_burst.drafted.max(1) as f64
    );
    assert_eq!(plain_toks, burst_toks, "BurstEdit prediction speculative output diverged from plain greedy");
    assert_eq!(st_burst.accepted, st_burst.drafted, "expected 100% acceptance on exact Predicted-Outputs hint");
    assert!(st_burst.rounds <= 2, "expected 12 tokens to finish in <=2 M=8 burst rounds, got {}", st_burst.rounds);

    // 4. Multi-turn warm `PrefixSlot` restore WITH `DFlash 2` 10 MiB KV ring snapshot/restore!
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&[31, 42, 53, 64, 75, 86, 97, 108]);
    let hit = eng.restore_prefix_or_reset(&gpu, &turn2, false)?;
    assert_eq!(hit, prompt.len(), "expected warm PrefixSlot hit with DFlash2 KV ring snapshot");
    let mut warm_df2 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &turn2[hit..], 8, 7, None, None, &[], &mut |t| {
        warm_df2.push(t);
        true
    })?;
    eng.reset_state(&gpu)?;
    let mut cold_df2 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &turn2, 8, 7, None, None, &[], &mut |t| {
        cold_df2.push(t);
        true
    })?;
    assert_eq!(warm_df2, cold_df2, "warm PrefixSlot DFlash2 KV restore diverged from cold prefill");

    // 5. Exact `T > 0` Leviathan/Chen speculative rejection sampling (`accept_or_resample_f32`) determinism check!
    let scfg = SampleCfg { temp: 0.7, top_p: 0.9, top_k: 32, min_p: 0.0, presence_penalty: 0.0 };
    eng.reset_state(&gpu)?;
    let mut samp_a = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 10, 7, Some((&scfg, 42)), None, &[], &mut |t| {
        samp_a.push(t);
        true
    })?;
    eng.reset_state(&gpu)?;
    let mut samp_b = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 10, 7, Some((&scfg, 42)), None, &[], &mut |t| {
        samp_b.push(t);
        true
    })?;
    assert_eq!(samp_a.len(), 10);
    assert_eq!(samp_a, samp_b, "seeded T>0 DFlash2 speculative rejection sampling must be deterministic");

    // 6. Multi-chunk (`QWEN4_PF_CHUNK=8` over 24 tokens = 3 chunks: 8 + 8 + 8) unread final-layer (`blk.2`) skip
    //    + async next-chunk PLE `start_prefetch` + PLE row deduplication parity!
    let mut eng_nomtp = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 256, 8, None, false, None)?;
    assert!(eng_nomtp.dflash2.is_none() && !eng_nomtp.has_mtp);
    let long_prompt: Vec<u32> = (0..24).map(|i| ((i * 3) % 7 + 5) as u32).collect(); // high n-gram repetition for PLE dedup!
    eng_nomtp.reset_state(&gpu)?;
    let mut seq24_logits = Vec::new();
    let mut seq24_arg = 0u32;
    for (i, &tok) in long_prompt.iter().enumerate() {
        let (a, lg, _) = eng_nomtp.step_logits(&gpu, tok, i as u32)?;
        seq24_arg = a;
        seq24_logits = lg;
    }
    eng_nomtp.set_prefill_chunk_cap(Some(8));
    eng_nomtp.reset_state(&gpu)?;
    let (pf24_logits, _) = eng_nomtp.eval_logits(&gpu, &long_prompt)?;
    eng_nomtp.set_prefill_chunk_cap(None);
    let cos24 = cosine(&seq24_logits, &pf24_logits);
    let pf24_arg = pf24_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32;
    eprintln!("Qwen4 3-chunk middle-tail-skip + PLE prefetch/dedup: cos={cos24:.6}, m1={seq24_arg}, pf={pf24_arg}");
    assert!(cos24 > 0.9995, "3-chunk unread-last-layer-skip prefill cosine too low: {cos24}");
    assert_eq!(pf24_arg, seq24_arg, "3-chunk unread-last-layer-skip prefill argmax mismatch");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Fast deterministic pseudo-random raw Q4_K bytes (`rows * k` elements, `144 B` per 256 elements) for shape benchmarking.
fn fast_q4k_bytes(n_elems: usize, seed: u64) -> Vec<u8> {
    assert_eq!(n_elems % 256, 0);
    let nb = n_elems / 256;
    let mut out = vec![0x55u8; nb * 144];
    let d = f16::from_f32(0.012).to_le_bytes();
    let m = f16::from_f32(0.004).to_le_bytes();
    let mut s = seed | 1;
    for b in 0..nb {
        let off = b * 144;
        out[off..off + 2].copy_from_slice(&d);
        out[off + 2..off + 4].copy_from_slice(&m);
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let sb = s.to_le_bytes();
        out[off + 4..off + 12].copy_from_slice(&sb);
        out[off + 16..off + 24].copy_from_slice(&sb);
    }
    out
}

fn fast_q8_bytes(n_elems: usize) -> Vec<u8> {
    assert_eq!(n_elems % 32, 0);
    let nb = n_elems / 32;
    let mut out = vec![0x03u8; nb * 34];
    let d = f16::from_f32(0.015).to_le_bytes();
    for b in 0..nb {
        out[b * 34..b * 34 + 2].copy_from_slice(&d);
    }
    out
}

#[test]
#[ignore = "on-demand full-width Qwen4-35B-A3B + 5L DFlash2 before/after performance benchmark"]
fn bench_qwen4_35b_shapes_before_vs_after_on_m4() -> Result<()> {
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let gpu = Gpu::new()?;
    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_perf35b_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    // Exact 100% real `Qwen4-35B-A3B` per-layer dimensions (`[GDN, GDN, GDN, QSA]` = 1/10th of 40L trunk,
    // 65,536 vocab so DFlash2 exercises its exact 49,152-row dynamic UMA shortlist + 5 full H=2048/FFN=6144 layers!):
    let e = 2048usize;
    let hc = 4usize;
    let hc_dim = hc * e; // 8192
    let lr = 256usize;
    let vocab = 65_536usize;
    let n_trunk = 4usize; // [GDN, GDN, GDN, QSA] = exact 3:1 Qwen4-35B-A3B ratio (1/10th of 40 layers)
    let block_count = 5usize; // + 1 inline MTP block (256 experts) for fair Before (MTP) vs After (DFlash2) comparison!
    let nk = 16usize;
    let nv = 32usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 2048
    let val_dim = nv * ds; // 4096
    let conv_dim = 2 * key_dim + val_dim; // 8192
    let qkvz_dim = conv_dim + val_dim; // 12288
    let nh = 32usize;
    let nkv = 4usize;
    let hd = 256usize;
    let idx_h = 16usize;
    let idx_hd = 128usize;
    let n_exp = 256usize;
    let top_k = 8usize;
    let n_ff = 512usize;
    let n_ff_sh = 1024usize;
    let ple_n_heads = 8usize;
    let ple_hd = 256usize;
    let ple_emb_dim = ple_n_heads * ple_hd; // 2048
    let ple_head_vocabs = [4099u64, 4111, 4127, 4129, 4133, 4139, 4153, 4157];
    let mut ple_head_offs = [0u64; 8];
    let mut running = 0u64;
    for (i, &v) in ple_head_vocabs.iter().enumerate() {
        ple_head_offs[i] = running;
        running += v;
    }
    let ple_total_rows = running as usize;

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv {
        ($e:expr_2021) => {{
            $e;
            n_kv += 1;
        }};
    }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Qwen4-35B-A3B-SuperBlock-Bench"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", block_count as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 1));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", e as u32));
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
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 2048));
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, true, false, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 0, 4, 4]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[1]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.ngram_size", 3));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.heads_per_ngram", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length_per_layer_input", ple_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.eos_token_id", 1));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[17, 31, 53]));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocabs));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &ple_head_offs));

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 4200u64;
    macro_rules! t_f32 {
        ($name:expr_2021, $dims:expr_2021, $val:expr_2021) => {{
            let dims: Vec<u64> = $dims;
            let ne: usize = dims.iter().product::<u64>() as usize;
            let vals = vec![$val as f32; ne];
            tensors.push(TensorDef { name: $name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
        }};
    }
    macro_rules! t_bf16 {
        ($name:expr_2021, $dims:expr_2021) => {{
            let dims: Vec<u64> = $dims;
            let ne: usize = dims.iter().product::<u64>() as usize;
            let bits = f16::from_f32(0.01).to_bits();
            let raw = vec![bits; ne];
            tensors.push(TensorDef { name: $name, dims, ty: 30, bytes: bytemuck::cast_slice(&raw).to_vec() });
        }};
    }
    macro_rules! t_q4k {
        ($name:expr_2021, $dims:expr_2021) => {{
            seed += 1;
            let dims: Vec<u64> = $dims;
            let ne: usize = dims.iter().product::<u64>() as usize;
            tensors.push(TensorDef { name: $name, dims, ty: 12, bytes: fast_q4k_bytes(ne, seed) });
        }};
    }

    t_q4k!("token_embd.weight".into(), vec![e as u64, vocab as u64]);
    t_f32!("output_hc_norm.weight".into(), vec![hc_dim as u64], 1.0);
    t_bf16!("output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64]);
    t_bf16!("output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64]);
    t_q4k!("output.weight".into(), vec![e as u64, vocab as u64]);
    t_q4k!("per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_total_rows as u64]);

    for il in 0..block_count {
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            t_q4k!(p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64]);
            t_q4k!(p("ple_value.weight"), vec![ple_emb_dim as u64, e as u64]);
            t_f32!(p("ple_norm_key.weight"), vec![hc_dim as u64], 1.0);
            t_f32!(p("ple_norm_query.weight"), vec![hc_dim as u64], 1.0);
            t_f32!(p("ple_norm_conv.weight"), vec![hc_dim as u64], 1.0);
            t_bf16!(p("ple_conv1d.weight"), vec![4, hc_dim as u64]);
        }
        if il == n_trunk {
            t_f32!(p("nextn.enorm.weight"), vec![e as u64], 1.0);
            t_f32!(p("nextn.hnorm.weight"), vec![hc_dim as u64], 1.0);
            t_q4k!(p("nextn.eh_proj.weight"), vec![(2 * e) as u64, e as u64]);
            t_f32!(p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 1.0);
            t_bf16!(p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64]);
            t_bf16!(p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64]);
        }
        t_f32!(p("hc_attn_norm.weight"), vec![hc_dim as u64], 1.0);
        t_bf16!(p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64]);
        t_bf16!(p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64]);
        if il < 3 {
            t_q4k!(p("attn_qkv_gate.weight"), vec![e as u64, qkvz_dim as u64]);
            t_bf16!(p("ssm_beta_alpha.weight"), vec![e as u64, (2 * nv) as u64]);
            t_f32!(p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.05);
            t_f32!(p("ssm_dt.bias"), vec![nv as u64], -0.5);
            t_f32!(p("ssm_a"), vec![nv as u64], -0.4);
            t_f32!(p("ssm_norm.weight"), vec![ds as u64], 1.0);
            t_q4k!(p("ssm_out.weight"), vec![val_dim as u64, e as u64]);
        } else {
            t_q4k!(p("attn_q.weight"), vec![e as u64, (nh * 2 * hd) as u64]);
            t_q4k!(p("attn_k.weight"), vec![e as u64, (nkv * hd) as u64]);
            t_q4k!(p("attn_v.weight"), vec![e as u64, (nkv * hd) as u64]);
            t_f32!(p("attn_q_norm.weight"), vec![hd as u64], 1.0);
            t_f32!(p("attn_k_norm.weight"), vec![hd as u64], 1.0);
            t_bf16!(p("indexer.q_proj.weight"), vec![e as u64, (idx_h * idx_hd) as u64]);
            t_bf16!(p("indexer.k_proj.weight"), vec![e as u64, idx_hd as u64]);
            t_f32!(p("indexer.q_norm.weight"), vec![idx_hd as u64], 1.0);
            t_f32!(p("indexer.k_norm.weight"), vec![idx_hd as u64], 1.0);
            t_q4k!(p("attn_output.weight"), vec![(nh * hd) as u64, e as u64]);
        }
        t_f32!(p("hc_ffn_norm.weight"), vec![hc_dim as u64], 1.0);
        t_bf16!(p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64]);
        t_bf16!(p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64]);
        // Router weights distinct per expert so top-8 picks realistic spread across 256 experts!
        let mut r_vals = vec![0.0f32; e * n_exp];
        for ex in 0..n_exp {
            r_vals[ex * e + (ex % e)] = 1.0 + (ex as f32) * 0.001;
        }
        tensors.push(TensorDef {
            name: p("ffn_gate_inp.weight"),
            dims: vec![e as u64, n_exp as u64],
            ty: 0,
            bytes: bytemuck::cast_slice(&r_vals).to_vec(),
        });
        t_q4k!(p("ffn_gate_exps.weight"), vec![e as u64, n_ff as u64, n_exp as u64]);
        t_q4k!(p("ffn_up_exps.weight"), vec![e as u64, n_ff as u64, n_exp as u64]);
        t_q4k!(p("ffn_down_exps.weight"), vec![n_ff as u64, e as u64, n_exp as u64]);
        t_f32!(p("ffn_gate_inp_shexp.weight"), vec![e as u64], 0.05);
        t_q4k!(p("ffn_gate_shexp.weight"), vec![e as u64, n_ff_sh as u64]);
        t_q4k!(p("ffn_up_shexp.weight"), vec![e as u64, n_ff_sh as u64]);
        t_q4k!(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, e as u64]);
    }

    let gguf_path = tmp.join("Qwen4-35B-SuperBlock.gguf");
    write_gguf(&gguf_path, &kv, n_kv, &tensors)?;
    drop(tensors);

    // Build FULL 5-layer real-dimension `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`H=2048, FFN=6144, nh=16, nkv=2, hd=128, rank=256, 5 taps`)!
    let df_path = {
        let df_layers = 5usize;
        let df_inter = 6144usize;
        let df_nh = 16usize;
        let df_nkv = 2usize;
        let df_hd = 128usize;
        let df_q = df_nh * df_hd; // 2048
        let df_kv = df_nkv * df_hd; // 256
        let df_ck = 2usize;
        let df_gs = 16usize;
        let df_dyn = 2 * df_ck * (e / df_gs); // 512
        let df_rank = 256usize;
        let n_taps = 4usize; // [0, 1, 2, 3]
        let mut dkv = Vec::new();
        let mut dn_kv = 0u64;
        macro_rules! dkv {
            ($e:expr_2021) => {{
                $e;
                dn_kv += 1;
            }};
        }
        dkv!(put_kv_str(&mut dkv, "general.architecture", "dflash"));
        dkv!(put_kv_str(&mut dkv, "general.name", "DFlash2-Qwen4-35B-Full5L"));
        dkv!(put_kv_u32(&mut dkv, "dflash.block_count", df_layers as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.embedding_length", e as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.feed_forward_length", df_inter as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.attention.head_count", df_nh as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.attention.head_count_kv", df_nkv as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.attention.key_length", df_hd as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.attention.sliding_window", 2048));
        dkv!(put_kv_f32(&mut dkv, "dflash.attention.layer_norm_rms_epsilon", 1e-6));
        dkv!(put_kv_u32(&mut dkv, "dflash.rope.dimension_count", df_hd as u32));
        dkv!(put_kv_f32(&mut dkv, "dflash.rope.freq_base", 10_000_000.0));
        dkv!(put_kv_u32(&mut dkv, "dflash.block_size", 8));
        dkv!(put_kv_u32(&mut dkv, "dflash.conv_kernel_size", df_ck as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.conv_group_size", df_gs as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.selector_rank", df_rank as u32));
        dkv!(put_kv_u32(&mut dkv, "dflash.selector_top_k", 16));
        dkv!(put_kv_f32(&mut dkv, "dflash.logit_scale", 1.0));
        dkv!(put_kv_u32(&mut dkv, "tokenizer.ggml.mask_token_id", 100));
        dkv!(put_kv_u32_arr(&mut dkv, "dflash.target_layers", &[0, 1, 2, 3]));

        let mut dt = Vec::<TensorDef>::new();
        macro_rules! df_f32 {
            ($name:expr_2021, $dims:expr_2021, $val:expr_2021) => {{
                let dims: Vec<u64> = $dims;
                let ne: usize = dims.iter().product::<u64>() as usize;
                let vals = vec![$val as f32; ne];
                dt.push(TensorDef { name: $name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
            }};
        }
        macro_rules! df_q4k {
            ($name:expr_2021, $dims:expr_2021) => {{
                seed += 1;
                let dims: Vec<u64> = $dims;
                let ne: usize = dims.iter().product::<u64>() as usize;
                dt.push(TensorDef { name: $name, dims, ty: 12, bytes: fast_q4k_bytes(ne, seed) });
            }};
        }
        df_q4k!("fc.weight".into(), vec![(n_taps * e) as u64, e as u64]);
        df_f32!("enc.output_norm.weight".into(), vec![e as u64], 1.0);
        df_f32!("output_norm.weight".into(), vec![e as u64], 1.0);
        df_q4k!("selector_hidden.weight".into(), vec![e as u64, df_rank as u32 as u64]);
        dt.push(TensorDef {
            name: "selector_predecessor.weight".into(),
            dims: vec![df_rank as u64, vocab as u64],
            ty: 8,
            bytes: fast_q8_bytes(df_rank * vocab),
        });
        dt.push(TensorDef {
            name: "selector_successor.weight".into(),
            dims: vec![df_rank as u64, vocab as u64],
            ty: 8,
            bytes: fast_q8_bytes(df_rank * vocab),
        });
        for il in 0..df_layers {
            let p = |s: &str| format!("blk.{il}.{s}");
            df_f32!(p("attn_norm.weight"), vec![e as u64], 1.0);
            df_f32!(p("ffn_norm.weight"), vec![e as u64], 1.0);
            df_f32!(p("attn_conv_base"), vec![e as u64, df_ck as u64, 2], 0.05);
            df_q4k!(p("attn_conv_proj.weight"), vec![e as u64, df_dyn as u64]);
            df_q4k!(p("attn_q.weight"), vec![e as u64, df_q as u64]);
            df_q4k!(p("attn_k.weight"), vec![e as u64, df_kv as u64]);
            df_q4k!(p("attn_v.weight"), vec![e as u64, df_kv as u64]);
            df_q4k!(p("attn_output.weight"), vec![df_q as u64, e as u64]);
            df_f32!(p("attn_q_norm.weight"), vec![df_hd as u64], 1.0);
            df_f32!(p("attn_k_norm.weight"), vec![df_hd as u64], 1.0);
            df_f32!(p("ffn_conv_base"), vec![e as u64, df_ck as u64, 2], 0.05);
            df_q4k!(p("ffn_conv_proj.weight"), vec![e as u64, df_dyn as u64]);
            df_q4k!(p("ffn_gate.weight"), vec![e as u64, df_inter as u64]);
            df_q4k!(p("ffn_up.weight"), vec![e as u64, df_inter as u64]);
            df_q4k!(p("ffn_down.weight"), vec![df_inter as u64, e as u64]);
        }
        let df_dir = tmp.join("df2_hold");
        std::fs::create_dir_all(&df_dir)?;
        let dp = df_dir.join("dflash-Qwen4-35B-Full5L.gguf");
        write_gguf(&dp, &dkv, dn_kv, &dt)?;
        dp
    };

    let qsc_path = tmp.join("Qwen4-35B-SuperBlock.qsc");
    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    // ---- A. BEFORE: F32 GDN + No ReplaySSM + Inline 256-expert MTP (`M=2` or `M=8` 9-slot ring) ----
    unsafe {
        std::env::set_var("QWEN4_GDN_F32", "1");
        std::env::set_var("QWEN4_NO_REPLAY_SSM", "1");
    }
    let alloc_b0 = gpu.allocated.load(Ordering::Relaxed);
    let mut eng_before_mtp = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 2048, 2, None, true, None)?;
    let bytes_before_mtp = gpu.allocated.load(Ordering::Relaxed) - alloc_b0;

    // Warmup & measure BEFORE M=1 step, M=2 MTP step, and 4-chunk x 128-tok prefill (no skip):
    let _ = eng_before_mtp.step(&gpu, 7, 0)?;
    let _ = eng_before_mtp.step(&gpu, 8, 1)?;
    let mut sum_m1_f32 = 0.0;
    for i in 0..16u32 {
        let (_, s) = eng_before_mtp.step(&gpu, 10 + i, 2 + i)?;
        sum_m1_f32 += s;
    }
    let m1_before_ms = (sum_m1_f32 / 16.0) * 1000.0;

    let (_, _) = eng_before_mtp.step_batch(&gpu, &[30, 31], 20)?;
    eng_before_mtp.commit_state(&gpu, 2)?;
    let mut sum_m2_f32 = 0.0;
    for i in 0..12u32 {
        let (_, s) = eng_before_mtp.step_batch(&gpu, &[40 + i, 41 + i], 22 + 2 * i)?;
        eng_before_mtp.commit_state(&gpu, 2)?;
        sum_m2_f32 += s;
    }
    let m2_before_ms = (sum_m2_f32 / 12.0) * 1000.0;

    // Measure BEFORE 512-tok prefill (`4 x 128` chunks WITH MTP enabled -> cannot skip final layer!):
    unsafe { std::env::set_var("QWEN4_PF_CHUNK", "128"); }
    let pp_toks: Vec<u32> = (0..512).map(|i| ((i * 5) % 23 + 10) as u32).collect();
    eng_before_mtp.reset_state(&gpu)?;
    let _ = eng_before_mtp.prefill_fast(&gpu, &pp_toks[..128], true)?;
    eng_before_mtp.reset_state(&gpu)?;
    let t_pp_before = Instant::now();
    let _ = eng_before_mtp.prefill_fast(&gpu, &pp_toks, true)?;
    let pp_before_ms = t_pp_before.elapsed().as_secs_f64() * 1000.0;
    drop(eng_before_mtp);

    // Also measure BEFORE 512-tok prefill WITHOUT MTP (still no middle-chunk skip if we compare 1 chunk of 512 vs 4 chunks of 128!)
    unsafe {
        std::env::remove_var("QWEN4_GDN_F32");
        std::env::remove_var("QWEN4_NO_REPLAY_SSM");
    }

    // ---- B. AFTER: FP16 GDN + Single-Slot ReplaySSM + Full 5-Layer DFlash 2 (`block_size=8`) + Unread blk.N-1 Skip ----
    let alloc_a0 = gpu.allocated.load(Ordering::Relaxed);
    let mut eng_after = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 2048, 8, None, true, Some(&df_path))?;
    let bytes_after_df2 = gpu.allocated.load(Ordering::Relaxed) - alloc_a0;
    assert!(eng_after.dflash2.is_some() && !eng_after.has_mtp && eng_after.gdn_f16 && eng_after.replay_ssm);

    // 1. Measure AFTER M=1 step (`FP16 GDN`)
    let _ = eng_after.step(&gpu, 7, 0)?;
    let _ = eng_after.step(&gpu, 8, 1)?;
    let mut sum_m1_f16 = 0.0;
    for i in 0..16u32 {
        let (_, s) = eng_after.step(&gpu, 10 + i, 2 + i)?;
        sum_m1_f16 += s;
    }
    let m1_after_ms = (sum_m1_f16 / 16.0) * 1000.0;

    // 2. Measure AFTER M=2, M=4, M=8 `step_verify_slice` + `ReplaySSM` `commit_state`
    let _ = eng_after.step_verify_slice(&gpu, &[30, 31], 20, None)?;
    let _ = eng_after.commit_state(&gpu, 2)?;
    let _ = eng_after.step_verify_slice(&gpu, &[30, 31, 32, 33], 22, None)?;
    let _ = eng_after.commit_state(&gpu, 3)?;
    let _ = eng_after.step_verify_slice(&gpu, &[30, 31, 32, 33, 34, 35, 36, 37], 26, None)?;
    let _ = eng_after.commit_state(&gpu, 5)?;

    let (mut sum_v2, mut sum_v4, mut sum_v8, mut sum_commit) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..12u32 {
        let (_, s2) = eng_after.step_verify_slice(&gpu, &[50 + i, 51 + i], 40, None)?;
        sum_v2 += s2;
        let (_, s4) = eng_after.step_verify_slice(&gpu, &[50 + i, 51, 52, 53], 40, None)?;
        sum_v4 += s4;
        let (_, s8) = eng_after.step_verify_slice(&gpu, &[50 + i, 51, 52, 53, 54, 55, 56, 57], 40, None)?;
        sum_v8 += s8;
        sum_commit += eng_after.commit_state(&gpu, 5)?;
    }
    let v2_ms = (sum_v2 / 12.0) * 1000.0;
    let v4_ms = (sum_v4 / 12.0) * 1000.0;
    let v8_ms = (sum_v8 / 12.0) * 1000.0;
    let commit_ms = (sum_commit / 12.0) * 1000.0;

    // 3. Measure FULL 5-Layer Real-Dimension `DFlash 2` (`H=2048, FFN=6144, 49,152 shortlist`) `propose_block` + `commit_staged_taps`!
    let anchor_emb = vec![0.02f32; e];
    let mut out_blk = Vec::with_capacity(8);
    {
        let df2 = eng_after.dflash2.as_mut().unwrap();
        let _ = df2.commit_staged_taps(&gpu, 8, 32)?;
        let _ = df2.propose_block(&gpu, 50, &anchor_emb, 40, &mut out_blk)?;
        let (mut sum_prop, mut sum_tap) = (0.0, 0.0);
        for i in 0..20u32 {
            sum_tap += df2.commit_staged_taps(&gpu, 5, 40 + i)?;
            sum_prop += df2.propose_block(&gpu, 50 + (i & 7), &anchor_emb, 45 + i, &mut out_blk)?;
        }
        let df2_prop_ms = (sum_prop / 20.0) * 1000.0;
        let df2_tap_ms = (sum_tap / 20.0) * 1000.0;
        eprintln!(
            "\n=== LIVE M4 METAL 4 FULL-WIDTH DFLASH 2 (5L, H=2048, FFN=6144, block_size=8, shortlist={}) ===",
            df2.sl_len
        );
        eprintln!("  DFlash2 propose_block (7 drafts + CPU bilinear Markov walk): {:.3} ms/round", df2_prop_ms);
        eprintln!("  DFlash2 commit_staged_taps (5 accepted tokens -> 5L KV ring): {:.3} ms/round", df2_tap_ms);
    }

    // 4. Measure AFTER 512-tok prefill (`4 x 128` chunks: unread final-layer skip + PLE dedup + async prefetch!)
    //    Compare `eng_nomtp` with `QWEN4_PF_CHUNK=512` (0 skipped chunks) vs `QWEN4_PF_CHUNK=128` (3/4 middle chunks skip final QSA+256-exp MoE!)
    drop(eng_after);
    let mut eng_pf = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 2048, 8, None, false, None)?;
    unsafe { std::env::set_var("QWEN4_PF_CHUNK", "512"); }
    eng_pf.reset_state(&gpu)?;
    let _ = eng_pf.prefill_fast(&gpu, &pp_toks, false)?;
    eng_pf.reset_state(&gpu)?;
    let t_pf_noskip = Instant::now();
    let _ = eng_pf.prefill_fast(&gpu, &pp_toks, false)?;
    let pf_noskip_ms = t_pf_noskip.elapsed().as_secs_f64() * 1000.0;

    unsafe { std::env::set_var("QWEN4_PF_CHUNK", "128"); }
    eng_pf.reset_state(&gpu)?;
    let t_pf_skip = Instant::now();
    let _ = eng_pf.prefill_fast(&gpu, &pp_toks, false)?;
    let pf_skip_ms = t_pf_skip.elapsed().as_secs_f64() * 1000.0;
    unsafe { std::env::remove_var("QWEN4_PF_CHUNK"); }

    // 5. Measure live end-to-end `BurstEdit` / OpenAI `"prediction"` throughput on the 4-layer super-block (`M=8` vs plain `M=1`)!
    eng_pf.reset_state(&gpu)?;
    let p20: Vec<u32> = (10..30).collect();
    let mut ref_gen = Vec::new();
    let _ = eng_pf.generate_stream(&gpu, &p20, 64, None, &mut |t| {
        ref_gen.push(t);
        true
    })?;
    eng_pf.reset_state(&gpu)?;
    let t_g_plain = Instant::now();
    let mut g1 = Vec::new();
    let st_p = eng_pf.generate_stream(&gpu, &p20, 64, None, &mut |t| {
        g1.push(t);
        true
    })?;
    let plain_64_s = (t_g_plain.elapsed().as_secs_f64() - st_p.prefill_secs).max(1e-9);

    let mut pred_hint = p20[p20.len() - 3..].to_vec();
    pred_hint.extend_from_slice(&ref_gen);
    eng_pf.reset_state(&gpu)?;
    let t_g_burst = Instant::now();
    let mut gb = Vec::new();
    let st_b = eng_pf.generate_stream_spec(&gpu, Some(&sc), &p20, 64, 7, None, Some(&pred_hint), &[], &mut |t| {
        gb.push(t);
        true
    })?;
    let burst_64_s = (t_g_burst.elapsed().as_secs_f64() - st_b.prefill_secs).max(1e-9);
    assert_eq!(g1, gb);

    eprintln!("\n=== LIVE M4 METAL 4 [3xGDN + 1xQSA] FULL-WIDTH QWEN4-35B-A3B SUPER-BLOCK RESULTS ===");
    eprintln!(
        "  UMA Wired Allocation (4L trunk + drafter): BEFORE (F32 GDN + ring + 1L 256-exp MTP) = {:.1} MiB | AFTER (FP16 GDN + ReplaySSM + 5L DFlash2) = {:.1} MiB (saved {:.1} MiB even on 4L; -1,085+ MiB on full 40L 35B!)",
        bytes_before_mtp as f64 / (1024.0 * 1024.0),
        bytes_after_df2 as f64 / (1024.0 * 1024.0),
        (bytes_before_mtp as f64 - bytes_after_df2 as f64) / (1024.0 * 1024.0),
    );
    eprintln!(
        "  M=1 step (4L + 65K head): BEFORE (F32 GDN) = {:.3} ms ({:.1} tok/s) -> AFTER (FP16 GDN) = {:.3} ms ({:.1} tok/s, {:+.1}%)",
        m1_before_ms,
        1000.0 / m1_before_ms,
        m1_after_ms,
        1000.0 / m1_after_ms,
        100.0 * (m1_before_ms / m1_after_ms - 1.0)
    );
    eprintln!(
        "  Batched Verify (4L + 65K head): M=2 BEFORE = {:.3} ms | AFTER ReplaySSM: M=2 = {:.3} ms, M=4 = {:.3} ms, M=8 = {:.3} ms + commit_state(5) = {:.3} ms",
        m2_before_ms, v2_ms, v4_ms, v8_ms, commit_ms
    );
    eprintln!(
        "  512-tok Prefill (4L): BEFORE (with MTP: {:.2} ms = {:.1} tok/s | 1-chunk full: {:.2} ms = {:.1} tok/s) -> AFTER (4-chunk unread-last-layer-skip + PLE dedup/prefetch: {:.2} ms = {:.1} tok/s)",
        pp_before_ms,
        512_000.0 / pp_before_ms,
        pf_noskip_ms,
        512_000.0 / pf_noskip_ms,
        pf_skip_ms,
        512_000.0 / pf_skip_ms
    );
    eprintln!(
        "  Live 64-tok End-to-End Decode (4L): Plain M=1 = {:.1} tok/s -> BurstEdit/prediction (M=8 ReplaySSM, acc {}/{}) = {:.1} tok/s ({:.2}x speedup!)",
        64.0 / plain_64_s,
        st_b.accepted,
        st_b.drafted,
        64.0 / burst_64_s,
        plain_64_s / burst_64_s
    );

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen4_issue15_reset_state_after_truncated_generation_and_batch8_mtp_prefix_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };

    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_issue15_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let gguf_path = build_single_file_qwen4_q4km(&tmp)?;
    let qsc_path = tmp.join("Qwen4-Toy-Q4_K_M.qsc");

    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    // Match `lunatic-local serve` Qwen4 + MTP configuration (`ctx = 2048`, `batch_m = 8` -> `!fused_k1`).
    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 2048, 8, None, true)?;

    let victim_160: Vec<u32> = (0..160).map(|i| ((i * 11 + 5) % 120) as u32).collect();
    let long_prompt_a: Vec<u32> = (0..40).map(|i| ((i * 17 + 19) % 120) as u32).collect();
    let long_prompt_b: Vec<u32> = (0..52).map(|i| ((i * 23 + 41) % 120) as u32).collect();
    let non_mtp_prompt: Vec<u32> = (0..36).map(|i| ((i * 13 + 73) % 120) as u32).collect();

    // 1. Cold-start baseline on the 160-token greedy victim prompt (`temperature = 0`).
    eng.reset_state(&gpu)?;
    let mut baseline_victim = Vec::new();
    eng.generate_stream_mtp(&gpu, &victim_160, 24, 1, &mut |t| {
        baseline_victim.push(t);
        true
    })?;
    assert_eq!(baseline_victim.len(), 24);

    // 2. Issue #15 trigger sequence: hit `max_tokens` (512 cap) on long unrelated generations,
    // interleave non-MTP prefill (`with_mtp = false`), then run the 160-token victim via
    // `restore_prefix_or_reset(..., true)` -> `reset_state` -> `generate_stream_mtp`.
    for round in 0..3usize {
        let lp = if round % 2 == 0 { &long_prompt_a } else { &long_prompt_b };
        let hit_long = eng.restore_prefix_or_reset(&gpu, lp, true)?;
        assert_eq!(hit_long, 0);
        let mut long_out = Vec::new();
        eng.generate_stream_mtp(&gpu, lp, 512, 1, &mut |t| {
            long_out.push(t);
            true
        })?;
        assert_eq!(long_out.len(), 512);

        // Interleave a non-MTP `eval_logits` request to ensure `mtp_kv_len` and `i_mtp_h_in`
        // never leak stale MTP state across `reset_state`.
        let (lg, _) = eng.eval_logits(&gpu, &non_mtp_prompt)?;
        assert!(lg.iter().all(|v| v.is_finite()), "round {round}: non-finite eval_logits");

        let hit_victim = eng.restore_prefix_or_reset(&gpu, &victim_160, true)?;
        assert_eq!(hit_victim, 0, "unrelated victim prompt must cold-reset");
        let mut victim_out = Vec::new();
        eng.generate_stream_mtp(&gpu, &victim_160, 24, 1, &mut |t| {
            victim_out.push(t);
            true
        })?;
        assert_eq!(
            victim_out, baseline_victim,
            "round {round}: post-512-truncation victim output diverged from cold baseline"
        );
    }

    // 3. Multi-turn `!fused_k1` (`batch_m = 8`) MTP PrefixSlot save & restore parity:
    // Turn 1 runs `!fused_k1` MTP decode and must record `gpu_mtp_kv_tokens` + `save_prefix_ckpt(true)`
    // so Turn 2 hits the full `prompt + generated` prefix and matches cold full-history decode!
    let turn1_prompt: Vec<u32> = (0..32).map(|i| ((i * 29 + 7) % 120) as u32).collect();
    let hit1 = eng.restore_prefix_or_reset(&gpu, &turn1_prompt, true)?;
    assert_eq!(hit1, 0);
    let mut turn1_out = Vec::new();
    eng.generate_stream_mtp(&gpu, &turn1_prompt, 16, 1, &mut |t| {
        turn1_out.push(t);
        true
    })?;
    assert_eq!(turn1_out.len(), 16);

    let mut turn2_full = turn1_prompt.clone();
    turn2_full.extend_from_slice(&turn1_out);
    let followup: Vec<u32> = (0..24).map(|i| ((i * 31 + 11) % 120) as u32).collect();
    turn2_full.extend_from_slice(&followup);

    let hit2 = eng.restore_prefix_or_reset(&gpu, &turn2_full, true)?;
    assert!(
        hit2 >= turn1_prompt.len() + turn1_out.len() - 1,
        "expected Turn-1 prompt+output MTP PrefixSlot hit >= {} under batch_m=8 (!fused_k1), got {hit2}",
        turn1_prompt.len() + turn1_out.len() - 1
    );
    let mut warm_turn2 = Vec::new();
    eng.generate_stream_mtp(&gpu, &turn2_full[hit2..], 16, 1, &mut |t| {
        warm_turn2.push(t);
        true
    })?;

    eng.reset_state(&gpu)?;
    let mut cold_turn2 = Vec::new();
    eng.generate_stream_mtp(&gpu, &turn2_full, 16, 1, &mut |t| {
        cold_turn2.push(t);
        true
    })?;
    assert_eq!(
        warm_turn2, cold_turn2,
        "warm Turn-2 MTP PrefixSlot continuation under batch_m=8 diverged from cold decode"
    );

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn swift_qwen4_gsq_rco_standalone_engram_strata_mtp_burst_and_sparse_qsa_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use model::qwen4::{default_ple_path, PleTable};
    use model::sample::SampleCfg;
    use quant::Canonical::*;

    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };

    let tmp = std::env::temp_dir().join(format!("lunatic_swift_qwen4_rco_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let engram_dir = tmp.join("engram");
    std::fs::create_dir_all(&engram_dir)?;

    let (n_embd, hc, lr, vocab, n_trunk) = (256usize, 4usize, 256usize, 256usize, 3usize);
    let hc_dim = hc * n_embd;
    let (nk, nv, ds) = (2usize, 4usize, 128usize);
    let (val_dim, conv_dim) = (nv * ds, 2 * nk * ds + nv * ds);
    let qkvz_dim = conv_dim + val_dim;
    let (nh, nkv, hd, idx_h, idx_hd) = (4usize, 2usize, 256usize, 4usize, 128usize);
    let (n_exp, top_k, n_ff, n_ff_sh) = (16usize, 8usize, 512usize, 256usize); // K=512 on down_exps exercises 2-block 32-lane IQ3_S/IQ2_*!
    let (ple_n_heads, ple_hd) = (8usize, 64usize);
    let ple_emb_dim = ple_n_heads * ple_hd;
    let ple_head_vocabs = [37u64, 41, 43, 47, 53, 59, 61, 67];
    let mut ple_head_offs = [0u64; 8];
    let mut running = 0u64;
    for i in 0..8 {
        ple_head_offs[i] = running;
        running += ple_head_vocabs[i];
    }
    let ple_total_rows = running as usize;

    fn ggml_id(c: quant::Canonical) -> u32 {
        use quant::Canonical::*;
        match c {
            F32 => 0, F16 => 1, Q4_0 => 2, Q4_1 => 3, Q5_0 => 6, Q5_1 => 7, Q8 => 8,
            Q2K => 10, Q3K => 11, Q4K => 12, Q5K => 13, Q6K => 14,
            Iq2Xxs => 16, Iq2Xs => 17, Iq3Xxs => 18, Iq1S => 19, Iq4Nl => 20,
            Iq3S => 21, Iq2S => 22, Iq4Xs => 23, Iq1M => 29, Bf16 => 30, Mxfp4 => 39, Nvfp4 => 40,
        }
    }
    fn mk_t(seed: &mut u64, name: String, dims: Vec<u64>, canon: quant::Canonical) -> TensorDef {
        *seed += 1;
        let k = dims[0] as usize;
        let rows: usize = dims[1..].iter().product::<u64>().max(1) as usize;
        TensorDef { name, dims, ty: ggml_id(canon), bytes: synth_raw_ggml(canon, rows, k, *seed) }
    }
    fn mk_f32(seed: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32) -> TensorDef {
        *seed += 1;
        let ne: usize = dims.iter().product::<u64>() as usize;
        let vals: Vec<f32> = gen_f32(ne, *seed, scale).into_iter().map(|v| v + bias).collect();
        TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() }
    }

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($e:expr_2021) => {{ $e; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Swift-Qwen4-35B-A3B-GSQ-RCO"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", n_trunk as u32));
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
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 16)); // top_blk = 4 -> sparse QSA past pos 18!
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

    let mut seed = 4200u64;
    let mut trunk = Vec::<TensorDef>::new();
    let mut mtp_ext = Vec::<TensorDef>::new();

    // Exact Swift-Qwen4 GSQ-RCO-IQ3_S allocation: BF16 embd/output_hc, Q6_K output, Q8_0 hc & shexp,
    // BF16 ssm_beta_alpha / attn_k / attn_v / indexer.{q,k}_proj / ple_{key,value}, mixed IQ1..IQ3 routed experts!
    trunk.push(mk_t(&mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], Bf16));
    trunk.push(mk_f32(&mut seed, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.1, 1.0));
    trunk.push(mk_t(&mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], Bf16));
    trunk.push(mk_t(&mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], Bf16));
    trunk.push(mk_t(&mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], Q6K));

    let exp_alloc = [
        (Iq2Xxs, Iq2Xxs, Iq3S),  // blk.0 (exact GSQ-RCO-IQ3_S blk.0!)
        (Iq1M, Iq2S, Iq3Xxs),    // blk.1 (IQ1_M + IQ2_S + IQ3_XXS!)
        (Iq2Xs, Iq3S, Iq3S),     // blk.2 (QSA layer: IQ2_XS + IQ3_S!)
        (Q4_0, Q4_0, Q4_0),      // blk.3 (external Strata_mtp Q4_0!)
    ];

    for il in 0..4usize {
        let is_mtp = il == n_trunk;
        let dst = if is_mtp { &mut mtp_ext } else { &mut trunk };
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            dst.push(mk_t(&mut seed, p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], Bf16));
            dst.push(mk_t(&mut seed, p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], Bf16));
            dst.push(mk_f32(&mut seed, p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("ple_conv1d.weight"), vec![4, hc_dim as u64], Bf16));
        }
        if is_mtp {
            dst.push(mk_f32(&mut seed, p("nextn.enorm.weight"), vec![n_embd as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("nextn.hnorm.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], Q4_0));
            dst.push(mk_f32(&mut seed, p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], Q4_0));
            dst.push(mk_t(&mut seed, p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], Q4_0));
        }
        let hc_q = if is_mtp { Q4_0 } else { Q8 };
        dst.push(mk_f32(&mut seed, p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
        dst.push(mk_t(&mut seed, p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (if is_mtp { lr } else { lr + hc }) as u64], hc_q));
        dst.push(mk_t(&mut seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], hc_q));

        if il < 2 {
            dst.push(mk_t(&mut seed, p("attn_qkv_gate.weight"), vec![n_embd as u64, qkvz_dim as u64], Iq4Xs));
            dst.push(mk_t(&mut seed, p("ssm_beta_alpha.weight"), vec![n_embd as u64, (2 * nv) as u64], Bf16));
            dst.push(mk_f32(&mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.1, 0.0));
            dst.push(mk_f32(&mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.1, 0.5));
            dst.push(mk_f32(&mut seed, p("ssm_a"), vec![nv as u64], 0.05, -1.0));
            dst.push(mk_f32(&mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("ssm_out.weight"), vec![val_dim as u64, n_embd as u64], if il == 0 { Iq4Xs } else { Q4K }));
        } else {
            dst.push(mk_t(&mut seed, p("attn_q.weight"), vec![n_embd as u64, (nh * 2 * hd) as u64], if is_mtp { Q4_0 } else { Iq4Xs }));
            dst.push(mk_t(&mut seed, p("attn_k.weight"), vec![n_embd as u64, (nkv * hd) as u64], if is_mtp { Q4_0 } else { Bf16 }));
            dst.push(mk_t(&mut seed, p("attn_v.weight"), vec![n_embd as u64, (nkv * hd) as u64], if is_mtp { Q4_0 } else { Bf16 }));
            dst.push(mk_f32(&mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("indexer.q_proj.weight"), vec![n_embd as u64, (idx_h * idx_hd) as u64], Bf16));
            dst.push(mk_t(&mut seed, p("indexer.k_proj.weight"), vec![n_embd as u64, idx_hd as u64], Bf16));
            dst.push(mk_f32(&mut seed, p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0));
            dst.push(mk_f32(&mut seed, p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0));
            dst.push(mk_t(&mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], if is_mtp { Q4_0 } else { Q8 }));
        }

        dst.push(mk_f32(&mut seed, p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
        dst.push(mk_t(&mut seed, p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], hc_q));
        dst.push(mk_t(&mut seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], hc_q));
        dst.push(mk_f32(&mut seed, p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.15, 0.0));
        let (eg, eu, ed) = exp_alloc[il];
        dst.push(mk_t(&mut seed, p("ffn_gate_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], eg));
        dst.push(mk_t(&mut seed, p("ffn_up_exps.weight"), vec![n_embd as u64, n_ff as u64, n_exp as u64], eu));
        dst.push(mk_t(&mut seed, p("ffn_down_exps.weight"), vec![n_ff as u64, n_embd as u64, n_exp as u64], ed));
        dst.push(mk_f32(&mut seed, p("ffn_gate_inp_shexp.weight"), vec![n_embd as u64], 0.1, 0.0));
        dst.push(mk_t(&mut seed, p("ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], hc_q));
        dst.push(mk_t(&mut seed, p("ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_sh as u64], hc_q));
        dst.push(mk_t(&mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, n_embd as u64], hc_q));
    }

    let trunk_path = tmp.join("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf");
    write_gguf(&trunk_path, &kv, n_kv, &trunk)?;

    // Write TWO standalone Engram `.gguf_file` tables in `engram/`: IQ4_NL and BF16!
    let mut ple_kv = Vec::new();
    put_kv_str(&mut ple_kv, "general.architecture", "qwen4exp");
    let ple_iq4nl_path = engram_dir.join("Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file");
    let ple_bf16_path = engram_dir.join("Qwen4-35B-A3B-ngram-BF16.gguf_file");
    let ple_t_iq4nl = vec![mk_t(&mut seed, "per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_total_rows as u64], Iq4Nl)];
    let ple_t_bf16 = vec![mk_t(&mut seed, "per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_total_rows as u64], Bf16)];
    write_gguf(&ple_iq4nl_path, &ple_kv, 1, &ple_t_iq4nl)?;
    write_gguf(&ple_bf16_path, &ple_kv, 1, &ple_t_bf16)?;

    // Write external `Strata_mtp-Swift-Qwen4-35B-A3B-Q4_0.gguf` (underscore `_mtp-` naming from IsValorum!)
    let strata_mtp_path = tmp.join("Strata_mtp-Swift-Qwen4-35B-A3B-Q4_0.gguf");
    write_gguf(&strata_mtp_path, &ple_kv, 1, &mtp_ext)?;

    // 1. Verify zero-config standalone Engram auto-discovery prefers Swift + IQ4_NL over BF16!
    let auto_ple = default_ple_path(&trunk_path).expect("expected auto-discovered engram/*.gguf_file");
    assert_eq!(auto_ple, ple_iq4nl_path, "expected compact Swift IQ4_NL engram to rank ahead of BF16");

    // 2. Verify zero-copy `mmap` PleTable matches `pread` fallback bit-exactly across decode (16 rows) & prefill (256 rows)!
    let test_rows: Vec<u32> = (0..256).map(|i| ((i * 19 + 7) % ple_total_rows) as u32).collect();
    let mut out_mmap = vec![0.0f32; test_rows.len() * ple_hd];
    let mut out_pread = vec![0.0f32; test_rows.len() * ple_hd];
    {
        let mut t_mm = PleTable::open_with_mode(&ple_iq4nl_path, 4, false)?;
        t_mm.gather_into(&test_rows[..16], &mut out_mmap[..16 * ple_hd])?;
        t_mm.gather_into(&test_rows, &mut out_mmap)?;
    }
    {
        let mut t_pr = PleTable::open_with_mode(&ple_iq4nl_path, 4, true)?;
        t_pr.gather_into(&test_rows[..16], &mut out_pread[..16 * ple_hd])?;
        t_pr.gather_into(&test_rows, &mut out_pread)?;
    }
    assert_eq!(out_mmap, out_pread, "zero-copy mmap PleTable diverged from pread fallback");

    // 3. Build sidecar & load `Qwen4Gpu` with fused shared experts and `batch_m = 8` (auto-discovers `Strata_mtp-*.gguf` + `engram-IQ4_NL`)!
    let qsc_path = trunk_path.with_extension("qsc");
    let g = Gguf::open(&trunk_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 512, 8, None, true)?;
    assert!(eng.has_mtp, "expected Strata_mtp-Swift-Qwen4-35B-A3B-Q4_0.gguf to auto-load");

    // 4. Check dense (16 tok) AND Sparse-QSA (`pos = 0..44 > top_blk*4+2 = 18`) 3-way parity!
    let dense_prompt: Vec<u32> = (0..16).map(|i| ((i * 13 + 9) % 220) as u32).collect();
    eng.reset_state(&gpu)?;
    let mut dm1 = Vec::new();
    for (i, &t) in dense_prompt.iter().enumerate() {
        dm1 = eng.step_logits(&gpu, t, i as u32)?.1;
    }
    eng.reset_state(&gpu)?;
    let (dpf, _) = eng.eval_logits(&gpu, &dense_prompt)?;
    let cos_dense = cosine(&dm1, &dpf);
    eprintln!("Swift-Qwen4 GSQ-RCO Dense-16 + Fused-ShExp: cos={cos_dense:.6}");
    assert!(cos_dense > 0.998, "Swift-Qwen4 dense prefill cosine too low: {cos_dense}");
    for drep in 0..20 {
        eng.reset_state(&gpu)?;
        let (dpf_r, _) = eng.eval_logits(&gpu, &dense_prompt)?;
        assert_eq!(dpf_r, dpf, "DENSE-16 prefill non-deterministic on drep {drep}");
    }

    let sparse_prompt: Vec<u32> = (0..44).map(|i| ((i * 13 + 9) % 220) as u32).collect();
    eng.reset_state(&gpu)?;
    let mut m1_arg = 0u32;
    let mut m1_logits = Vec::new();
    for (i, &t) in sparse_prompt.iter().enumerate() {
        let (a, lg, _) = eng.step_logits(&gpu, t, i as u32)?;
        m1_arg = a;
        m1_logits = lg;
    }

    eng.reset_state(&gpu)?;
    let mut m2_arg = 0u32;
    for (ci, ch) in sparse_prompt.chunks_exact(2).enumerate() {
        let (args, _) = eng.step_verify_slice(&gpu, ch, (ci * 2) as u32, None)?;
        eng.commit_state(&gpu, 2)?;
        m2_arg = args[1];
    }
    assert_eq!(m2_arg, m1_arg, "Swift-Qwen4 GSQ-RCO M=2 verify argmax mismatch vs M=1");

    eng.reset_state(&gpu)?;
    let (pf_logits_0, _) = eng.eval_logits(&gpu, &sparse_prompt)?;
    let cos = cosine(&m1_logits, &pf_logits_0);
    let pf_arg = pf_logits_0
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32;
    eprintln!("Swift-Qwen4 GSQ-RCO Sparse-QSA + Fused-ShExp: cos={cos:.6}, m1={m1_arg}, m2={m2_arg}, pf={pf_arg}");
    assert!(cos > 0.99, "Swift-Qwen4 sparse QSA prefill cosine too low: {cos}");
    assert_eq!(pf_arg, m1_arg, "Swift-Qwen4 sparse QSA prefill argmax mismatch");

    for rep in 0..20 {
        eng.reset_state(&gpu)?;
        let (pf_rep, _) = eng.eval_logits(&gpu, &sparse_prompt)?;
        assert_eq!(pf_rep, pf_logits_0, "sparse QSA prefill non-deterministic on rep {rep}");
    }

    // 5. Unified `generate_stream_spec` (`blk.40` MTP + `ShadowBurstDrafter` with multiline `shadow_views` + `"prediction"`):
    //    must match plain greedy decode token-for-token AND preserve multi-turn `PrefixSlot` (`use_mtp = true`)!
    eng.reset_state(&gpu)?;
    let mut plain_greedy = Vec::new();
    eng.generate_stream(&gpu, &sparse_prompt, 16, None, &mut |t| {
        plain_greedy.push(t);
        true
    })?;

    // Feed `plain_greedy` as `"prediction"` + a shadow view so `generate_stream_spec` exercises BOTH `ShadowBurstDrafter`
    // M=8 bursts AND `blk.40` MTP KV sync!
    let shadow_views = vec![sparse_prompt[10..30].to_vec()];
    eng.reset_state(&gpu)?;
    let mut hybrid_out = Vec::new();
    let st_hyb = eng.generate_stream_spec(
        &gpu,
        Some(&sc),
        &sparse_prompt,
        16,
        1,
        None,
        Some(&plain_greedy),
        &shadow_views,
        &mut |t| {
            hybrid_out.push(t);
            true
        },
    )?;
    eprintln!(
        "Swift-Qwen4 Hybrid MTP+Burst greedy: rounds={}, accepted={}/{}",
        st_hyb.rounds, st_hyb.accepted, st_hyb.drafted
    );
    assert_eq!(hybrid_out, plain_greedy, "hybrid MTP + ShadowBurstDrafter diverged from plain greedy");
    assert!(st_hyb.accepted >= 8, "expected BurstEdit prediction acceptance >= 8, got {}", st_hyb.accepted);

    // Multi-turn Turn 2 continuation from the hybrid MTP+Burst checkpoint (`restore_prefix_or_reset(..., true)`):
    // poison state with an unrelated request in between, then restore Turn 1's PrefixSlot and verify bit-exact
    // parity against a clean uninterrupted Turn-1 -> Turn-2 continuation!
    let mut turn2 = sparse_prompt.clone();
    turn2.extend_from_slice(&hybrid_out);
    turn2.extend_from_slice(&[11, 23, 37, 51, 73, 89, 103, 117]);

    // Poison live state with an unrelated request (`eval_logits` resets slot 0 and overwrites KV/GDN/PLE),
    // Corrupt live recurrent GDN / PLE / MTP / idx_raw state past `hit_floor` with divergent steps,
    // then verify `restore_prefix_or_reset` restores the exact saved Turn-1 MTP+Burst checkpoint!
    let hit_expected = sparse_prompt.len() + hybrid_out.len() - 1;
    for g_step in 0..4u32 {
        let _ = eng.step(&gpu, 199 + g_step, hit_expected as u32 + 1 + g_step)?;
    }
    let hit = eng.restore_prefix_or_reset(&gpu, &turn2, true)?;
    assert!(
        hit >= hit_expected,
        "expected Turn-1 MTP+Burst prefix hit >= {hit_expected}, got {hit}",
    );
    let mut warm_t2 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &turn2[hit..], 10, 1, None, None, &shadow_views, &mut |t| {
        warm_t2.push(t);
        true
    })?;

    // Reference uninterrupted Turn-1 MTP+Burst -> Turn-2 MTP+Burst continuation (no corruption/restore):
    eng.reset_state(&gpu)?;
    let mut ref_t1 = Vec::new();
    eng.generate_stream_spec(
        &gpu,
        Some(&sc),
        &sparse_prompt,
        16,
        1,
        None,
        Some(&plain_greedy),
        &shadow_views,
        &mut |t| {
            ref_t1.push(t);
            true
        },
    )?;
    assert_eq!(ref_t1, hybrid_out);
    let mut ref_t2 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &turn2[hit..], 10, 1, None, None, &shadow_views, &mut |t| {
        ref_t2.push(t);
        true
    })?;
    assert_eq!(warm_t2, ref_t2, "Turn-2 warm MTP+Burst prefix restore diverged from uninterrupted continuation");

    // 6. Sampled `T = 0.6, top_p = 0.95, top_k = 20` (official Swift-Qwen4 sampling config!) speculative rejection sampling
    //    with `blk.40` MTP + `ShadowBurstDrafter`: deterministic for fixed seed!
    let scfg = SampleCfg { temp: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0, presence_penalty: 0.0 };
    eng.reset_state(&gpu)?;
    let mut samp_a = Vec::new();
    let st_samp = eng.generate_stream_spec(
        &gpu,
        Some(&sc),
        &sparse_prompt,
        12,
        1,
        Some((&scfg, 20261212)),
        None,
        &shadow_views,
        &mut |t| {
            samp_a.push(t);
            true
        },
    )?;
    eng.reset_state(&gpu)?;
    let mut samp_b = Vec::new();
    eng.generate_stream_spec(
        &gpu,
        Some(&sc),
        &sparse_prompt,
        12,
        1,
        Some((&scfg, 20261212)),
        None,
        &shadow_views,
        &mut |t| {
            samp_b.push(t);
            true
        },
    )?;
    assert_eq!(samp_a.len(), 12);
    assert_eq!(samp_a, samp_b, "sampled T=0.6 MTP+Burst rejection sampling not seed-deterministic");
    assert!(st_samp.drafted > 0, "expected blk.40 MTP drafts at T=0.6, got drafted=0");

    // 7. Direct bit-exact draft-token & KV parity between batched M=2 `cmd_mtp_acc_and_draft` and sequential
    //    2x M=1 `[kv_only(d0) + draft(bonus)]` under high-acceptance `T = 2.5` MTP-only rejection sampling!
    //    Whether a seed accepts a draft at all is luck, so several run and each must agree.
    let scfg_hi = SampleCfg { temp: 2.5, top_p: 1.0, top_k: 0, min_p: 0.0, presence_penalty: 0.0 };
    drop(eng);
    let mut run_hi = |sequential: bool| -> Result<Vec<(usize, Vec<u32>)>> {
        if sequential { unsafe { std::env::set_var("LUNATIC_NO_BATCH_MTP_ACC", "1") }; }
        let eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 512, 8, None, true);
        unsafe { std::env::remove_var("LUNATIC_NO_BATCH_MTP_ACC") };
        let mut eng = eng?;
        (777..785)
            .map(|seed| {
                eng.reset_state(&gpu)?;
                let mut out = Vec::new();
                let st = eng.generate_stream_spec(&gpu, Some(&sc), &sparse_prompt[..16], 32, 1, Some((&scfg_hi, seed)), None, &[], &mut |t| {
                    out.push(t);
                    true
                })?;
                Ok((st.accepted as usize, out))
            })
            .collect()
    };
    let (batched, sequential) = (run_hi(false)?, run_hi(true)?);
    let accepted: Vec<usize> = batched.iter().map(|r| r.0).collect();
    eprintln!("Swift-Qwen4 T=2.5 accepted drafts by seed: {accepted:?}");
    assert!(accepted.iter().sum::<usize>() >= 1, "expected >= 1 accepted k=1 MTP rounds at T=2.5 to exercise cmd_mtp_acc_and_draft");
    assert_eq!(batched, sequential, "batched M=2 cmd_mtp_acc_and_draft (accepted, tokens) diverged from sequential 2x M=1");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Full-width (`H=2048, nh=16, nkv=2, hd=256, 256 experts, n_ff=512, n_ff_sh=512, hc=4, vocab=65536`)
/// `[3xGDN + 1xQSA + blk.4 MTP]` **Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S** Apple Silicon Metal 4 benchmark!
#[test]
#[ignore = "on-demand full-width Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S Apple Silicon Metal 4 benchmark"]
fn bench_swift_qwen4_35b_gsq_rco_iq3s_on_m4() -> Result<()> {
    use model::sample::SampleCfg;
    use quant::Canonical::*;
    use std::time::Instant;

    let gpu = Gpu::new()?;
    let tmp = std::env::temp_dir().join(format!("lunatic_swift_qwen4_m4bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let engram_dir = tmp.join("engram");
    std::fs::create_dir_all(&engram_dir)?;

    let (e, hc, lr, vocab, n_trunk, block_count) = (2048usize, 4usize, 256usize, 65536usize, 4usize, 5usize);
    let hc_dim = hc * e; // 8192
    let (nk, nv, ds) = (16usize, 32usize, 128usize);
    let (val_dim, conv_dim) = (nv * ds, 2 * nk * ds + nv * ds); // 4096, 8192
    let qkvz_dim = conv_dim + val_dim; // 12288
    let (nh, nkv, hd, idx_h, idx_hd) = (16usize, 2usize, 256usize, 4usize, 128usize);
    let (n_exp, top_k, n_ff, n_ff_sh) = (256usize, 8usize, 512usize, 512usize);
    let (ple_n_heads, ple_hd) = (16usize, 128usize);
    let ple_emb_dim = ple_n_heads * ple_hd; // 2048
    let ple_head_vocabs = [
        4099u64, 4111, 4127, 4129, 4133, 4139, 4153, 4157,
        4159, 4177, 4201, 4211, 4217, 4219, 4229, 4231,
    ];
    let mut ple_head_offs = [0u64; 16];
    let mut running = 0u64;
    for (i, &v) in ple_head_vocabs.iter().enumerate() {
        ple_head_offs[i] = running;
        running += v;
    }
    let ple_total_rows = running as usize;

    fn ggml_id(c: quant::Canonical) -> u32 {
        use quant::Canonical::*;
        match c {
            F32 => 0, F16 => 1, Q4_0 => 2, Q4_1 => 3, Q5_0 => 6, Q5_1 => 7, Q8 => 8,
            Q2K => 10, Q3K => 11, Q4K => 12, Q5K => 13, Q6K => 14,
            Iq2Xxs => 16, Iq2Xs => 17, Iq3Xxs => 18, Iq1S => 19, Iq4Nl => 20,
            Iq3S => 21, Iq2S => 22, Iq4Xs => 23, Iq1M => 29, Bf16 => 30, Mxfp4 => 39, Nvfp4 => 40,
        }
    }
    // Fast tiled block replicator for multi-hundred-MB 256-expert synthetic tensors (< 0.4 s build!).
    fn fast_canon_bytes(canon: quant::Canonical, rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let tile_rows = rows.min(16);
        let tile = synth_raw_ggml(canon, tile_rows, k, seed);
        let row_bytes = tile.len() / tile_rows;
        let total = rows * row_bytes;
        let mut out = Vec::with_capacity(total);
        while out.len() + tile.len() <= total {
            out.extend_from_slice(&tile);
        }
        if out.len() < total {
            out.extend_from_slice(&tile[..total - out.len()]);
        }
        out
    }
    fn mk_fast(seed: &mut u64, name: String, dims: Vec<u64>, canon: quant::Canonical) -> TensorDef {
        *seed += 1;
        let k = dims[0] as usize;
        let rows: usize = dims[1..].iter().product::<u64>().max(1) as usize;
        TensorDef { name, dims, ty: ggml_id(canon), bytes: fast_canon_bytes(canon, rows, k, *seed) }
    }
    fn mk_const_f32(name: String, dims: Vec<u64>, val: f32) -> TensorDef {
        let ne: usize = dims.iter().product::<u64>() as usize;
        let vals = vec![val; ne];
        TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() }
    }

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($ex:expr_2021) => {{ $ex; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", block_count as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 1));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", e as u32));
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
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 2048));
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, true, false, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 0, 4, 4]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[1]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.ngram_size", 3));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.heads_per_ngram", 8));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length_per_layer_input", ple_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.eos_token_id", 1));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[17, 31, 53]));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &ple_head_offs));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocabs));
    kv!(put_kv_u32(&mut kv, "qwen4exp.context_length", 4096));

    let mut seed = 7700u64;
    let mut tensors = Vec::<TensorDef>::new();
    tensors.push(mk_fast(&mut seed, "token_embd.weight".into(), vec![e as u64, vocab as u64], Bf16));
    tensors.push(mk_const_f32("output_hc_norm.weight".into(), vec![hc_dim as u64], 1.0));
    tensors.push(mk_fast(&mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], Bf16));
    tensors.push(mk_fast(&mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], Bf16));
    tensors.push(mk_fast(&mut seed, "output.weight".into(), vec![e as u64, vocab as u64], Q6K));

    // Exact Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S per-layer quantization mix:
    let exp_mix = [
        (Iq2Xxs, Iq2Xxs, Iq3S), // blk.0
        (Iq3Xxs, Iq3Xxs, Iq3S), // blk.1
        (Iq3S,   Iq3S,   Iq3S), // blk.2 (representative majority trunk layer!)
        (Iq3S,   Iq3S,   Iq3S), // blk.3 (QSA)
        (Q4K,    Q4K,    Q4K),  // blk.4 (inline MTP head!)
    ];
    for il in 0..block_count {
        let is_mtp = il == n_trunk;
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            tensors.push(mk_fast(&mut seed, p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], Bf16));
            tensors.push(mk_fast(&mut seed, p("ple_value.weight"), vec![ple_emb_dim as u64, e as u64], Bf16));
            tensors.push(mk_const_f32(p("ple_norm_key.weight"), vec![hc_dim as u64], 1.0));
            tensors.push(mk_const_f32(p("ple_norm_query.weight"), vec![hc_dim as u64], 1.0));
            tensors.push(mk_const_f32(p("ple_norm_conv.weight"), vec![hc_dim as u64], 1.0));
            tensors.push(mk_fast(&mut seed, p("ple_conv1d.weight"), vec![4, hc_dim as u64], Bf16));
        }
        if is_mtp {
            tensors.push(mk_const_f32(p("nextn.enorm.weight"), vec![e as u64], 1.0));
            tensors.push(mk_const_f32(p("nextn.hnorm.weight"), vec![hc_dim as u64], 1.0));
            tensors.push(mk_fast(&mut seed, p("nextn.eh_proj.weight"), vec![(2 * e) as u64, e as u64], Q4K));
            tensors.push(mk_const_f32(p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 1.0));
            tensors.push(mk_fast(&mut seed, p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], Q4K));
            tensors.push(mk_fast(&mut seed, p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], Q4K));
        }
        let hcq = if is_mtp { Q4K } else { Q8 };
        tensors.push(mk_const_f32(p("hc_attn_norm.weight"), vec![hc_dim as u64], 1.0));
        tensors.push(mk_fast(&mut seed, p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (if is_mtp { lr } else { lr + hc }) as u64], hcq));
        tensors.push(mk_fast(&mut seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], hcq));

        if il < 3 {
            tensors.push(mk_fast(&mut seed, p("attn_qkv_gate.weight"), vec![e as u64, qkvz_dim as u64], if il == 0 { Iq4Xs } else { Q5K }));
            tensors.push(mk_fast(&mut seed, p("ssm_beta_alpha.weight"), vec![e as u64, (2 * nv) as u64], Bf16));
            tensors.push(mk_const_f32(p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.05));
            tensors.push(mk_const_f32(p("ssm_dt.bias"), vec![nv as u64], 0.5));
            tensors.push(mk_const_f32(p("ssm_a"), vec![nv as u64], -1.0));
            tensors.push(mk_const_f32(p("ssm_norm.weight"), vec![ds as u64], 1.0));
            tensors.push(mk_fast(&mut seed, p("ssm_out.weight"), vec![val_dim as u64, e as u64], if il == 0 { Iq4Xs } else { Q5K }));
        } else {
            tensors.push(mk_fast(&mut seed, p("attn_q.weight"), vec![e as u64, (nh * 2 * hd) as u64], if is_mtp { Q4K } else { Iq4Xs }));
            tensors.push(mk_fast(&mut seed, p("attn_k.weight"), vec![e as u64, (nkv * hd) as u64], if is_mtp { Q4K } else { Bf16 }));
            tensors.push(mk_fast(&mut seed, p("attn_v.weight"), vec![e as u64, (nkv * hd) as u64], if is_mtp { Q4K } else { Bf16 }));
            tensors.push(mk_const_f32(p("attn_q_norm.weight"), vec![hd as u64], 1.0));
            tensors.push(mk_const_f32(p("attn_k_norm.weight"), vec![hd as u64], 1.0));
            tensors.push(mk_fast(&mut seed, p("indexer.q_proj.weight"), vec![e as u64, (idx_h * idx_hd) as u64], Bf16));
            tensors.push(mk_fast(&mut seed, p("indexer.k_proj.weight"), vec![e as u64, idx_hd as u64], Bf16));
            tensors.push(mk_const_f32(p("indexer.q_norm.weight"), vec![idx_hd as u64], 1.0));
            tensors.push(mk_const_f32(p("indexer.k_norm.weight"), vec![idx_hd as u64], 1.0));
            tensors.push(mk_fast(&mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, e as u64], if is_mtp { Q4K } else { Q8 }));
        }

        tensors.push(mk_const_f32(p("hc_ffn_norm.weight"), vec![hc_dim as u64], 1.0));
        tensors.push(mk_fast(&mut seed, p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], hcq));
        tensors.push(mk_fast(&mut seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], hcq));
        let mut r_vals = vec![0.0f32; e * n_exp];
        for ex in 0..n_exp {
            r_vals[ex * e + (ex % e)] = 1.0 + (ex as f32) * 0.001;
        }
        tensors.push(TensorDef {
            name: p("ffn_gate_inp.weight"),
            dims: vec![e as u64, n_exp as u64],
            ty: 0,
            bytes: bytemuck::cast_slice(&r_vals).to_vec(),
        });
        let (eg, eu, ed) = exp_mix[il];
        tensors.push(mk_fast(&mut seed, p("ffn_gate_exps.weight"), vec![e as u64, n_ff as u64, n_exp as u64], eg));
        tensors.push(mk_fast(&mut seed, p("ffn_up_exps.weight"), vec![e as u64, n_ff as u64, n_exp as u64], eu));
        tensors.push(mk_fast(&mut seed, p("ffn_down_exps.weight"), vec![n_ff as u64, e as u64, n_exp as u64], ed));
        tensors.push(mk_const_f32(p("ffn_gate_inp_shexp.weight"), vec![e as u64], 0.05));
        tensors.push(mk_fast(&mut seed, p("ffn_gate_shexp.weight"), vec![e as u64, n_ff_sh as u64], hcq));
        tensors.push(mk_fast(&mut seed, p("ffn_up_shexp.weight"), vec![e as u64, n_ff_sh as u64], hcq));
        tensors.push(mk_fast(&mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, e as u64], hcq));
    }

    let trunk_path = tmp.join("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf");
    write_gguf(&trunk_path, &kv, n_kv, &tensors)?;

    let mut ple_kv = Vec::new();
    put_kv_str(&mut ple_kv, "general.architecture", "qwen4exp");
    let ple_path = engram_dir.join("Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file");
    let ple_t = vec![mk_fast(&mut seed, "per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_total_rows as u64], Iq4Nl)];
    write_gguf(&ple_path, &ple_kv, 1, &ple_t)?;
    drop(ple_t);

    let qsc_path = trunk_path.with_extension("qsc");
    let g = Gguf::open(&trunk_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 3072, 8, None, true)?;
    let prompt_512: Vec<u32> = (0..512).map(|i| ((i * 31 + 17) % 8000) as u32).collect();
    let prompt_2304: Vec<u32> = (0..2304).map(|i| ((i * 29 + 11) % 8000) as u32).collect();

    // Warmup
    eng.reset_state(&gpu)?;
    let _ = eng.prefill_fast(&gpu, &prompt_512[..64], true)?;
    let _ = eng.step(&gpu, 7, 64)?;
    let _ = eng.step_verify_slice(&gpu, &[7, 8], 65, None)?;
    eng.commit_state(&gpu, 2)?;

    // 1. M=1, M=2, M=4, M=8 verify timings
    let mut m1_ms = 0.0;
    for it in 0..8u32 {
        m1_ms += eng.step(&gpu, 10 + it, 70 + it)?.1 * 1000.0;
    }
    m1_ms /= 8.0;

    let mut v2_ms = 0.0;
    for it in 0..8u32 {
        v2_ms += eng.step_verify_slice(&gpu, &[20 + it, 21 + it], 80 + it * 2, None)?.1 * 1000.0;
        eng.commit_state(&gpu, 2)?;
    }
    v2_ms /= 8.0;

    let mut v4_ms = 0.0;
    for it in 0..6u32 {
        v4_ms += eng.step_verify_slice(&gpu, &[30 + it, 31, 32, 33], 100 + it * 4, None)?.1 * 1000.0;
        eng.commit_state(&gpu, 2)?;
    }
    v4_ms /= 6.0;

    let mut v8_ms = 0.0;
    for it in 0..4u32 {
        v8_ms += eng.step_verify_slice(&gpu, &[40 + it, 41, 42, 43, 44, 45, 46, 47], 130 + it * 8, None)?.1 * 1000.0;
        eng.commit_state(&gpu, 4)?;
    }
    v8_ms /= 4.0;

    // 2. 512-tok prefill + 2304-tok sparse-QSA prefill (with batched blk.4 MTP KV warmup + parallel mmap IQ4_NL PLE!)
    eng.reset_state(&gpu)?;
    let t_pp512 = Instant::now();
    let _ = eng.prefill_fast(&gpu, &prompt_512, true)?;
    let pp512_ms = t_pp512.elapsed().as_secs_f64() * 1000.0;

    eng.reset_state(&gpu)?;
    let t_pp2304 = Instant::now();
    let _ = eng.prefill_fast(&gpu, &prompt_2304, true)?;
    let pp2304_ms = t_pp2304.elapsed().as_secs_f64() * 1000.0;

    // 3. End-to-end 48-token decode: Plain M=1 vs Fused `blk.4` MTP vs Hybrid MTP + BurstEdit (greedy & sampled T=0.6)!
    let short_p = &prompt_512[..64];
    eng.reset_state(&gpu)?;
    let mut ref_toks = Vec::new();
    let t_plain = Instant::now();
    let st_plain = eng.generate_stream(&gpu, short_p, 48, None, &mut |t| {
        ref_toks.push(t);
        true
    })?;
    let plain_dec_s = (t_plain.elapsed().as_secs_f64() - st_plain.prefill_secs).max(1e-6);

    eng.reset_state(&gpu)?;
    let mut mtp_toks = Vec::new();
    let t_mtp = Instant::now();
    let st_mtp = eng.generate_stream_spec(&gpu, Some(&sc), short_p, 48, 1, None, None, &[], &mut |t| {
        mtp_toks.push(t);
        true
    })?;
    let mtp_dec_s = (t_mtp.elapsed().as_secs_f64() - st_mtp.prefill_secs).max(1e-6);
    assert_eq!(mtp_toks, ref_toks);

    let shadows = vec![short_p[8..40].to_vec()];
    eng.reset_state(&gpu)?;
    let mut hyb_toks = Vec::new();
    let t_hyb = Instant::now();
    let st_hyb = eng.generate_stream_spec(&gpu, Some(&sc), short_p, 48, 1, None, Some(&ref_toks), &shadows, &mut |t| {
        hyb_toks.push(t);
        true
    })?;
    let hyb_dec_s = (t_hyb.elapsed().as_secs_f64() - st_hyb.prefill_secs).max(1e-6);
    assert_eq!(hyb_toks, ref_toks);

    let scfg = SampleCfg { temp: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0, presence_penalty: 0.0 };
    eng.reset_state(&gpu)?;
    let mut samp_toks = Vec::new();
    let t_samp = Instant::now();
    let st_samp = eng.generate_stream_spec(&gpu, Some(&sc), short_p, 48, 1, Some((&scfg, 42)), None, &shadows, &mut |t| {
        samp_toks.push(t);
        true
    })?;
    let samp_dec_s = (t_samp.elapsed().as_secs_f64() - st_samp.prefill_secs).max(1e-6);
    assert_eq!(samp_toks.len(), 48);

    eprintln!(
        "\n=== LIVE M4 METAL 4 SWIFT-QWEN4-35B-A3B-GSQ-RCO-IQ3_S ([3xGDN + 1xQSA + blk.4 MTP], 256 exp, IQ4_NL Engram) ==="
    );
    eprintln!(
        "  Trunk Step / Verify (4L + 65K Q6_K head): M=1 = {:.3} ms ({:.1} tok/s) | M=2 = {:.3} ms | M=4 = {:.3} ms | M=8 = {:.3} ms",
        m1_ms, 1000.0 / m1_ms, v2_ms, v4_ms, v8_ms
    );
    eprintln!(
        "  Batched Prefill (with blk.4 MTP KV + mmap IQ4_NL PLE): pp512 = {:.2} ms ({:.1} tok/s) | pp2304 Sparse-QSA = {:.2} ms ({:.1} tok/s)",
        pp512_ms, 512_000.0 / pp512_ms, pp2304_ms, 2_304_000.0 / pp2304_ms
    );
    eprintln!(
        "  48-tok Decode (4L): Plain M=1 = {:.1} tok/s | Fused k=1 MTP (batch_m=8->cmd_m2) = {:.1} tok/s | Hybrid MTP+BurstEdit = {:.1} tok/s ({:.2}x, acc {}/{}) | Sampled T=0.6 MTP+Burst = {:.1} tok/s (drafted {})",
        47.0 / plain_dec_s,
        47.0 / mtp_dec_s,
        47.0 / hyb_dec_s,
        plain_dec_s / hyb_dec_s,
        st_hyb.accepted,
        st_hyb.drafted,
        47.0 / samp_dec_s,
        st_samp.drafted
    );

    if std::env::var_os("LUNATIC_BENCH_PROFILE").is_some() {
        eprintln!("\n--- DECODE & VERIFY CATEGORY PROFILE ---");
        eng.profile_categories(&gpu, 11, 64)?;
        eprintln!("\n--- PREFILL pp512 (DENSE) CATEGORY PROFILE ---");
        eng.profile_prefill(&gpu, 512)?;
        eprintln!("\n--- PREFILL pp256 @ pos=2048 (SPARSE-QSA) CATEGORY PROFILE ---");
        eng.profile_prefill_at(&gpu, 2048, 256)?;
    }

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Issue #27 regression test mirroring `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` (`UD-Q6_K_XL`):
/// - Exact `UD-Q6_K_XL` quantization mix at full `n_embd = 2048, hc = 4, hc_dim = 8192, lr = 256`:
///   `Q8_0` `K = 8192` Hyper-Connections (`hc_*_down_inject` & `output_hc_down`, exercising `total_blks = 2 * 256 = 512` at `M = 2`),
///   `Q8_0` `[256, 8192]` `hc_*_up` (exercising `(BM = 64, BN = 256, WG = 1024)` `HC_UP_MIX` for `N > 512`),
///   `Q8_0` `eh_proj` (`K = 4096, M = 4` -> `total_blks = 512`), `BF16` PLE/indexer, `F16` `ple_conv1d`,
///   `Q6_K` trunk experts, `Q8_0` inline `blk.3` MTP experts (`hc_attn_down_inject` with `rows = 260`), and shard-2 `Q8_0` PLE table.
/// - Verifies `N = 8, 16, 32, 64, 65, 74, 84` (> 80 tok) and `N = 540` (> 512 tok non-256-multiple boundary!) prefill parity,
///   `LUNATIC_PREFILL_CHUNK` / `set_prefill_chunk_cap(Some(64))` multi-chunk parity, mid-prefill `cancel_flag` abort, and
///   bit-exact `M = 2` / `batch_m = 8` MTP speculative decoding (zero dropped or duplicated tokens!).
#[test]
fn qwen4_issue27_ud_q6k_xl_gt80_gt512_prefill_and_q8_hc_mtp_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use quant::Canonical::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.1 >= 32 => g,
        _ => return Ok(()),
    };

    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_issue27_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    let (e, hc, lr, vocab, n_trunk, block_count) = (2048usize, 4usize, 256usize, 256usize, 3usize, 4usize);
    let hc_dim = hc * e; // 8192
    let (nk, nv, ds) = (2usize, 4usize, 128usize);
    let (val_dim, conv_dim) = (nv * ds, 2 * nk * ds + nv * ds);
    let qkvz_dim = conv_dim + val_dim;
    let (nh, nkv, hd, idx_h, idx_hd) = (4usize, 2usize, 256usize, 4usize, 128usize);
    let (n_exp, top_k, n_ff, n_ff_sh) = (16usize, 8usize, 256usize, 256usize);
    let (ple_n_heads, ple_hd) = (8usize, 64usize);
    let ple_emb_dim = ple_n_heads * ple_hd;
    let ple_head_vocabs = [37u64, 41, 43, 47, 53, 59, 61, 67];
    let mut ple_head_offs = [0u64; 8];
    let mut running = 0u64;
    for i in 0..8 {
        ple_head_offs[i] = running;
        running += ple_head_vocabs[i];
    }
    let ple_total_rows = running as usize;

    fn ggml_id(c: quant::Canonical) -> u32 {
        use quant::Canonical::*;
        match c {
            F32 => 0, F16 => 1, Q8 => 8, Q6K => 14, Bf16 => 30,
            other => panic!("unexpected canon {other:?}"),
        }
    }
    // Non-periodic zero-mean fast synthetic weights (`1 / sqrt(k)` scaled so `e = 2048, hc_dim = 8192` stays ~O(1), never saturating FP16!)
    fn mk_t(seed: &mut u64, name: String, dims: Vec<u64>, canon: quant::Canonical) -> TensorDef {
        *seed += 1;
        let k = dims[0] as usize;
        let rows: usize = dims[1..].iter().product::<u64>().max(1) as usize;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let nb = rows * (k / be);
        let mut raw = vec![0u8; nb * bb];
        let mut s = (*seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let inv_sk = 1.0f32 / (k as f32).sqrt();
        match canon {
            Q8 => {
                let d_bytes = f16::from_f32(0.008 * inv_sk).to_le_bytes();
                for b in 0..nb {
                    let off = b * 34;
                    raw[off..off + 2].copy_from_slice(&d_bytes);
                    for w in 0..4 {
                        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                        raw[off + 2 + w * 8..off + 2 + (w + 1) * 8].copy_from_slice(&s.to_le_bytes());
                    }
                }
            }
            Q6K => {
                let d_bytes = f16::from_f32(0.002 * inv_sk).to_le_bytes();
                for b in 0..nb {
                    let off = b * 210;
                    for w in 0..24 {
                        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                        raw[off + w * 8..off + (w + 1) * 8].copy_from_slice(&s.to_le_bytes());
                    }
                    for j in 0..16 {
                        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                        raw[off + 192 + j] = (((s >> 24) as i8) >> 3) as u8;
                    }
                    raw[off + 208..off + 210].copy_from_slice(&d_bytes);
                }
            }
            Bf16 | F16 => {
                for i in 0..(rows * k) {
                    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                    let v = ((((s >> 32) as i32) >> 20) as f32) * (0.0005 * inv_sk);
                    let bits = if canon == F16 {
                        f16::from_f32(v).to_bits()
                    } else {
                        (v.to_bits() >> 16) as u16
                    };
                    raw[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            other => panic!("unexpected {other:?}"),
        }
        TensorDef { name, dims, ty: ggml_id(canon), bytes: raw }
    }
    fn mk_f32(seed: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32) -> TensorDef {
        *seed += 1;
        let ne: usize = dims.iter().product::<u64>() as usize;
        let vals: Vec<f32> = gen_f32(ne, *seed, scale).into_iter().map(|v| v + bias).collect();
        TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() }
    }

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($ex:expr_2021) => {{ $ex; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Qwen4-35B-A3B-abliterated-UD-Q6_K_XL"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", block_count as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 1));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", e as u32));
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
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 2048));
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, false, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 4, 4]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[1]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.ngram_size", 3));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.heads_per_ngram", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length_per_layer_input", ple_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.eos_token_id", 1));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[17, 31, 53]));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &ple_head_offs));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocabs));
    kv!(put_kv_u32(&mut kv, "qwen4exp.context_length", 131072));

    let mut seed = 2700u64;
    let mut s1 = Vec::<TensorDef>::new();
    s1.push(mk_t(&mut seed, "token_embd.weight".into(), vec![e as u64, vocab as u64], Q8));
    s1.push(mk_f32(&mut seed, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.1, 1.0));
    s1.push(mk_t(&mut seed, "output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], Q8));
    s1.push(mk_t(&mut seed, "output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], Q8));
    // Give `output.weight` well-separated row norms (`1.0 + (r % 17) * 0.15`) so top-1 vs top-2 logit margins
    // never land within 1e-6 FP32 ULP, and MTP drafts achieve real `accepted > 0` hits!
    {
        let mut out_t = mk_t(&mut seed, "output.weight".into(), vec![e as u64, vocab as u64], Q8);
        let b_per_row = e / 32;
        for r in 0..vocab {
            let mult = 1.0f32 + ((r * 7) % 19) as f32 * 0.12;
            let d_b = f16::from_f32(0.008 * mult / (e as f32).sqrt()).to_le_bytes();
            for b in 0..b_per_row {
                let off = (r * b_per_row + b) * 34;
                out_t.bytes[off..off + 2].copy_from_slice(&d_b);
            }
        }
        s1.push(out_t);
    }

    for il in 0..block_count {
        let is_mtp = il == n_trunk;
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            s1.push(mk_t(&mut seed, p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], Bf16));
            s1.push(mk_t(&mut seed, p("ple_value.weight"), vec![ple_emb_dim as u64, e as u64], Bf16));
            s1.push(mk_f32(&mut seed, p("ple_norm_key.weight"), vec![hc_dim as u64], 0.1, 1.0));
            s1.push(mk_f32(&mut seed, p("ple_norm_query.weight"), vec![hc_dim as u64], 0.1, 1.0));
            s1.push(mk_f32(&mut seed, p("ple_norm_conv.weight"), vec![hc_dim as u64], 0.1, 1.0));
            s1.push(mk_t(&mut seed, p("ple_conv1d.weight"), vec![4, hc_dim as u64], F16));
        }
        if is_mtp {
            s1.push(mk_f32(&mut seed, p("nextn.enorm.weight"), vec![e as u64], 0.1, 1.0));
            s1.push(mk_f32(&mut seed, p("nextn.hnorm.weight"), vec![hc_dim as u64], 0.1, 1.0));
            s1.push(mk_t(&mut seed, p("nextn.eh_proj.weight"), vec![(2 * e) as u64, e as u64], Q8));
            s1.push(mk_f32(&mut seed, p("nextn.hc_head_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
            s1.push(mk_t(&mut seed, p("nextn.hc_head_down.weight"), vec![hc_dim as u64, lr as u64], Q8));
            s1.push(mk_t(&mut seed, p("nextn.hc_head_up.weight"), vec![lr as u64, hc_dim as u64], Q8));
        }
        s1.push(mk_f32(&mut seed, p("hc_attn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
        s1.push(mk_t(&mut seed, p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], Q8));
        s1.push(mk_t(&mut seed, p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], Q8));
        if il < 2 {
            s1.push(mk_t(&mut seed, p("attn_qkv_gate.weight"), vec![e as u64, qkvz_dim as u64], Q8));
            s1.push(mk_t(&mut seed, p("ssm_beta_alpha.weight"), vec![e as u64, (2 * nv) as u64], Q8));
            s1.push(mk_f32(&mut seed, p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.05, 0.0));
            s1.push(mk_f32(&mut seed, p("ssm_dt.bias"), vec![nv as u64], 0.05, 0.4));
            s1.push(mk_f32(&mut seed, p("ssm_a"), vec![nv as u64], 0.05, -1.0));
            s1.push(mk_f32(&mut seed, p("ssm_norm.weight"), vec![ds as u64], 0.1, 1.0));
            s1.push(mk_t(&mut seed, p("ssm_out.weight"), vec![val_dim as u64, e as u64], Q8));
        } else {
            s1.push(mk_t(&mut seed, p("attn_q.weight"), vec![e as u64, (nh * 2 * hd) as u64], Q8));
            s1.push(mk_t(&mut seed, p("attn_k.weight"), vec![e as u64, (nkv * hd) as u64], Q8));
            s1.push(mk_t(&mut seed, p("attn_v.weight"), vec![e as u64, (nkv * hd) as u64], Q8));
            s1.push(mk_f32(&mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.1, 1.0));
            s1.push(mk_f32(&mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.1, 1.0));
            s1.push(mk_t(&mut seed, p("indexer.q_proj.weight"), vec![e as u64, (idx_h * idx_hd) as u64], Bf16));
            s1.push(mk_t(&mut seed, p("indexer.k_proj.weight"), vec![e as u64, idx_hd as u64], Bf16));
            s1.push(mk_f32(&mut seed, p("indexer.q_norm.weight"), vec![idx_hd as u64], 0.1, 1.0));
            s1.push(mk_f32(&mut seed, p("indexer.k_norm.weight"), vec![idx_hd as u64], 0.1, 1.0));
            s1.push(mk_t(&mut seed, p("attn_output.weight"), vec![(nh * hd) as u64, e as u64], Q8));
        }
        s1.push(mk_f32(&mut seed, p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0));
        s1.push(mk_t(&mut seed, p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], Q8));
        s1.push(mk_t(&mut seed, p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], Q8));
        s1.push(mk_f32(&mut seed, p("ffn_gate_inp.weight"), vec![e as u64, n_exp as u64], 0.08, 0.0));
        let exp_q = if is_mtp { Q8 } else { Q6K };
        s1.push(mk_t(&mut seed, p("ffn_gate_exps.weight"), vec![e as u64, n_ff as u64, n_exp as u64], exp_q));
        s1.push(mk_t(&mut seed, p("ffn_up_exps.weight"), vec![e as u64, n_ff as u64, n_exp as u64], exp_q));
        s1.push(mk_t(&mut seed, p("ffn_down_exps.weight"), vec![n_ff as u64, e as u64, n_exp as u64], exp_q));
        s1.push(mk_f32(&mut seed, p("ffn_gate_inp_shexp.weight"), vec![e as u64], 0.1, 0.0));
        s1.push(mk_t(&mut seed, p("ffn_gate_shexp.weight"), vec![e as u64, n_ff_sh as u64], Q8));
        s1.push(mk_t(&mut seed, p("ffn_up_shexp.weight"), vec![e as u64, n_ff_sh as u64], Q8));
        s1.push(mk_t(&mut seed, p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, e as u64], Q8));
    }

    let shard1 = tmp.join("Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf");
    let shard2 = tmp.join("Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00002-of-00002.gguf");
    write_gguf(&shard1, &kv, n_kv, &s1)?;
    drop(s1);
    let mut min_kv = Vec::new();
    put_kv_str(&mut min_kv, "general.architecture", "qwen4exp");
    let s2 = vec![mk_t(&mut seed, "per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_total_rows as u64], Q8)];
    write_gguf(&shard2, &min_kv, 1, &s2)?;

    let qsc_path = tmp.join("Qwen4-35B-A3B-abliterated-UD-Q6_K_XL.qsc");
    let g = Gguf::open(&shard1)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 1024, 8, None, true)?;
    assert!(eng.has_mtp);

    // 1. Bug 1A & 1B: Check N = 8, 16, 32, 64, 65, 74, 84 (> 80 tok!) against M=1, plus N = 540 (> 512 tok -> 64x256 WG=1024)!
    let prompt_540: Vec<u32> = (0..540).map(|i| ((i * 19 + 7) % 230 + 3) as u32).collect();
    eng.reset_state(&gpu)?;
    let mut m1_snaps: Vec<(usize, Vec<f32>)> = Vec::new();
    for (i, &t) in prompt_540[..84].iter().enumerate() {
        let (_, lg, _) = eng.step_logits(&gpu, t, i as u32)?;
        let len = i + 1;
        if matches!(len, 8 | 16 | 32 | 64 | 65 | 74 | 84) {
            m1_snaps.push((len, lg));
        }
    }

    for (len, ref_lg) in &m1_snaps {
        eng.reset_state(&gpu)?;
        let (pf_lg, _) = eng.eval_logits(&gpu, &prompt_540[..*len])?;
        assert!(pf_lg.iter().all(|v| v.is_finite()), "Issue #27 N={len}: non-finite prefill logits!");
        let cos = cosine(ref_lg, &pf_lg);
        let m1_arg = ref_lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let pf_arg = pf_lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        eprintln!("Issue #27 UD-Q6_K_XL N={len}: cos={cos:.6}, m1_arg={m1_arg}, pf_arg={pf_arg}");
        assert!(cos > 0.999, "Issue #27 UD-Q6_K_XL N={len} prefill cosine too low: {cos}");
        assert_eq!(pf_arg, m1_arg, "Issue #27 UD-Q6_K_XL N={len} argmax mismatch");
    }

    eng.reset_state(&gpu)?;
    let (pf_540, _) = eng.eval_logits(&gpu, &prompt_540)?;
    assert!(pf_540.iter().all(|v| v.is_finite()), "Issue #27 N=540: non-finite prefill logits!");
    eng.set_prefill_chunk_cap(Some(64));
    eng.reset_state(&gpu)?;
    let (pf_540_c64, _) = eng.eval_logits(&gpu, &prompt_540)?;
    eng.set_prefill_chunk_cap(None);
    let cos_540 = cosine(&pf_540, &pf_540_c64);
    eprintln!("Issue #27 UD-Q6_K_XL N=540 (single-chunk 64x256 WG=1024 vs --chunk 64): cos={cos_540:.6}");
    assert!(cos_540 > 0.9999, "Issue #27 N=540 single-chunk vs --chunk 64 cosine too low: {cos_540}");

    // 2. Bug 1C: Verify `cancel_flag` aborts multi-chunk prefill immediately!
    eng.set_prefill_chunk_cap(Some(64));
    let cancel = Arc::new(AtomicBool::new(true));
    eng.set_cancel_flag(Some(cancel));
    eng.reset_state(&gpu)?;
    let cancelled_res = eng.eval_logits(&gpu, &prompt_540);
    assert!(cancelled_res.is_err(), "expected prefill to abort immediately when cancel_flag is set");
    eng.set_cancel_flag(None);
    eng.set_prefill_chunk_cap(None);

    // 3. Bug 2: Direct M=2 verify Token-0 & Token-1 logit parity (`cos > 0.999999` on `Q8_0` K=8192 Hyper-Connections!)
    //    AND end-to-end greedy MTP (`batch_m=8->cmd_m2`, `batch_m=2`, and `generate_stream_spec` with accepted bursts!)
    //    matching `--no-draft` (`M = 1`) token-for-token with ZERO dropped or duplicated tokens!
    {
        eng.reset_state(&gpu)?;
        let (_, m1_a, _) = eng.step_logits(&gpu, 31, 0)?;
        let (_, m1_b, _) = eng.step_logits(&gpu, 47, 1)?;
        eng.reset_state(&gpu)?;
        let mut m2_lo = Vec::new();
        let (m2_preds, _) = eng.step_verify_slice(&gpu, &[31, 47], 0, Some(&mut m2_lo))?;
        let cos_t0 = cosine(&m1_a, &m2_lo[..vocab]);
        let cos_t1 = cosine(&m1_b, &m2_lo[vocab..2 * vocab]);
        eprintln!("Issue #27 UD-Q6_K_XL M=2 vs M=1: tok0 cos={cos_t0:.6}, tok1 (sh_sa[256..511]!) cos={cos_t1:.6}");
        assert!(cos_t0 > 0.99999 && cos_t1 > 0.99999, "Issue #27 M=2 Q8_0 K=8192 verify diverged: {cos_t0} / {cos_t1}");
        assert_eq!(m2_preds[0], m1_a.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
        assert_eq!(m2_preds[1], m1_b.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
    }

    let uae_prompt = &prompt_540[..84];
    eng.reset_state(&gpu)?;
    let mut no_draft_out = Vec::new();
    eng.generate_stream(&gpu, uae_prompt, 24, None, &mut |t| {
        no_draft_out.push(t);
        true
    })?;
    assert_eq!(no_draft_out.len(), 24);
    assert!(no_draft_out.iter().any(|&t| t != 0), "expected non-degenerate output tokens, got all '!' (0)");

    eng.reset_state(&gpu)?;
    let mut mtp_b8_out = Vec::new();
    let st_mtp8 = eng.generate_stream_mtp(&gpu, uae_prompt, 24, 1, &mut |t| {
        mtp_b8_out.push(t);
        true
    })?;
    eprintln!(
        "Issue #27 MTP b8: rounds={}, drafted={}, accepted={}",
        st_mtp8.rounds, st_mtp8.drafted, st_mtp8.accepted
    );
    assert_eq!(mtp_b8_out, no_draft_out, "Issue #27 UD-Q6_K_XL MTP (batch_m=8->cmd_m2) diverged from --no-draft");

    // Exercise high-acceptance rounds (`accepted >= 20`) on `UD-Q6_K_XL` via `generate_stream_spec` with `prediction`!
    eng.reset_state(&gpu)?;
    let mut hyb_out = Vec::new();
    let st_hyb = eng.generate_stream_spec(&gpu, Some(&sc), uae_prompt, 24, 1, None, Some(&no_draft_out), &[], &mut |t| {
        hyb_out.push(t);
        true
    })?;
    assert!(st_hyb.accepted >= 18, "expected >= 18 accepted tokens on UD-Q6_K_XL spec verify, got {}", st_hyb.accepted);
    assert_eq!(hyb_out, no_draft_out, "Issue #27 UD-Q6_K_XL high-acceptance MTP+Burst diverged from --no-draft");

    let mut eng_m2 = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 1024, 2, None, true)?;
    let mut mtp_b2_out = Vec::new();
    eng_m2.generate_stream_mtp(&gpu, uae_prompt, 24, 1, &mut |t| {
        mtp_b2_out.push(t);
        true
    })?;
    assert_eq!(mtp_b2_out, no_draft_out, "Issue #27 UD-Q6_K_XL MTP (batch_m=2) diverged from --no-draft");

    // Exact verify on the Q8 hyper-connection fixture: the toy model's HC down is BF16, so only this
    // fixture (Q8 output_hc_down 8192x256, like the real model's 260x8192 HC down) guards the Q8 shape switch.
    // EXACT_VERIFY_TEST_MODE: "" (both switches: must be exact), "shape_off" (safe math only), "fast" (shape only).
    // The two partial modes are for red checks in separate processes; they are expected to fail.
    {
        let mode = std::env::var("EXACT_VERIFY_TEST_MODE").unwrap_or_default();
        let _env = EnvRestore::set(&[
            ("QWEN4_EXACT_VERIFY", if mode == "shape_off" { None } else { Some("1") }),
            ("LUNATIC_MTL_MATH", if mode == "fast" { None } else { Some("safe") }),
            ("QWEN4_DEBUG_LAYER_DUMP", Some("1")),
        ]);
        let mut ex = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 1024, 2, None, true)?;
        drop(_env);
        let hcd = cfg.hc_dim() as usize;
        let prompt: Vec<u32> = (0..24u32).map(|i| (i * 29 + 5) % 200).collect();
        let (logits, _) = ex.eval_logits(&gpu, &prompt)?;
        let mut tok = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let mut pos = prompt.len() as u32;
        for step in 0..4 {
            let (v, _) = ex.step_verify_slice(&gpu, &[tok, tok], pos, None)?;
            let (_, m2) = ex.debug_layer_dump(&gpu)?;
            let (a, _) = ex.step(&gpu, tok, pos)?;
            let (m1, _) = ex.debug_layer_dump(&gpu)?;
            for il in 0..cfg.n_layer() as usize {
                let x = &m1[il * hcd..(il + 1) * hcd];
                let y = &m2[il * 2 * hcd..il * 2 * hcd + hcd];
                let differ = x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                assert_eq!(differ, 0, "exact verify ({mode:?}) step {step}: block {il} residual differs in {differ}/{hcd}");
            }
            assert_eq!(a, v[0], "exact verify step {step}: next token differs");
            tok = a;
            pos += 1;
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
struct EnvRestore {
    prev: Vec<(&'static str, Option<String>)>,
}

impl EnvRestore {
    fn set(pairs: &[(&'static str, Option<&str>)]) -> Self {
        let mut prev = Vec::with_capacity(pairs.len());
        for &(k, v) in pairs {
            prev.push((k, std::env::var(k).ok()));
            match v {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                Some(val) => unsafe { std::env::set_var(k, val) },
                // FIXME: Audit that the environment access only happens in single-threaded code.
                None => unsafe { std::env::remove_var(k) },
            }
        }
        Self { prev }
    }
}

impl Drop for EnvRestore {
    fn drop(&mut self) {
        for (k, v) in self.prev.drain(..) {
            match v {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                Some(val) => unsafe { std::env::set_var(k, val) },
                // FIXME: Audit that the environment access only happens in single-threaded code.
                None => unsafe { std::env::remove_var(k) },
            }
        }
    }
}

/// A toy single-file Qwen4 Q4_K_M model and its sidecar in a fresh temp dir, or None without a 32-wide GPU.
fn toy_branch_engine(tmp_name: &str) -> Result<Option<(Gpu, std::path::PathBuf, Gguf)>> {
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(None),
    };
    let tmp = std::env::temp_dir().join(format!("{tmp_name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir(&tmp)?;
    let g = Gguf::open(&build_single_file_qwen4_q4km(&tmp)?)?;
    sidecar::build(&g, &tmp.join("toy.qsc"), 16384)?;
    Ok(Some((gpu, tmp, g)))
}

#[test]
fn kv_estimate_follows_what_the_engine_allocates() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_qwen4_kv")? else { return Ok(()) };
    let (sc, cfg) = (Sidecar::open(&tmp.join("toy.qsc"))?, Qwen4Config::from_gguf(&g)?);
    for (slots, mtp) in [(1, true), (1, false), (2, false)] {
        common::assert_kv_growth(
            &format!("qwen4 slots={slots} mtp={mtp}"),
            &gpu,
            |ctx| {
                Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, ctx, 8, None, mtp, None, slots).unwrap();
            },
            |ctx| model::qwen4_gpu::kv_reservation_bytes(&gpu, &cfg, ctx, slots, mtp),
        );
    }
    std::fs::remove_dir_all(tmp)?;
    Ok(())
}

#[test]
fn sampled_m2_matches_screened_and_standalone_q6kp() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };
    let tmp = std::env::temp_dir().join(format!("lunatic_sampled_m2_{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let g = Gguf::open(&build_q4km_with_output(&tmp, true)?)?;
    let path = tmp.join("toy.qsc");
    sidecar::build(&g, &path, 16384)?;
    let sc = Sidecar::open(&path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let run = |cap, dump| -> Result<Vec<u32>> {
        let _env = EnvRestore::set(&[("QWEN4_DEBUG_LAYER_DUMP", dump), ("LUNATIC_Q6KP", Some("1")), ("LUNATIC_NO_Q6KP", None)]);
        let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 256, cap, None, true)?;
        let mut logits = Vec::new();
        eng.reset_state(&gpu)?;
        let turn: Vec<u32> = (1..=16).chain([31, 47]).collect();
        assert_eq!(eng.prime_prefix(&gpu, &turn[..16])?, 0);
        let (sampled, _) = eng.step_verify_slice(&gpu, &turn[16..], 16, Some(&mut logits))?;
        assert_eq!(logits.len(), 2 * 16_384);
        for (row, &arg) in logits.chunks_exact(16_384).zip(&sampled) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(max.is_finite() && max > 0.0);
            assert_eq!(row.iter().position(|&v| v == max), Some(arg as usize));
            assert!(arg < 8192);
            assert_eq!(row[arg as usize + 8192], max);
        }
        eng.commit_state(&gpu, 1)?; // reject the draft, then step the replacement
        let (_, next, _) = eng.step_logits(&gpu, 49, 17)?;
        assert_eq!(eng.restore_prefix_or_reset(&gpu, &turn, false)?, 16);
        let (greedy, _) = eng.step_verify_slice(&gpu, &turn[16..], 16, None)?;
        assert_eq!(greedy, sampled);
        eng.commit_state(&gpu, 1)?;
        assert_eq!(eng.step_logits(&gpu, 49, 17)?.1, next);
        Ok(logits.into_iter().map(f32::to_bits).collect())
    };
    // Dump mode retains the independent screened + standalone full-head schedule.
    let reference = run(2, Some("1"))?;
    for cap in [2, 8] {
        let got = run(cap, None)?;
        assert!(got == reference, "sampled M=2 logits differ with batch cap {cap}");
    }
    std::fs::remove_dir_all(tmp)?;
    Ok(())
}

#[test]
fn qwen4_verify_reuses_only_live_logit_rows() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_verify_logits")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 256, 8, None, true)?;
    let exact = match std::env::var("QWEN4_EXACT_VERIFY").as_deref() {
        Ok("1") | Ok("true") => true,
        Ok("0") | Ok("false") => false,
        _ => gpu.apple_family() == 8,
    };
    let mut logits = Vec::new();
    for n in [8, 3, 2, 1] {
        let tokens: Vec<_> = (0..n as u32).map(|i| i + n as u32).collect();
        eng.reset_state(&gpu)?;
        let (preds, _) = eng.step_verify_slice(&gpu, &tokens, 0, Some(&mut logits))?;
        assert_eq!(logits.len(), n * cfg.vocab_size as usize);
        assert_eq!(preds.len(), n);
        eng.reset_state(&gpu)?;
        // Metal's `M = 4` / `M = 8` hardware-matrix dense kernels (`qwen4_mm.metal`) multiply FP16 operands while
        // `M = 1/2` use the K-quant GEMV, so cumulative logit drift across blocks stays around `cos ~ 0.99996`.
        // Rows must still identify the same token (argmax equality); `qwen4_exact_verify_rows_match_m1_bit_for_bit`
        // enforces bitwise `M = 1` parity under `QWEN4_EXACT_VERIFY=1`.
        let min_cos = if cfg!(target_os = "macos") && n >= 3 && !exact { 0.9999 } else { 0.99999 };
        for (i, row) in logits.chunks_exact(cfg.vocab_size as usize).enumerate() {
            let (arg, reference, _) = eng.step_logits(&gpu, tokens[i], i as u32)?;
            assert_eq!(preds[i], arg);
            let cos = cosine(row, &reference);
            assert!(cos > min_cos, "n={n}, row={i}, cos={cos}");
        }
    }
    std::fs::remove_dir_all(tmp)?;
    Ok(())
}

/// Exact verify: row 0 of an M=2 verify batch must leave every block's residual bit-identical to M=1 decode of the
/// same token from the same state, so MTP under greedy emits plain decoding's tokens exactly. With QWEN4_EXACT_VERIFY
/// and LUNATIC_MTL_MATH=safe unset, the batched kernels change reduction order and this fails.
#[test]
fn qwen4_exact_verify_rows_match_m1_bit_for_bit() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let off = std::env::var("EXACT_VERIFY_TEST_OFF").as_deref() == Ok("1"); // red check
    let _env = EnvRestore::set(&[
        ("QWEN4_EXACT_VERIFY", if off { None } else { Some("1") }),
        ("LUNATIC_MTL_MATH", if off { None } else { Some("safe") }),
        ("QWEN4_DEBUG_LAYER_DUMP", Some("1")),
    ]);
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_exact_verify")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new(&g, &cfg, &sc, &gpu, 512, 2, None, true)?;
    drop(_env);
    let hc = cfg.hc_dim() as usize;
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 7 + 3) % 200).collect();
    let (logits, _) = eng.eval_logits(&gpu, &prompt)?;
    let mut tok = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    let mut pos = prompt.len() as u32;
    for step in 0..6 {
        let (v, _) = eng.step_verify_slice(&gpu, &[tok, tok], pos, None)?;
        let (_, m2) = eng.debug_layer_dump(&gpu)?;
        let (a, _) = eng.step(&gpu, tok, pos)?;
        let (m1, _) = eng.debug_layer_dump(&gpu)?;
        for il in 0..cfg.n_layer() as usize {
            let x = &m1[il * hc..(il + 1) * hc];
            let y = &m2[il * 2 * hc..il * 2 * hc + hc];
            let differ = x.iter().zip(y).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            assert_eq!(differ, 0, "step {step}: block {il} residual differs in {differ}/{hc} floats (M=1 vs M=2 row 0)");
        }
        assert_eq!(a, v[0], "step {step}: next token differs");
        tok = a;
        pos += 1;
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// One prefill policy for every greedy route: plain `generate_stream`, dedicated
/// `generate_stream_mtp` and `generate_stream_spec` must leave the same state after a prompt of any length, so the next
/// M=1 logits match bit for bit, with exact verify on. EXACT_VERIFY_TEST_OFF=1 (its own process) is the red check.
#[test]
fn qwen4_greedy_routes_prefill_identically_around_the_fast_prefill_threshold() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let off = std::env::var("EXACT_VERIFY_TEST_OFF").as_deref() == Ok("1");
    let _env = EnvRestore::set(&[
        ("QWEN4_EXACT_VERIFY", if off { None } else { Some("1") }),
        ("LUNATIC_MTL_MATH", if off { None } else { Some("safe") }),
    ]);
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_route_prefill")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut plain = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 1, None, false, None, 1)?;
    let mut spec = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 8, None, true, None, 1)?;
    drop(_env);
    let shadow_dummy = [vec![1u32, 2, 3]];
    for len in 7usize..=17 {
        let prompt: Vec<u32> = (0..len as u32).map(|i| (i * 11 + 2) % 150).collect();
        let after = |eng: &mut Qwen4Gpu, route: &str| -> Result<(u32, Vec<f32>)> {
            eng.reset_state(&gpu)?;
            let mut first = None;
            let mut sink = |t: u32| {
                first.get_or_insert(t);
                false
            };
            match route {
                "plain" => drop(eng.generate_stream(&gpu, &prompt, 1, None, &mut sink)?),
                "mtp" => drop(eng.generate_stream_mtp(&gpu, &prompt, 1, 1, &mut sink)?),
                "spec_shadow" => drop(eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 1, 1, None, None, &shadow_dummy, &mut sink)?),
                _ => drop(eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 1, 1, None, None, &[], &mut sink)?),
            }
            let t = first.expect("a first token");
            let (_, logits, _) = eng.step_logits(&gpu, t, len as u32)?;
            Ok((t, logits))
        };
        let (t0, l0) = after(&mut plain, "plain")?;
        for route in ["mtp", "spec", "spec_shadow"] {
            let (t, l) = after(&mut spec, route)?;
            assert_eq!(t, t0, "len {len}: {route} first token differs from plain");
            let differ = l.iter().zip(&l0).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(differ, 0, "len {len}: {route} next logits differ from plain in {differ}/{} entries", l.len());
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A speculative turn must end with the state plain decoding has: every emitted token stepped except the last one.
/// The spec loop committed accepted drafts before streaming them, so a stop inside an accepted burst left the stop
/// token (and drafts after it) in the state; the turn anchor, and the next request's restore point, landed later
/// than plain's (8x6, 14 Dec: 33,020 vs 33,018), and the next prefill split differently. Predictions taken from the
/// plain output force accepted bursts.
#[test]
fn qwen4_spec_turn_anchor_lands_where_plain_decoding_stops() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_turn_anchor")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut plain = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 2, None, false, None, 2)?;
    let mut spec = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 8, None, true, None, 2)?;
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 13 + 1) % 140).collect();
    let mut full = Vec::new();
    plain.reset_state(&gpu)?;
    plain.generate_stream(&gpu, &prompt, 24, None, &mut |t| {
        full.push(t);
        true
    })?;
    let query: Vec<u32> = prompt.iter().chain(&full).copied().chain([7u32]).collect();
    let mut accepted = 0;
    for max_new in (1..=12usize).chain([257]) {
        let mut out_p = Vec::new();
        plain.reset_state(&gpu)?;
        plain.generate_stream(&gpu, &prompt, max_new, None, &mut |t| {
            out_p.push(t);
            true
        })?;
        assert_eq!(out_p.len(), max_new);
        let hit_p = plain.restore_prefix_or_reset(&gpu, &query, false)?;
        let mut out_s = Vec::new();
        spec.reset_state(&gpu)?;
        let st = spec.generate_stream_spec(&gpu, Some(&sc), &prompt, max_new, 1, None, Some(&full), &[], &mut |t| {
            out_s.push(t);
            true
        })?;
        accepted += st.accepted;
        let hit_s = spec.restore_prefix_or_reset(&gpu, &query, false)?;
        assert_eq!(out_s, out_p, "max_new {max_new}: outputs differ");
        assert_eq!(hit_s, hit_p, "max_new {max_new}: spec turn anchor at {hit_s}, plain at {hit_p}");

        // Also check dedicated `generate_stream_mtp` (`fused_k1` at n_draft=1 AND `!fused_k1` at n_draft=2)!
        for nd in [1usize, 2] {
            let mut out_m = Vec::new();
            spec.reset_state(&gpu)?;
            let stats = spec.generate_stream_mtp(&gpu, &prompt, max_new, nd, &mut |t| {
                out_m.push(t);
                true
            })?;
            if max_new == 257 {
                assert!(stats.drafted - stats.accepted > nd, "need a rejection before the last round");
            }
            let hit_m = spec.restore_prefix_or_reset(&gpu, &query, false)?;
            assert_eq!(out_m, out_p, "max_new {max_new} mtp(nd={nd}): outputs differ");
            assert_eq!(hit_m, hit_p, "max_new {max_new} mtp(nd={nd}): turn anchor at {hit_m}, plain at {hit_p}");
        }
    }
    assert!(accepted > 0, "no draft was accepted: the test never exercised a stop inside an accepted burst");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// History banks start small and grow on demand into fresh storage (copy the bank's own valid rows,
/// publish at the same index, keep logical sync_from), and every restore across a growth gives cold-run output:
/// growth on a generated turn past the first capacity edge, another agent overwriting live KV, resume, and a true
/// fork from the older prompt.
#[test]
fn qwen4_compact_banks_grow_on_demand_and_restore_exactly() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_compact_banks")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 32768, 2, None, false, None, 1)?;
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 32768, 2, None, false, None, 2)?;
    eng.set_prefill_chunk_cap(Some(64));
    let full = eng.full_bank_bytes();
    assert!(eng.history_bank_bytes() * 4 < full, "banks should start small: {} of {full}", eng.history_bank_bytes());
    let mut cold = |prompt: &[u32]| -> Result<Vec<u32>> {
        oracle.reset_state(&gpu)?;
        let mut out = Vec::new();
        oracle.generate_stream(&gpu, prompt, 4, None, &mut |t| {
            out.push(t);
            true
        })?;
        Ok(out)
    };
    let turn = |eng: &mut Qwen4Gpu, prompt: &[u32]| -> Result<(usize, Vec<u32>)> {
        let hit = eng.restore_prefix_or_reset(&gpu, prompt, false)?;
        let mut out = Vec::new();
        eng.generate_stream(&gpu, &prompt[hit..], 4, None, &mut |t| {
            out.push(t);
            true
        })?;
        Ok((hit, out))
    };
    let a1: Vec<u32> = (0..4095u32).map(|i| (i * 7 + 1) % 120).collect();
    let (_, out_a1) = turn(&mut eng, &a1)?;
    assert_eq!(out_a1, cold(&a1)?);
    let b1: Vec<u32> = (0..200u32).map(|i| (i * 13 + 4) % 120).collect();
    let (_, out_b1) = turn(&mut eng, &b1)?;
    assert_eq!(out_b1, cold(&b1)?);
    let mut a2 = a1.clone();
    a2.extend_from_slice(&out_a1);
    a2.extend((0..10u32).map(|i| (i * 3 + 2) % 120));
    let (hit, out_a2) = turn(&mut eng, &a2)?;
    assert!(hit >= a1.len() + out_a1.len() - 1, "A resumed at {hit}, expected its turn end");
    assert_eq!(out_a2, cold(&a2)?, "A after growth diverged from cold");
    let mut fork = a1.clone();
    fork.extend((0..20u32).map(|i| (i * 29 + 3) % 120));
    let (hit, out_f) = turn(&mut eng, &fork)?;
    assert!(hit >= a1.len(), "fork from A's first prompt resumed at {hit}, expected >= {}", a1.len());
    assert_eq!(out_f, cold(&fork)?, "fork diverged from cold");
    // Interleave A again, then resume `fork` to prove the evicted-and-grown (`eff_from == 0`) bank restores cleanly!
    let mut a3 = a2.clone();
    a3.extend_from_slice(&out_a2);
    a3.extend((0..8u32).map(|i| (i * 5 + 9) % 120));
    let (hit_a3, out_a3) = turn(&mut eng, &a3)?;
    assert!(hit_a3 >= a2.len(), "A turn 3 resumed at {hit_a3}, expected >= {}", a2.len());
    assert_eq!(out_a3, cold(&a3)?, "A turn 3 diverged from cold");
    let mut fork2 = fork.clone();
    fork2.extend_from_slice(&out_f);
    fork2.extend((0..8u32).map(|i| (i * 17 + 6) % 120));
    let (hit_f2, out_f2) = turn(&mut eng, &fork2)?;
    assert!(hit_f2 >= fork.len(), "fork turn 2 resumed at {hit_f2}, expected >= {}", fork.len());
    assert_eq!(out_f2, cold(&fork2)?, "fork turn 2 from grown evicted bank diverged from cold");
    assert!(eng.history_bank_bytes() < full, "banks grew to full size: {} of {full}", eng.history_bank_bytes());
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Synthetic CI verification for `eval_logits_batch`: checks sequential `eval_logits` parity across
/// unaligned `pos0`, forced sub-batch splitting (`set_prefill_chunk_cap(Some(32))`), reversed-order
/// isolation, prefix immutability, multi-slot checkpoint restore, and interleaving with `generate_stream` + MTP.
#[test]
fn qwen4_eval_logits_batch_parity_subbatch_order_and_chat_interleave() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_eval_batch_ci")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 1, None, false, None, 1)?;
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 8, None, true, None, 2)?;
    assert!(eng.has_mtp, "expected inline MTP block active");

    let prefix: Vec<u32> = (0..37u32).map(|i| (i * 11 + 3) % 120).collect();
    let suf_lens = [9usize, 12, 8, 15, 11, 10];
    let suffixes: Vec<Vec<u32>> = suf_lens
        .iter()
        .enumerate()
        .map(|(qi, &len)| (0..len as u32).map(|j| (j * 17 + (qi as u32) * 29 + 7) % 120).collect())
        .collect();
    let suf_refs: Vec<&[u32]> = suffixes.iter().map(|s| s.as_slice()).collect();

    // 1. Sequential reference logits for each suffix on clean oracle (priming the exact same prefix with chunk_cap=32)
    oracle.set_prefill_chunk_cap(Some(32));
    oracle.reset_state(&gpu)?;
    assert_eq!(oracle.prime_prefix(&gpu, &prefix)?, 0);
    let mut seq_logits = Vec::with_capacity(suf_refs.len());
    for suf in &suf_refs {
        let mut full = prefix.clone();
        full.extend_from_slice(suf);
        let (logits, hit) = oracle.eval_logits(&gpu, &full)?;
        assert_eq!(hit, prefix.len());
        seq_logits.push(logits);
    }

    // 2. Prime + forced sub-batch `eval_logits_batch` (65 suffix tokens across cap=32 -> 3 sub-batches!)
    eng.set_prefill_chunk_cap(Some(32));
    eng.reset_state(&gpu)?;
    assert_eq!(eng.prime_prefix(&gpu, &prefix)?, 0);
    let (bat_logits, cached) = eng.eval_logits_batch(&gpu, &prefix, &suf_refs)?;
    assert_eq!(cached, prefix.len() * suf_refs.len());
    assert_eq!(bat_logits.len(), seq_logits.len());

    for (qi, (s_l, b_l)) in seq_logits.iter().zip(bat_logits.iter()).enumerate() {
        let max_diff = s_l.iter().zip(b_l.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        let s_am = s_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let b_am = b_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(s_am, b_am, "suffix {qi}: argmax mismatch ({s_am} vs {b_am})");
        assert!(max_diff < 1e-3, "suffix {qi}: max_logit_diff={max_diff} >= 1e-3");
    }

    // 3. Reversed-order cross-question isolation (exact 0.0 diff)
    let rev_refs: Vec<&[u32]> = suf_refs.iter().rev().copied().collect();
    let (rev_logits, _) = eng.eval_logits_batch(&gpu, &prefix, &rev_refs)?;
    for (qi, b_l) in bat_logits.iter().enumerate() {
        let r_l = &rev_logits[rev_logits.len() - 1 - qi];
        let rev_diff = b_l.iter().zip(r_l.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(rev_diff, 0.0, "suffix {qi}: reversed-order diff {rev_diff} != 0");
    }

    // 4. Prefix immutability: sequential eval_logits reusing `prefix` right after `eval_logits_batch`
    let mut probe_full = prefix.clone();
    probe_full.extend_from_slice(&suffixes[0]);
    let (probe_logits, probe_hit) = eng.eval_logits(&gpu, &probe_full)?;
    assert_eq!(probe_hit, prefix.len());
    let imm_diff = seq_logits[0]
        .iter()
        .zip(probe_logits.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(imm_diff < 1e-5, "post-batch prefix probe mutated (diff={imm_diff})");

    // 5. Interleave with normal chat (`generate_stream` + `generate_stream_spec` MTP) & multi-slot restore!
    eng.set_prefill_chunk_cap(None);
    oracle.set_prefill_chunk_cap(None);
    let chat_prompt: Vec<u32> = (0..53u32).map(|i| (i * 19 + 5) % 120).collect();
    oracle.reset_state(&gpu)?;
    let mut oracle_plain = Vec::new();
    oracle.generate_stream(&gpu, &chat_prompt, 8, None, &mut |t| {
        oracle_plain.push(t);
        true
    })?;

    // Run normal chat right after batched decisions without reset_state!
    let hit_chat1 = eng.restore_prefix_or_reset(&gpu, &chat_prompt, false)?;
    let mut eng_plain = Vec::new();
    eng.generate_stream(&gpu, &chat_prompt[hit_chat1..], 8, None, &mut |t| {
        eng_plain.push(t);
        true
    })?;
    assert_eq!(eng_plain, oracle_plain, "post-batch generate_stream diverged from cold oracle");

    // Run batched decision on another prefix, then resume `chat_prompt` with MTP!
    let (_, _) = eng.eval_logits_batch(&gpu, &prefix, &suf_refs[..3])?;
    let mut chat_turn2 = chat_prompt.clone();
    chat_turn2.extend_from_slice(&oracle_plain);
    chat_turn2.extend((0..6u32).map(|i| (i * 23 + 11) % 120));

    oracle.reset_state(&gpu)?;
    let mut oracle_turn2 = Vec::new();
    oracle.generate_stream(&gpu, &chat_turn2, 8, None, &mut |t| {
        oracle_turn2.push(t);
        true
    })?;

    let hit_chat2 = eng.restore_prefix_or_reset(&gpu, &chat_turn2, true)?;
    let mut eng_mtp = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &chat_turn2[hit_chat2..], 8, 1, None, None, &[], &mut |t| {
        eng_mtp.push(t);
        true
    })?;
    assert_eq!(eng_mtp, oracle_turn2, "post-batch MTP resume diverged from cold oracle");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
#[ignore]
fn bench_qwen4_ud_q4km_248k_dflash2_on_m4() -> Result<()> {
    use quant::Canonical;
    use std::time::Instant;

    let gpu = Gpu::new()?;
    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_ud_q4km_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    // Exact Unsloth `Qwen4-35B-A3B-UD-Q4_K_M` shapes & GGML types (4-layer 3:1 GDN:QSA super-block + full 248,320 Q8_0 LM head + full 5L Gufo DFlash2):
    let e = 2048usize;
    let hc = 4usize;
    let hc_dim = hc * e; // 8192
    let lr = 256usize;
    let vocab = 248_320usize;
    let block_count = 4usize; // [GDN(IQ4_XS/Q5_K), GDN(Q4_K/Q5_K), GDN(Q4_K/Q5_K), QSA(Q4_K/Q5_K)]
    let nk = 16usize;
    let nv = 32usize;
    let ds = 128usize;
    let key_dim = nk * ds; // 2048
    let val_dim = nv * ds; // 4096
    let conv_dim = 2 * key_dim + val_dim; // 8192
    let qkvz_dim = conv_dim + val_dim; // 12288
    let nh = 32usize;
    let nkv = 4usize;
    let hd = 256usize;
    let idx_h = 16usize;
    let idx_hd = 128usize;
    let n_exp = 256usize;
    let top_k = 8usize;
    let n_ff = 512usize;
    let n_ff_sh = 512usize; // exact UD-Q4_K_M shared expert dims=[2048, 512]
    let ple_n_heads = 16usize;
    let ple_hd = 128usize; // exact UD-Q4_K_M PLE dims=[128, N]
    let ple_emb_dim = ple_n_heads * ple_hd; // 2048
    let ple_head_vocabs = [4099u64, 4111, 4127, 4129, 4133, 4139, 4153, 4157, 4159, 4177, 4201, 4211, 4217, 4219, 4229, 4231];
    let mut ple_head_offs = [0u64; 16];
    let mut running = 0u64;
    for (i, &v) in ple_head_vocabs.iter().enumerate() {
        ple_head_offs[i] = running;
        running += v;
    }
    let ple_total_rows = running as usize;

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($ex:expr) => {{ $ex; n_kv += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "qwen4exp"));
    kv!(put_kv_str(&mut kv, "general.name", "Qwen4-35B-A3B-UD-Q4_K_M-Bench"));
    kv!(put_kv_u32(&mut kv, "qwen4exp.block_count", block_count as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.nextn_predict_layers", 0));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length", e as u32));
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
    kv!(put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 2048));
    kv!(put_kv_bool_arr(&mut kv, "qwen4exp.attention.recurrent_layers", &[true, true, true, false]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.attention.compress_ratios", &[0, 0, 0, 4]));
    kv!(put_kv_u32_arr(&mut kv, "qwen4exp.ple.layers", &[1]));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.ngram_size", 5));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.heads_per_ngram", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.embedding_length_per_layer_input", ple_hd as u32));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.conv_kernel", 4));
    kv!(put_kv_u32(&mut kv, "qwen4exp.ple.eos_token_id", 1));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.layer_multipliers", &[17, 31, 53, 71, 97]));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_vocab_sizes", &ple_head_vocabs));
    kv!(put_kv_u64_arr(&mut kv, "qwen4exp.ple.head_offsets", &ple_head_offs));

    let fast_raw = |canon: Canonical, n_elems: usize, seed: u64| -> (u32, Vec<u8>) {
        let ty = match canon {
            Canonical::Q8 => 8,
            Canonical::Q4K => 12,
            Canonical::Q5K => 13,
            Canonical::Q6K => 14,
            Canonical::Iq4Nl => 20,
            Canonical::Iq4Xs => 23,
            Canonical::Bf16 => 30,
            _ => unreachable!(),
        };
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let nb = n_elems / be;
        let mut raw = vec![0x55u8; nb * bb];
        let d_b = f16::from_f32(0.01).to_le_bytes();
        let dm_b = f16::from_f32(0.002).to_le_bytes();
        for b in (0..nb).step_by(17) {
            let off = b * bb;
            match canon {
                Canonical::Q8 | Canonical::Iq4Nl | Canonical::Iq4Xs => raw[off..off + 2].copy_from_slice(&d_b),
                Canonical::Q4K | Canonical::Q5K => {
                    raw[off..off + 2].copy_from_slice(&d_b);
                    raw[off + 2..off + 4].copy_from_slice(&dm_b);
                    for j in 4..16 { raw[off + j] = ((seed as u8).wrapping_add(j as u8)) & 0x0F; }
                }
                Canonical::Bf16 => {
                    let bits = ((0.01f32.to_bits()) >> 16) as u16;
                    raw[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                }
                _ => {}
            }
        }
        if matches!(canon, Canonical::Q8 | Canonical::Iq4Nl | Canonical::Iq4Xs | Canonical::Q4K | Canonical::Q5K) {
            // Ensure zero NaN FP16 scales in every block header (`0x5555` is finite positive half ~85.3, safe, scale down to 0x2E00 = ~0.0977)
            for b in 0..nb {
                let off = b * bb;
                raw[off..off + 2].copy_from_slice(&d_b);
                if matches!(canon, Canonical::Q4K | Canonical::Q5K) {
                    raw[off + 2..off + 4].copy_from_slice(&dm_b);
                }
            }
        } else if canon == Canonical::Bf16 {
            let bits = ((0.01f32.to_bits()) >> 16) as u16;
            for chunk in raw.chunks_exact_mut(2) {
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
        }
        (ty, raw)
    };

    let mut tensors = Vec::<TensorDef>::new();
    let mut seed = 7700u64;
    macro_rules! add_c {
        ($name:expr, $dims:expr, $c:expr) => {{
            seed += 1;
            let dims: Vec<u64> = $dims;
            let ne: usize = dims.iter().product::<u64>() as usize;
            let (ty, bytes) = fast_raw($c, ne, seed);
            tensors.push(TensorDef { name: $name, dims, ty, bytes });
        }};
    }
    macro_rules! add_f32_c {
        ($name:expr, $dims:expr, $val:expr) => {{
            let dims: Vec<u64> = $dims;
            let ne: usize = dims.iter().product::<u64>() as usize;
            let vals = vec![$val as f32; ne];
            tensors.push(TensorDef { name: $name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
        }};
    }

    // Exact UD-Q4_K_M global tensors: token_embd=Q5_K, output_hc_*=Q8_0, output.weight=[2048, 248320] Q8_0, PLE=IQ4_NL!
    add_c!("token_embd.weight".into(), vec![e as u64, vocab as u64], Canonical::Q5K);
    add_f32_c!("output_hc_norm.weight".into(), vec![hc_dim as u64], 1.0);
    add_c!("output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], Canonical::Q8);
    add_c!("output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], Canonical::Q8);
    add_c!("output.weight".into(), vec![e as u64, vocab as u64], Canonical::Q8);
    add_c!("per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_total_rows as u64], Canonical::Iq4Nl);

    for il in 0..block_count {
        let p = |s: &str| format!("blk.{il}.{s}");
        if il == 1 {
            add_c!(p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], Canonical::Q8);
            add_c!(p("ple_value.weight"), vec![ple_emb_dim as u64, e as u64], Canonical::Q8);
            add_f32_c!(p("ple_norm_key.weight"), vec![hc_dim as u64], 1.0);
            add_f32_c!(p("ple_norm_query.weight"), vec![hc_dim as u64], 1.0);
            add_f32_c!(p("ple_norm_conv.weight"), vec![hc_dim as u64], 1.0);
            add_c!(p("ple_conv1d.weight"), vec![4, hc_dim as u64], Canonical::Bf16);
        }
        add_f32_c!(p("hc_attn_norm.weight"), vec![hc_dim as u64], 1.0);
        add_c!(p("hc_attn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], Canonical::Q8);
        add_c!(p("hc_attn_up.weight"), vec![lr as u64, hc_dim as u64], Canonical::Q8);
        if il < 3 {
            add_c!(p("attn_qkv_gate.weight"), vec![e as u64, qkvz_dim as u64], Canonical::Q8);
            add_c!(p("ssm_beta_alpha.weight"), vec![e as u64, (2 * nv) as u64], Canonical::Q8);
            add_f32_c!(p("ssm_conv1d.weight"), vec![4, conv_dim as u64], 0.05);
            add_f32_c!(p("ssm_dt.bias"), vec![nv as u64], -0.5);
            add_f32_c!(p("ssm_a"), vec![nv as u64], -0.4);
            add_f32_c!(p("ssm_norm.weight"), vec![ds as u64], 1.0);
            add_c!(p("ssm_out.weight"), vec![val_dim as u64, e as u64], Canonical::Q8);
        } else {
            add_c!(p("attn_q.weight"), vec![e as u64, (nh * 2 * hd) as u64], Canonical::Q8);
            add_c!(p("attn_k.weight"), vec![e as u64, (nkv * hd) as u64], Canonical::Q8);
            add_c!(p("attn_v.weight"), vec![e as u64, (nkv * hd) as u64], Canonical::Q8);
            add_f32_c!(p("attn_q_norm.weight"), vec![hd as u64], 1.0);
            add_f32_c!(p("attn_k_norm.weight"), vec![hd as u64], 1.0);
            add_c!(p("indexer.q_proj.weight"), vec![e as u64, (idx_h * idx_hd) as u64], Canonical::Bf16);
            add_c!(p("indexer.k_proj.weight"), vec![e as u64, idx_hd as u64], Canonical::Bf16);
            add_f32_c!(p("indexer.q_norm.weight"), vec![idx_hd as u64], 1.0);
            add_f32_c!(p("indexer.k_norm.weight"), vec![idx_hd as u64], 1.0);
            add_c!(p("attn_output.weight"), vec![(nh * hd) as u64, e as u64], Canonical::Q8);
        }
        add_f32_c!(p("hc_ffn_norm.weight"), vec![hc_dim as u64], 1.0);
        add_c!(p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], Canonical::Q8);
        add_c!(p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], Canonical::Q8);
        let mut r_vals = vec![0.0f32; e * n_exp];
        for ex in 0..n_exp {
            r_vals[ex * e + (ex % e)] = 1.0 + (ex as f32) * 0.001;
        }
        tensors.push(TensorDef {
            name: p("ffn_gate_inp.weight"),
            dims: vec![e as u64, n_exp as u64],
            ty: 0,
            bytes: bytemuck::cast_slice(&r_vals).to_vec(),
        });
        let gu_c = if il == 0 { Canonical::Iq4Xs } else { Canonical::Q4K };
        add_c!(p("ffn_gate_exps.weight"), vec![e as u64, n_ff as u64, n_exp as u64], gu_c);
        add_c!(p("ffn_up_exps.weight"), vec![e as u64, n_ff as u64, n_exp as u64], gu_c);
        add_c!(p("ffn_down_exps.weight"), vec![n_ff as u64, e as u64, n_exp as u64], Canonical::Q5K);
        add_f32_c!(p("ffn_gate_inp_shexp.weight"), vec![e as u64], 0.05);
        add_c!(p("ffn_gate_shexp.weight"), vec![e as u64, n_ff_sh as u64], Canonical::Q8);
        add_c!(p("ffn_up_shexp.weight"), vec![e as u64, n_ff_sh as u64], Canonical::Q8);
        add_c!(p("ffn_down_shexp.weight"), vec![n_ff_sh as u64, e as u64], Canonical::Q8);
    }

    let gguf_path = tmp.join("Qwen4-35B-UD-Q4_K_M.gguf");
    write_gguf(&gguf_path, &kv, n_kv, &tensors)?;
    drop(tensors);

    // Build exact Gufo `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (5L, H=2048, FFN=6144, nh=16, nkv=2, hd=128, 5 taps -> fc=[10240, 2048] Q4_K)!
    let df_path = {
        let mut dkv = Vec::new();
        let mut dn_kv = 0u64;
        macro_rules! dkv { ($ex:expr) => {{ $ex; dn_kv += 1; }}; }
        dkv!(put_kv_str(&mut dkv, "general.architecture", "dflash"));
        dkv!(put_kv_u32(&mut dkv, "dflash.block_count", 5));
        dkv!(put_kv_u32(&mut dkv, "dflash.embedding_length", 2048));
        dkv!(put_kv_u32(&mut dkv, "dflash.feed_forward_length", 6144));
        dkv!(put_kv_u32(&mut dkv, "dflash.attention.head_count", 16));
        dkv!(put_kv_u32(&mut dkv, "dflash.attention.head_count_kv", 2));
        dkv!(put_kv_u32(&mut dkv, "dflash.attention.key_length", 128));
        dkv!(put_kv_u32(&mut dkv, "dflash.attention.sliding_window", 2048));
        dkv!(put_kv_f32(&mut dkv, "dflash.attention.layer_norm_rms_epsilon", 1e-6));
        dkv!(put_kv_u32(&mut dkv, "dflash.rope.dimension_count", 128));
        dkv!(put_kv_f32(&mut dkv, "dflash.rope.freq_base", 10_000_000.0));
        dkv!(put_kv_u32(&mut dkv, "dflash.block_size", 8));
        dkv!(put_kv_u32(&mut dkv, "dflash.conv_kernel_size", 2));
        dkv!(put_kv_u32(&mut dkv, "dflash.conv_group_size", 16));
        dkv!(put_kv_u32(&mut dkv, "dflash.selector_rank", 256));
        dkv!(put_kv_u32(&mut dkv, "dflash.selector_top_k", 16));
        dkv!(put_kv_f32(&mut dkv, "dflash.logit_scale", 1.0));
        dkv!(put_kv_u32(&mut dkv, "tokenizer.ggml.mask_token_id", 248077));
        dkv!(put_kv_u32_arr(&mut dkv, "dflash.target_layers", &[0, 1, 2, 3, 3]));
        let mut dt = Vec::<TensorDef>::new();
        macro_rules! df_c {
            ($name:expr, $dims:expr, $c:expr) => {{
                seed += 1;
                let dims: Vec<u64> = $dims;
                let ne: usize = dims.iter().product::<u64>() as usize;
                let (ty, bytes) = fast_raw($c, ne, seed);
                dt.push(TensorDef { name: $name, dims, ty, bytes });
            }};
        }
        macro_rules! df_f32 {
            ($name:expr, $dims:expr, $val:expr) => {{
                let dims: Vec<u64> = $dims;
                let ne: usize = dims.iter().product::<u64>() as usize;
                let vals = vec![$val as f32; ne];
                dt.push(TensorDef { name: $name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
            }};
        }
        df_c!("fc.weight".into(), vec![10240, 2048], Canonical::Q4K);
        df_f32!("enc.output_norm.weight".into(), vec![2048], 1.0);
        df_f32!("output_norm.weight".into(), vec![2048], 1.0);
        df_c!("selector_hidden.weight".into(), vec![2048, 256], Canonical::Q4K);
        df_c!("selector_predecessor.weight".into(), vec![256, vocab as u64], Canonical::Q4K);
        df_c!("selector_successor.weight".into(), vec![256, vocab as u64], Canonical::Q4K);
        for il in 0..5 {
            let p = |s: &str| format!("blk.{il}.{s}");
            df_f32!(p("attn_norm.weight"), vec![2048], 1.0);
            df_f32!(p("ffn_norm.weight"), vec![2048], 1.0);
            df_f32!(p("attn_conv_base"), vec![2048, 2, 2], 0.05);
            df_c!(p("attn_conv_proj.weight"), vec![2048, 512], Canonical::Q4K);
            df_c!(p("attn_q.weight"), vec![2048, 2048], Canonical::Q4K);
            df_c!(p("attn_k.weight"), vec![2048, 256], Canonical::Q4K);
            df_c!(p("attn_v.weight"), vec![2048, 256], Canonical::Q4K);
            df_c!(p("attn_output.weight"), vec![2048, 2048], Canonical::Q4K);
            df_f32!(p("attn_q_norm.weight"), vec![128], 1.0);
            df_f32!(p("attn_k_norm.weight"), vec![128], 1.0);
            df_f32!(p("ffn_conv_base"), vec![2048, 2, 2], 0.05);
            df_c!(p("ffn_conv_proj.weight"), vec![2048, 512], Canonical::Q4K);
            df_c!(p("ffn_gate.weight"), vec![2048, 6144], Canonical::Q4K);
            df_c!(p("ffn_up.weight"), vec![2048, 6144], Canonical::Q4K);
            df_c!(p("ffn_down.weight"), vec![6144, 2048], Canonical::Q4K);
        }
        let dp = tmp.join("dflash-Qwen4-35B-A3B-Q4_K_M.gguf");
        write_gguf(&dp, &dkv, dn_kv, &dt)?;
        dp
    };

    let qsc_path = tmp.join("Qwen4-35B-UD-Q4_K_M.qsc");
    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 4096, 8, None, true, Some(&df_path), 1)?;
    eng.enable_auto_history_banks(&gpu, 4)?;

    // 1. Measure cold first-request 57-tok TTFT vs warmed 57-tok TTFT!
    let p_code1: Vec<u32> = (0..57).map(|i| (100 + i * 7) as u32).collect();
    let p_code2: Vec<u32> = (0..57).map(|i| if i < 36 { (100 + i * 7) as u32 } else { (500 + i * 11) as u32 }).collect();
    let p_code3: Vec<u32> = (0..57).map(|i| if i < 36 { (100 + i * 7) as u32 } else { (900 + i * 13) as u32 }).collect();

    let t_first = Instant::now();
    let mut first_ttft_ms = 0.0;
    let hit0 = eng.restore_prefix_or_reset(&gpu, &p_code1, false)?;
    let _ = eng.generate_stream_spec(&gpu, Some(&sc), &p_code1[hit0..], 8, 7, None, None, &[], &mut |_| {
        if first_ttft_ms == 0.0 { first_ttft_ms = t_first.elapsed().as_secs_f64() * 1000.0; }
        true
    })?;

    // Rotate p_code2 -> p_code3 -> repeat p_code1 -> repeat p_code2 -> repeat p_code3 (friend's exact 3-prompt pass!)
    let mut hits = Vec::new();
    let mut warm_ttfts = Vec::new();
    for p in [&p_code2, &p_code3, &p_code1, &p_code2, &p_code3] {
        let t0 = Instant::now();
        let mut ttft = 0.0;
        let h = eng.restore_prefix_or_reset(&gpu, p, false)?;
        hits.push(h);
        let _ = eng.generate_stream_spec(&gpu, Some(&sc), &p[h..], 8, 7, None, None, &[], &mut |_| {
            if ttft == 0.0 { ttft = t0.elapsed().as_secs_f64() * 1000.0; }
            true
        })?;
        warm_ttfts.push(ttft);
    }

    // 2. Measure M=1, M=4, M=8 verify (4L + 248K Q8_0 LM head) & DFlash2 propose + commit!
    eng.reset_state(&gpu)?;
    let _ = eng.prefill_fast(&gpu, &p_code1, false)?;
    let (mut s_m1, mut s_v4, mut s_v8) = (0.0, 0.0, 0.0);
    for i in 0..10u32 {
        s_m1 += eng.step(&gpu, 200 + i, 57 + i)?.1;
    }
    for i in 0..10u32 {
        s_v4 += eng.step_verify_slice(&gpu, &[300 + i, 301, 302, 303], 70, None)?.1;
        s_v8 += eng.step_verify_slice(&gpu, &[300 + i, 301, 302, 303, 304, 305, 306, 307], 70, None)?.1;
    }
    let anchor_emb = vec![0.02f32; e];
    let mut out_blk = Vec::with_capacity(8);
    let (df2_prop_ms, df2_tap_ms) = {
        let df2 = eng.dflash2.as_mut().unwrap();
        let _ = df2.commit_staged_taps(&gpu, 5, 70)?;
        let _ = df2.propose_block(&gpu, 300, &anchor_emb, 75, &mut out_blk)?;
        let (mut sp, mut st) = (0.0, 0.0);
        for i in 0..16u32 {
            st += df2.commit_staged_taps(&gpu, 5, 80 + i)?;
            sp += df2.propose_block(&gpu, 300 + (i & 7), &anchor_emb, 85 + i, &mut out_blk)?;
        }
        (sp / 16.0 * 1000.0, st / 16.0 * 1000.0)
    };

    // 3. Measure 128-tok JSON-edit copy-burst decode (no prediction field, pure prompt JSON reuse!)
    eng.reset_state(&gpu)?;
    let p_json: Vec<u32> = (0..32).map(|i| (40 + i) as u32).collect();
    let mut ref_json_out = Vec::new();
    let _ = eng.generate_stream(&gpu, &p_json, 128, None, &mut |t| { ref_json_out.push(t); true })?;
    // Embed `ref_json_out` inside a 168-tok JSON edit prompt so ShadowBurstDrafter matches it from prompt alone!
    let mut edit_prompt = vec![15u32; 20];
    edit_prompt.extend_from_slice(&p_json[p_json.len() - 6..]);
    edit_prompt.extend_from_slice(&ref_json_out);
    edit_prompt.extend_from_slice(&p_json); // suffix ends identically to p_json -> model emits similar/matching burst if weights match, or test with shadow_views!
    let shadows = vec![{
        let mut sv = p_json[p_json.len() - 6..].to_vec();
        sv.extend_from_slice(&ref_json_out);
        sv
    }];
    eng.reset_state(&gpu)?;
    let mut burst_out = Vec::new();
    let t_edit = Instant::now();
    let st_edit = eng.generate_stream_spec(&gpu, Some(&sc), &p_json, 128, 7, None, None, &shadows, &mut |t| {
        burst_out.push(t);
        true
    })?;
    let edit_dec_s = (t_edit.elapsed().as_secs_f64() - st_edit.prefill_secs).max(1e-9);
    assert_eq!(burst_out, ref_json_out);

    // Also test a true ONE-VALUE JSON EDIT (1 mutated value at token #47 out of 128 -> forces mid-32-block
    // partial acceptance + recurrent state rollback + DFlash2 recovery + wide-burst re-lock!)
    let shadows_one_val = vec![{
        let mut sv = p_json[p_json.len() - 6..].to_vec();
        let mut edited = ref_json_out.clone();
        edited[47] = edited[47].wrapping_add(137) % 1000;
        sv.extend_from_slice(&edited);
        sv
    }];
    eng.reset_state(&gpu)?;
    let mut one_val_out = Vec::new();
    let t_ov = Instant::now();
    let st_ov = eng.generate_stream_spec(&gpu, Some(&sc), &p_json, 128, 7, None, None, &shadows_one_val, &mut |t| {
        one_val_out.push(t);
        true
    })?;
    let ov_dec_s = (t_ov.elapsed().as_secs_f64() - st_ov.prefill_secs).max(1e-9);
    assert_eq!(one_val_out, ref_json_out, "one-value JSON edit wide-burst rollback must match M=1 greedy 100%");

    eprintln!("\n================ UD-Q4_K_M + 248K Q8_0 HEAD + GUFO DFLASH2 M4 PROFILE ================");
    eprintln!("  First-request 57-tok TTFT: {:.2} ms | Rotation cached hits [p2,p3,p1_rep,p2_rep,p3_rep]: {:?} | TTFTs: {:.2?} ms",
        first_ttft_ms, hits, warm_ttfts);
    eprintln!("  4L + 248K Q8_0 Head: M=1 = {:.3} ms | M=4 = {:.3} ms | M=8 = {:.3} ms ({:.2}x M=1)",
        s_m1 / 10.0 * 1000.0, s_v4 / 10.0 * 1000.0, s_v8 / 10.0 * 1000.0, (s_v8 / s_m1));
    eprintln!("  Gufo DFlash2 (5L + 49K Q8_0 shortlist): propose_block = {:.3} ms | commit_taps(5) = {:.3} ms (total = {:.3} ms)",
        df2_prop_ms, df2_tap_ms, df2_prop_ms + df2_tap_ms);
    eprintln!("  128-tok Pure Copy Burst: {:.1} tok/s (rounds={}, acc={}/{}) | 1-Value Mutated JSON Edit: {:.1} tok/s (rounds={}, acc={}/{})",
        127.0 / edit_dec_s, st_edit.rounds, st_edit.accepted, st_edit.drafted,
        127.0 / ov_dec_s, st_ov.rounds, st_ov.accepted, st_ov.drafted);

    eng.profile_categories(&gpu, 205, 90)?;
    eng.profile_prefill(&gpu, 57)?;
    eng.profile_prefill(&gpu, 512)?;

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen4_phase1_short_qsa_fused_q6k_argmax_and_pipelined_df2_commit_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use model::sample::SampleCfg;

    let gpu = match Gpu::new() {
        Ok(g) if g.coopmat.supported => g,
        _ => return Ok(()),
    };

    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_phase1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    // `tied_q6kp = true` builds a `16,384`-vocab `Q6_K` `output.weight` (`>= 2048` rows, exercising
    // `OUT_MODE = 3` fused per-WG greedy argmax + full-logits verify graphs + `Q6_K` `KQ_TWO`!).
    let gguf_path = build_q4km_with_output(&tmp, true)?;
    let _df2_path = build_toy_dflash2_gguf(&tmp)?;
    let qsc_path = tmp.join("Qwen4-Phase1-Q4_K_M.qsc");
    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    // `ctx = 1024` > `idx_top_k (16)` so both `cmd_*_short` (`pos < 16`) and `cmd_*` (`pos >= 16`)
    // are recorded AND startup `df2_costs` micro-calibration runs (`ctx >= 1024`)!
    let mut eng = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 1024, 8, None, true, None)?;
    assert!(eng.dflash2.is_some());

    // Prompt length 10 (`< 16`) -> generation crosses the `short_limit = 16` boundary mid-stream!
    let prompt: Vec<u32> = (0..10).map(|i| ((i * 17 + 5) % 120) as u32).collect();

    // 1. Plain M=1 greedy across `pos = 10..26` (crosses short_qsa -> sparse_qsa at pos = 16!)
    eng.reset_state(&gpu)?;
    let mut plain_toks = Vec::new();
    eng.generate_stream(&gpu, &prompt, 16, None, &mut |t| {
        plain_toks.push(t);
        true
    })?;
    assert_eq!(plain_toks.len(), 16);

    // 2. DFlash-2 greedy with `OUT_MODE = 3` fused `Q6_K` argmax + fused async `(ReplaySSM + DF2 tap commit)`
    //    crossing `pos = 16` (`LUNATIC_VERIFY_ROWS=all` forces M=8 verify across the boundary!).
    {
        let _env = EnvRestore::set(&[("LUNATIC_VERIFY_ROWS", Some("all"))]);
        eng.reset_state(&gpu)?;
        let mut df2_all = Vec::new();
        let st_all = eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 16, 7, None, None, &[], &mut |t| {
            df2_all.push(t);
            true
        })?;
        assert!(st_all.rounds > 0 && st_all.drafted >= 7);
        assert_eq!(df2_all, plain_toks, "DFlash2 M=8 OUT_MODE=3 + short_qsa boundary diverged from plain M=1");
    }

    // 3. Default calibrated `df2_costs` auto verify-rows path:
    eng.reset_state(&gpu)?;
    let mut df2_auto = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 16, 7, None, None, &[], &mut |t| {
        df2_auto.push(t);
        true
    })?;
    assert_eq!(df2_auto, plain_toks, "DFlash2 calibrated auto verify-rows diverged from plain M=1");

    // 4. At T > 0 the verify graph ends in the full logits instead of the per-tile argmax. Same tokens, before and
    //    after the short-attention boundary, and the logits a plain step gives.
    for (pos, n) in [(0u32, 8usize), (0, 4), (0, 3), (0, 2), (16, 8), (16, 4), (16, 2)] {
        let text: Vec<u32> = (0..pos + n as u32).map(|i| (i * 17 + 5) % 120).collect();
        let vocab = cfg.vocab_size as usize;
        let mut plain = Vec::new();
        eng.reset_state(&gpu)?;
        for (i, &t) in text.iter().enumerate() {
            plain.push(eng.step_logits(&gpu, t, i as u32)?);
        }
        let mut verify = |logits: Option<&mut Vec<f32>>| -> Result<Vec<u32>> {
            eng.reset_state(&gpu)?;
            for (i, &t) in text[..pos as usize].iter().enumerate() {
                eng.step(&gpu, t, i as u32)?;
            }
            Ok(eng.step_verify_slice(&gpu, &text[pos as usize..], pos, logits)?.0)
        };
        let mut logits = Vec::new();
        let sampled = verify(Some(&mut logits))?;
        assert_eq!(sampled, verify(None)?, "pos {pos}, {n} rows");
        assert_eq!(logits.len(), n * vocab);
        for (i, row) in logits.chunks_exact(vocab).enumerate() {
            let (arg, reference, _) = &plain[pos as usize + i];
            assert_eq!(model::sample::argmax(row), sampled[i], "pos {pos}, {n} rows, row {i}");
            // The wide kernels round differently from the plain step's, which may swap two near-equal tokens.
            let behind = reference[*arg as usize] - reference[sampled[i] as usize];
            assert!(behind < 0.1, "pos {pos}, {n} rows, row {i}: {behind} behind the plain step's choice");
            let cos = cosine(row, reference);
            assert!(cos > 0.9999, "pos {pos}, {n} rows, row {i}: cos {cos}");
        }
    }

    // 5. Sampled replies repeat.
    let scfg = SampleCfg { temp: 0.65, top_p: 0.9, top_k: 32, min_p: 0.0, presence_penalty: 0.0 };
    eng.reset_state(&gpu)?;
    let mut s1 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 14, 7, Some((&scfg, 777)), None, &[], &mut |t| {
        s1.push(t);
        true
    })?;
    eng.reset_state(&gpu)?;
    let mut s2 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 14, 7, Some((&scfg, 777)), None, &[], &mut |t| {
        s2.push(t);
        true
    })?;
    assert_eq!(s1.len(), 14);
    assert_eq!(s1, s2, "sampled T>0 DFlash2 must be deterministic");

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn qwen4_phase3_hybrid_tree_verify_noncontig_commit_and_async_ple_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use model::qwen4_dflash2_gpu::{discover_qwen4_dflash2, Df2DraftTree};

    let gpu = match Gpu::new() {
        Ok(g) if g.coopmat.supported => g,
        _ => return Ok(()),
    };

    let tmp = std::env::temp_dir().join(format!("lunatic_qwen4_phase3_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    let gguf_path = build_q4km_with_output(&tmp, true)?;
    let df2_base = build_toy_dflash2_gguf(&tmp)?;
    // Verify `discover_qwen4_dflash2` prefers `incoai` / `DFlash2` Q8_0 over older `dflash-` Q4_K_M!
    let df2_inco = tmp.join("incoai-Qwen4-35B-A3B-DFlash2-Q8_0.gguf");
    std::fs::copy(&df2_base, &df2_inco)?;
    let discovered = discover_qwen4_dflash2(&gguf_path, None).expect("must discover DFlash2 GGUF");
    assert_eq!(
        discovered.file_name().and_then(|s| s.to_str()),
        Some("incoai-Qwen4-35B-A3B-DFlash2-Q8_0.gguf"),
        "discover_qwen4_dflash2 must prefer incoai DFlash2 checkpoint"
    );
    let _ = std::fs::remove_file(&df2_inco);

    let qsc_path = tmp.join("Qwen4-Phase3-Q4_K_M.qsc");
    let g = Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&g)?;

    let mut eng_tree = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 1024, 8, None, true, None)?;
    let mut eng_lin8 = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 1024, 8, None, false, None)?;
    let mut eng_ref = Qwen4Gpu::new_with_draft(&g, &cfg, &sc, &gpu, 1024, 8, None, false, None)?;
    assert!(eng_tree.dflash2.is_some());

    // Test multi-branch 8-node tree verification & non-contiguous `[0, 2, 5, 7]` path commit
    // at BOTH short context (`pos0 = 2`, crossing a 4-token `idx_pool` block at `pos = 3`) AND
    // sparse context (`pos0 = 21`, past `short_limit = 16` where `IDX_SCORE + IDX_TOPK + do_tail` run!).
    for &prefix_len in &[2usize, 21usize] {
        eng_tree.reset_state(&gpu)?;
        eng_lin8.reset_state(&gpu)?;
        eng_ref.reset_state(&gpu)?;
        for i in 0..prefix_len {
            let tok = ((i * 19 + 7) % 110 + 2) as u32;
            let (p_t, _) = eng_tree.step(&gpu, tok, i as u32)?;
            if let Some(ref df2) = eng_tree.dflash2 {
                df2.commit_staged_taps(&gpu, 1, i as u32)?;
            }
            let (p_l, _) = eng_lin8.step(&gpu, tok, i as u32)?;
            let (p_r, _) = eng_ref.step(&gpu, tok, i as u32)?;
            assert_eq!(p_t, p_r, "prefix step {i} mismatch");
            assert_eq!(p_l, p_r, "lin8 prefix step {i} mismatch");
        }

        // Construct an 8-node multi-fork tree:
        //   0 (root=31)
        //   ├── 1 (41) ── 3 (59) ── 4 (26)   [branch A: distraction]
        //   └── 2 (53) ──┬─ 5 (58) ── 7 (97) [branch B1: winning non-contiguous path [0, 2, 5, 7]!]
        //                └─ 6 (93)           [branch B2: sibling distraction at depth 2]
        let tokens = vec![31u32, 41, 53, 59, 26, 58, 93, 97];
        let parents = vec![0u8, 0, 0, 1, 3, 2, 2, 5];
        let depths = vec![0u8, 1, 1, 2, 3, 2, 2, 3];
        let mut anc_masks = vec![0u16; 8];
        anc_masks[0] = 1;
        for m in 1..8 {
            anc_masks[m] = anc_masks[parents[m] as usize] | (1u16 << m);
        }
        let tree = Df2DraftTree {
            tokens: tokens.clone(),
            parents,
            depths,
            anc_masks,
            cum_probs: vec![1.0, 0.7, 0.6, 0.5, 0.4, 0.45, 0.3, 0.35],
            raw_probs: vec![1.0, 0.7, 0.6, 0.5, 0.4, 0.45, 0.3, 0.35],
            is_linear: false,
            raw_pred_acc: 3.3,
            ..Default::default()
        };

        let pos0 = prefix_len as u32;
        let (tree_preds, _) = eng_tree.step_verify_tree(&gpu, &tree, pos0, None)?;
        assert_eq!(tree_preds.len(), 8);

        // Advance `eng_lin8` via an `M = 8` linear verify of `[31, 53, 58, 97, 97, 97, 97, 97]` + `commit_state(4)`
        // (same `M = 8` `qwen4_mm` `simdgroup_half8x8` tile precision!) and `eng_ref` sequentially at `M = 1`.
        let win_slots = [0u8, 2, 5, 7];
        let win_toks = [31u32, 53, 58, 97];
        let lin8_in = [31u32, 53, 58, 97, 97, 97, 97, 97];
        let (lin8_preds, _) = eng_lin8.step_verify_slice(&gpu, &lin8_in, pos0, None)?;
        eng_lin8.commit_linear_tokens(&gpu, &win_toks, pos0)?;

        let mut ref_preds = Vec::with_capacity(4);
        for (d, &wt) in win_toks.iter().enumerate() {
            let (pr, _) = eng_ref.step(&gpu, wt, pos0 + d as u32)?;
            ref_preds.push(pr);
        }

        // Every node along `[0, 2, 5, 7]` in the 8-node tree verify pass MUST match both M=8 linear and M=1!
        for (d, &sl) in win_slots.iter().enumerate() {
            assert_eq!(
                tree_preds[sl as usize],
                lin8_preds[d],
                "tree node slot {sl} (depth {d}, prefix_len={prefix_len}) pred {} != linear M=8 pred {}",
                tree_preds[sl as usize],
                lin8_preds[d]
            );
            assert_eq!(
                tree_preds[sl as usize],
                ref_preds[d],
                "tree node slot {sl} (depth {d}, prefix_len={prefix_len}) pred {} != sequential M=1 pred {}",
                tree_preds[sl as usize],
                ref_preds[d]
            );
        }

        // Commit `[0, 2, 5, 7]` on `eng_tree` and verify follow-up M=1 full logits match `eng_lin8` (< 1e-4, proving
        // zero cross-branch leakage across MoE/GDN/PLE/QSA compaction) AND match `eng_ref` M=1 argmax + cosine > 0.999!
        eng_tree.commit_tree_path(&gpu, &win_toks, &win_slots, pos0)?;
        let follow_pos = pos0 + 4;
        for step_after in 0..3u32 {
            let ftok = 15 + step_after * 7;
            let (at, lt, _) = eng_tree.step_logits(&gpu, ftok, follow_pos + step_after)?;
            let (al, ll, _) = eng_lin8.step_logits(&gpu, ftok, follow_pos + step_after)?;
            let (ar, lr, _) = eng_ref.step_logits(&gpu, ftok, follow_pos + step_after)?;
            assert_eq!(at, al, "post-tree-commit argmax != lin8 at prefix_len={prefix_len} step={step_after}");
            assert_eq!(at, ar, "post-tree-commit argmax != M=1 at prefix_len={prefix_len} step={step_after}");
            let diff_lin8 = lt
                .iter()
                .zip(ll.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_lin8 < 5e-4,
                "post-tree-commit logits drifted vs linear M=8 (prefix_len={prefix_len}, step={step_after}): diff_lin8={diff_lin8}"
            );
            let cos_m1 = cosine(&lt, &lr);
            assert!(
                cos_m1 > 0.999,
                "post-tree-commit cosine vs M=1 too low (prefix_len={prefix_len}, step={step_after}): cos={cos_m1}"
            );
        }
    }

    // End-to-end hybrid `DFlash-2 + ShadowBurst` tree generation + Layer-0 async PLE overlap vs plain M=1
    let prompt: Vec<u32> = (0..12).map(|i| ((i * 13 + 9) % 115 + 2) as u32).collect();
    eng_ref.reset_state(&gpu)?;
    let mut plain_out = Vec::new();
    eng_ref.generate_stream(&gpu, &prompt, 20, None, &mut |t| {
        plain_out.push(t);
        true
    })?;
    assert_eq!(plain_out.len(), 20);

    // Feed a partial-overlap `prediction` so `ShadowBurst` injects n-gram branches into `propose_tree`!
    let mut pred_hint = plain_out[..8].to_vec();
    pred_hint.extend_from_slice(&[77, 88, 99]);
    pred_hint.extend_from_slice(&plain_out[11..]);
    {
        let _env = EnvRestore::set(&[("LUNATIC_DFLASH_ALWAYS", Some("1")), ("LUNATIC_VERIFY_ROWS", Some("all"))]);
        eng_tree.reset_state(&gpu)?;
        let mut tree_out = Vec::new();
        let st = eng_tree.generate_stream_spec(
            &gpu,
            Some(&sc),
            &prompt,
            20,
            7,
            None,
            Some(&pred_hint),
            &[],
            &mut |t| {
                tree_out.push(t);
                true
            },
        )?;
        assert!(st.rounds > 0 && st.drafted >= 7);
        assert_eq!(tree_out, plain_out, "hybrid DFlash2+ShadowBurst tree + async PLE diverged from plain M=1");
    }

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Shape knobs that differ between Qwen4-35B-A3B and Qwen3.8-Flash-Next.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
struct FlashNextShape {
    e: usize,
    lr: usize,
    nk: usize,
    nv: usize,
    nh: usize,
    n_exp: usize,
    top_k: usize,
    n_ff: usize,
    n_ff_sh: usize,
    /// Store expert `x` in slot `(x + rot_exp) % n_exp`. Must not change the output.
    rot_exp: usize,
}

/// Tiny `qwen4exp` GGUF with Flash-Next's split tensors (`split = true`) or the same weights pre-fused.
#[cfg(target_os = "macos")]
fn build_flash_next_toy(path: &Path, s: FlashNextShape, split: bool) -> Result<()> {
    const VOCAB: usize = 256;
    const HC: usize = 4;
    const DS: usize = 128;
    let hc_dim = HC * s.e;
    let val_dim = s.nv * DS;
    let conv_dim = 2 * s.nk * DS + val_dim;
    let (nkv, hd, idx_h, idx_hd) = (2usize, 256usize, 4usize, 128usize);
    let ple_hd = 64usize;
    let ple_vocabs = [37u64, 41, 43, 47, 53, 59, 61, 67];
    let ple_offs: Vec<u64> = ple_vocabs.iter().scan(0, |a, &v| { let o = *a; *a += v; Some(o) }).collect();
    let ple_rows: u64 = ple_vocabs.iter().sum();
    let ple_emb = ple_vocabs.len() * ple_hd;

    // Zero-mean `Q8_0` rows scaled by `1 / sqrt(k)` so activations stay O(1).
    fn q8(seed: &mut u64, name: String, dims: Vec<u64>) -> TensorDef {
        *seed += 1;
        let k = dims[0] as usize;
        let nb = dims.iter().product::<u64>() as usize / 32;
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let d = f16::from_f32(0.008 / (k as f32).sqrt()).to_le_bytes();
        let mut bytes = Vec::with_capacity(nb * 34);
        for _ in 0..nb {
            bytes.extend_from_slice(&d);
            for _ in 0..4 {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        TensorDef { name, dims, ty: 8, bytes }
    }
    fn f32t(seed: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32) -> TensorDef {
        *seed += 1;
        let n = dims.iter().product::<u64>() as usize;
        let v: Vec<f32> = gen_f32(n, *seed, scale).into_iter().map(|v| v + bias).collect();
        TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&v).to_vec() }
    }
    // Emit `[a; b]` either as two tensors or as one fused tensor holding the same rows.
    let pair = |out: &mut Vec<TensorDef>, fused: String, a: TensorDef, b: TensorDef| {
        if split {
            out.push(a);
            out.push(b);
        } else {
            assert_eq!(a.ty, b.ty);
            let dims = vec![a.dims[0], a.dims[1] + b.dims[1]];
            out.push(TensorDef { name: fused, dims, ty: a.ty, bytes: [a.bytes, b.bytes].concat() });
        }
    };

    let is_recr = [true, true, false];
    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv { ($f:ident, $k:expr, $v:expr) => {{ $f(&mut kv, $k, $v); n_kv += 1; }}; }
    kv!(put_kv_str, "general.architecture", "qwen4exp");
    for (k, v) in [
        ("block_count", is_recr.len()),
        ("embedding_length", s.e),
        ("expert_feed_forward_length", s.n_ff),
        ("expert_shared_feed_forward_length", s.n_ff_sh),
        ("expert_count", s.n_exp),
        ("expert_used_count", s.top_k),
        ("attention.head_count", s.nh),
        ("attention.head_count_kv", nkv),
        ("attention.key_length", hd),
        ("attention.value_length", hd),
        ("rope.dimension_count", 64),
        ("ssm.inner_size", val_dim),
        ("ssm.state_size", DS),
        ("ssm.conv_kernel", 4),
        ("ssm.group_count", s.nk),
        ("ssm.time_step_rank", s.nv),
        ("hyper_connection.count", HC),
        ("hyper_connection.low_rank", s.lr),
        ("attention.indexer.head_count", idx_h),
        ("attention.indexer.key_length", idx_hd),
        ("attention.indexer.top_k", 2048),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 4),
        ("embedding_length_per_layer_input", ple_hd),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 1),
    ] {
        kv!(put_kv_u32, &format!("qwen4exp.{k}"), v as u32);
    }
    kv!(put_kv_f32, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    kv!(put_kv_f32, "qwen4exp.rope.freq_base", 10_000_000.0);
    kv!(put_kv_bool_arr, "qwen4exp.attention.recurrent_layers", &is_recr);
    kv!(put_kv_u32_arr, "qwen4exp.attention.compress_ratios", &[0, 0, 4]);
    kv!(put_kv_u32_arr, "qwen4exp.ple.layers", &[1]);
    kv!(put_kv_u64_arr, "qwen4exp.ple.layer_multipliers", &[17, 31, 53]);
    kv!(put_kv_u64_arr, "qwen4exp.ple.head_offsets", &ple_offs);
    kv!(put_kv_u64_arr, "qwen4exp.ple.head_vocab_sizes", &ple_vocabs);

    let mut seed = 3800u64;
    let sd = &mut seed;
    let d2 = |a: usize, b: usize| vec![a as u64, b as u64];
    let mut t = vec![
        q8(sd, "token_embd.weight".into(), d2(s.e, VOCAB)),
        f32t(sd, "output_hc_norm.weight".into(), vec![hc_dim as u64], 0.1, 1.0),
        q8(sd, "output_hc_down.weight".into(), d2(hc_dim, s.lr)),
        q8(sd, "output_hc_up.weight".into(), d2(s.lr, hc_dim)),
        q8(sd, "output.weight".into(), d2(s.e, VOCAB)),
        q8(sd, "per_layer_token_embd.weight".into(), vec![ple_hd as u64, ple_rows]),
    ];
    for (il, &recr) in is_recr.iter().enumerate() {
        let p = |n: &str| format!("blk.{il}.{n}.weight");
        if il == 1 {
            t.push(q8(sd, p("ple_key"), d2(ple_emb, hc_dim)));
            t.push(q8(sd, p("ple_value"), d2(ple_emb, s.e)));
            for n in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                t.push(f32t(sd, p(n), vec![hc_dim as u64], 0.1, 1.0));
            }
            t.push(f32t(sd, p("ple_conv1d"), d2(4, hc_dim), 0.05, 0.0));
        }
        for part in ["attn", "ffn"] {
            t.push(f32t(sd, p(&format!("hc_{part}_norm")), vec![hc_dim as u64], 0.1, 1.0));
            let down = q8(sd, p(&format!("hc_{part}_down")), d2(hc_dim, s.lr));
            let mut inject = q8(sd, p(&format!("hc_{part}_inject")), d2(hc_dim, HC));
            // Flash-Next trunks ship F32 `inject` rows beside a `Q8_0` `down`; its MTP block ships both as `Q8_0`.
            if split && part == "attn" {
                let mut v = vec![0f32; hc_dim * HC];
                quant::dequant_row(quant::Canonical::Q8, &inject.bytes, &mut v);
                inject.ty = 0;
                inject.bytes = bytemuck::cast_slice(&v).to_vec();
            }
            pair(&mut t, p(&format!("hc_{part}_down_inject")), down, inject);
            t.push(q8(sd, p(&format!("hc_{part}_up")), d2(s.lr, hc_dim)));
        }
        if recr {
            let (a, b) = (q8(sd, p("attn_qkv"), d2(s.e, conv_dim)), q8(sd, p("attn_gate"), d2(s.e, val_dim)));
            pair(&mut t, p("attn_qkv_gate"), a, b);
            let (a, b) = (
                f32t(sd, p("ssm_beta"), d2(s.e, s.nv), 0.02, 0.0),
                f32t(sd, p("ssm_alpha"), d2(s.e, s.nv), 0.02, 0.0),
            );
            pair(&mut t, p("ssm_beta_alpha"), a, b);
            t.push(f32t(sd, p("ssm_conv1d"), d2(4, conv_dim), 0.05, 0.0));
            t.push(f32t(sd, format!("blk.{il}.ssm_dt.bias"), vec![s.nv as u64], 0.05, 0.4));
            t.push(f32t(sd, format!("blk.{il}.ssm_a"), vec![s.nv as u64], 0.05, -1.0));
            t.push(f32t(sd, p("ssm_norm"), vec![DS as u64], 0.1, 1.0));
            t.push(q8(sd, p("ssm_out"), d2(val_dim, s.e)));
        } else {
            t.push(q8(sd, p("attn_q"), d2(s.e, s.nh * 2 * hd)));
            t.push(q8(sd, p("attn_k"), d2(s.e, nkv * hd)));
            t.push(q8(sd, p("attn_v"), d2(s.e, nkv * hd)));
            t.push(q8(sd, p("attn_output"), d2(s.nh * hd, s.e)));
            t.push(q8(sd, p("indexer.q_proj"), d2(s.e, idx_h * idx_hd)));
            t.push(q8(sd, p("indexer.k_proj"), d2(s.e, idx_hd)));
            for (n, w) in [("attn_q_norm", hd), ("attn_k_norm", hd), ("indexer.q_norm", idx_hd), ("indexer.k_norm", idx_hd)] {
                t.push(f32t(sd, p(n), vec![w as u64], 0.1, 1.0));
            }
        }
        let rotated = |mut d: TensorDef| {
            let per_expert = d.bytes.len() / s.n_exp;
            d.bytes.rotate_right(per_expert * s.rot_exp);
            d
        };
        t.push(rotated(f32t(sd, p("ffn_gate_inp"), d2(s.e, s.n_exp), 0.08, 0.0)));
        for (n, a, b) in [("ffn_gate_exps", s.e, s.n_ff), ("ffn_up_exps", s.e, s.n_ff), ("ffn_down_exps", s.n_ff, s.e)] {
            t.push(rotated(q8(sd, p(n), vec![a as u64, b as u64, s.n_exp as u64])));
        }
        t.push(f32t(sd, p("ffn_gate_inp_shexp"), vec![s.e as u64], 0.1, 0.0));
        t.push(q8(sd, p("ffn_gate_shexp"), d2(s.e, s.n_ff_sh)));
        t.push(q8(sd, p("ffn_up_shexp"), d2(s.e, s.n_ff_sh)));
        t.push(q8(sd, p("ffn_down_shexp"), d2(s.n_ff_sh, s.e)));
    }
    write_gguf(path, &kv, n_kv, &t)
}

/// Qwen3.8-Flash-Next on Metal: split `down`/`inject`, `qkv`/`gate`, `beta`/`alpha` tensors, 512 experts, top-10,
/// an expert FFN that is not a multiple of 256, and 12 query heads per KV head.
#[test]
#[cfg(target_os = "macos")]
fn qwen4_flash_next_split_tensors_and_moe_shape_parity() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };
    let base = FlashNextShape { e: 2560, lr: 320, nk: 16, nv: 48, nh: 24, n_exp: 512, top_k: 10, n_ff: 64, n_ff_sh: 640, rot_exp: 0 };
    // The full 512 x 640 expert grid would be several GB, so cover each dimension on its own.
    let cases = [("512 experts", base), ("n_ff 640", FlashNextShape { n_exp: 32, n_ff: 640, ..base })];
    let tmp = std::env::temp_dir().join(format!("lunatic_flash_next_{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let (path, qsc) = (tmp.join("m.gguf"), tmp.join("m.qsc"));
    let load = |s: FlashNextShape, split: bool| -> Result<Qwen4Gpu> {
        build_flash_next_toy(&path, s, split)?;
        let g = Gguf::open(&path)?;
        sidecar::build(&g, &qsc, 16384)?;
        let sc = Sidecar::open(&qsc)?;
        Qwen4Gpu::new(&g, &Qwen4Config::from_gguf(&g)?, &sc, &gpu, 4096, 8, None, false)
    };
    let toks: Vec<u32> = (0..2200).map(|i| ((i * 19 + 7) % 230 + 3) as u32).collect();
    let steps = |eng: &mut Qwen4Gpu, n: usize| -> Result<Vec<Vec<f32>>> {
        eng.reset_state(&gpu)?;
        (0..n).map(|i| Ok(eng.step_logits(&gpu, toks[i], i as u32)?.1)).collect()
    };
    let mut bad = Vec::new();
    for (name, s) in cases {
        let mut check = |what: String, a: &[f32], b: &[f32]| {
            let c = cosine(a, b);
            eprintln!("{name}: {what} cosine {c:.5}");
            if !(c > 0.99) {
                bad.push(format!("{name}: {what} cosine {c:.5}"));
            }
        };
        let mut eng = load(s, true)?;
        let m1 = steps(&mut eng, 64)?;
        for len in [8usize, 33, 64] {
            eng.reset_state(&gpu)?;
            check(format!("prefill {len} vs M=1"), &m1[len - 1], &eng.eval_logits(&gpu, &toks[..len])?.0);
        }
        for m in [2usize, 4, 8] {
            eng.reset_state(&gpu)?;
            let mut lo = Vec::new();
            eng.step_verify_slice(&gpu, &toks[..m], 0, Some(&mut lo))?;
            check(format!("verify M={m} vs M=1"), &m1[m - 1], &lo[(m - 1) * 256..m * 256]);
        }
        // Past 2048 tokens prefill switches to sparse attention: compare it with M=1 steps from a dense prefix.
        eng.reset_state(&gpu)?;
        let long = eng.eval_logits(&gpu, &toks)?.0;
        eng.reset_state(&gpu)?;
        eng.eval_logits(&gpu, &toks[..2040])?;
        let mut last = Vec::new();
        for i in 2040..toks.len() {
            last = eng.step_logits(&gpu, toks[i], i as u32)?.1;
        }
        check("sparse prefill vs M=1".into(), &last, &long);
        drop(eng);

        for (what, s, split) in [
            ("fused tensors", s, false),
            ("reordered experts", FlashNextShape { rot_exp: s.n_exp / 2, ..s }, true),
        ] {
            let got = steps(&mut load(s, split)?, 8)?;
            for (i, (a, b)) in m1.iter().zip(&got).enumerate() {
                check(format!("{what}, token {i}"), a, b);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(bad.is_empty(), "{bad:#?}");
    Ok(())
}

/// `toy_branch_engine` with the toy DFlash2 drafter (a 256-token window) beside it, four history banks and 64-token chunks.
fn toy_drafting_engine(tmp_name: &str) -> Result<Option<(Gpu, std::path::PathBuf, Qwen4Gpu)>> {
    toy_engine_with_drafter(tmp_name, 1.0)
}

fn toy_engine_with_drafter(tmp_name: &str, out_norm: f32) -> Result<Option<(Gpu, std::path::PathBuf, Qwen4Gpu)>> {
    let Some((gpu, tmp, g)) = toy_branch_engine(tmp_name)? else { return Ok(None) };
    if !gpu.coopmat.supported {
        return Ok(None);
    }
    let draft = build_toy_dflash2(&tmp, out_norm)?;
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 1024, 8, None, true, Some(&draft), 4)?;
    assert_eq!(eng.dflash2.as_ref().expect("toy drafter").cfg.sliding_window, 256);
    eng.set_prefill_chunk_cap(Some(64));
    Ok(Some((gpu, tmp, eng)))
}

fn toy_tokens(n: u32, mul: u32, add: u32) -> Vec<u32> {
    (0..n).map(|i| (i * mul + i / 11 + add) % 120).collect()
}

/// Tokens reused, then the drafter's whole context window (its key/value rings) once `prompt` is prefilled.
fn window_after(eng: &mut Qwen4Gpu, gpu: &Gpu, prompt: &[u32]) -> Result<(usize, Vec<u16>)> {
    let hit = eng.restore_prefix_or_reset(gpu, prompt, false)?;
    eng.prefill_fast(gpu, &prompt[hit..], false)?;
    let df2 = eng.dflash2.as_ref().unwrap();
    let rings = gpu.alloc(df2.kv_snapshot_bytes())?;
    let mut items = Vec::new();
    df2.append_save_kv_items(&rings, &mut items);
    gpu.run_items(&items, 1)?;
    let mut out = vec![0u16; rings.size as usize / 2];
    gpu.read_buf(&rings, bytemuck::cast_slice_mut(&mut out))?;
    assert!(out.iter().any(|&bits| bits != 0));
    Ok((hit, out))
}

/// With a drafter, a prompt longer than its window still resumes at the last shared chunk end, and the window it
/// drafts from is a cold prefill's. The drafter only reads the window at the prompt's end, so earlier anchors never saw it.
#[test]
fn qwen4_anchors_before_the_draft_window_are_reused() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, mut eng)) = toy_drafting_engine("lunatic_q4_df2_anchor")? else { return Ok(()) };
    let shared = toy_tokens(600, 7, 1);
    let first = [shared.clone(), toy_tokens(40, 11, 2)].concat();
    let second = [shared.clone(), toy_tokens(40, 23, 5)].concat();

    let (hit, cold) = window_after(&mut eng, &gpu, &second)?;
    assert_eq!(hit, 0);
    eng.reset_state(&gpu)?;
    // Another conversation in between leaves its own rows in the live window.
    for prompt in [first, toy_tokens(700, 29, 6)] {
        assert_eq!(eng.restore_prefix_or_reset(&gpu, &prompt, false)?, 0);
        eng.generate_stream(&gpu, &prompt, 1, None, &mut |_| true)?;
    }
    let (hit, warm) = window_after(&mut eng, &gpu, &second)?;
    assert_eq!(hit, 576, "last 64-token chunk end inside the 600 shared tokens");
    assert!(!eng.last_prefix_report().degraded_spec, "the window [384, 640) is whole");
    assert!(warm == cold, "the draft window after a resume differs from a cold prefill's");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A new conversation behind the same system prompt resumes at the end of it.
#[test]
fn qwen4_pinned_system_prompt_is_reused_with_a_drafter() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, mut eng)) = toy_drafting_engine("lunatic_q4_df2_base")? else { return Ok(()) };
    let base = toy_tokens(590, 13, 3);
    eng.set_prompt_hints(prefix_cache::PromptHints { base_end: Some(base.len()), ..Default::default() });
    let first = [base.clone(), toy_tokens(30, 11, 2)].concat();
    let second = [base.clone(), toy_tokens(50, 23, 5)].concat();

    let (hit, cold) = window_after(&mut eng, &gpu, &second)?;
    assert_eq!(hit, 0);
    eng.reset_state(&gpu)?;
    // Another conversation in between leaves its own rows in the live window.
    for prompt in [first, toy_tokens(700, 29, 6)] {
        assert_eq!(eng.restore_prefix_or_reset(&gpu, &prompt, false)?, 0);
        eng.generate_stream(&gpu, &prompt, 1, None, &mut |_| true)?;
    }
    let (hit, warm) = window_after(&mut eng, &gpu, &second)?;
    assert_eq!(hit, base.len());
    assert!(!eng.last_prefix_report().degraded_spec);
    assert!(warm == cold, "the draft window after a resume differs from a cold prefill's");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A much shorter prompt needs window rows no anchor holds. It resumes all the same and says that drafting is
/// degraded, unless an anchor with a whole window is nearly as deep. The text is plain greedy decoding's.
#[test]
fn qwen4_shortened_prompt_resumes_with_part_of_the_draft_window() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, mut eng)) = toy_drafting_engine("lunatic_q4_df2_short")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let long = toy_tokens(900, 7, 1);
    // (shared tokens, resume point, drafting degraded). The first prompt fed the drafter [644, 900) only.
    for (shared, want_hit, want_degraded) in [(600usize, 576usize, true), (500, 256, false)] {
        // This ending leads every step by at least 1.4 logits, so batched verify's rounding cannot flip a token.
        let prompt = [long[..shared].to_vec(), toy_tokens(30, 53, 2)].concat();
        eng.reset_state(&gpu)?;
        let mut plain = Vec::new();
        eng.generate_stream(&gpu, &prompt, 24, None, &mut |t| {
            plain.push(t);
            true
        })?;
        eng.reset_state(&gpu)?;
        eng.restore_prefix_or_reset(&gpu, &long, false)?;
        eng.generate_stream(&gpu, &long, 1, None, &mut |_| true)?;
        let hit = eng.restore_prefix_or_reset(&gpu, &prompt, false)?;
        assert_eq!(hit, want_hit, "{shared} shared tokens");
        assert_eq!(eng.last_prefix_report().degraded_spec, want_degraded, "{shared} shared tokens");
        let mut drafted = Vec::new();
        let st = eng.generate_stream_spec(&gpu, Some(&sc), &prompt[hit..], 24, 7, None, None, &[], &mut |t| {
            drafted.push(t);
            true
        })?;
        assert!(st.drafted > 0, "nothing was drafted");
        assert_eq!(drafted, plain, "{shared} shared tokens");
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A breakpoint just before the prompt end would run the prompt's short tail as two passes and save next to nothing.
#[test]
fn qwen4_breakpoints_near_the_prompt_end_do_not_split_the_tail() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_near_break")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 1024, 2, None, false, None, 4)?;
    eng.set_prefill_chunk_cap(Some(64));
    let prompt = toy_tokens(600, 7, 1);
    eng.set_prompt_hints(prefix_cache::PromptHints { breakpoints: vec![300, 560], ..Default::default() });
    eng.restore_prefix_or_reset(&gpu, &prompt, false)?;
    eng.generate_stream(&gpu, &prompt, 1, None, &mut |_| true)?;
    // Chunks restart at 300, so the last chunk end before 580 is 556.
    for (shared, want) in [(580usize, 556usize), (310, 300)] {
        let other = [prompt[..shared].to_vec(), toy_tokens(20, 23, 5)].concat();
        assert_eq!(eng.reusable_prefix_len(&other), want, "{shared} shared tokens");
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Runs `f` with `QWEN4_ANCHORS_PER_SLOT=n`. Callers hold `GPU_TEST_LOCK`, as every test that builds an engine does.
fn with_anchors_per_bank<T>(n: usize, f: impl FnOnce() -> T) -> T {
    unsafe { std::env::set_var("QWEN4_ANCHORS_PER_SLOT", n.to_string()) };
    let out = f();
    unsafe { std::env::remove_var("QWEN4_ANCHORS_PER_SLOT") };
    out
}

/// One chat turn: restore, generate four tokens, return the tokens reused.
fn toy_turn(eng: &mut Qwen4Gpu, gpu: &Gpu, prompt: &[u32]) -> Result<usize> {
    let hit = eng.restore_prefix_or_reset(gpu, prompt, false)?;
    eng.generate_stream(gpu, &prompt[hit..], 4, None, &mut |_| true)?;
    Ok(hit)
}

/// Chats waiting for their next turn keep the prompt end it resumes from, even when every anchor is in use and the
/// clients serialize replies anew, so that no turn-end anchor ever matches.
#[test]
fn qwen4_waiting_chats_keep_their_latest_prompt_end() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_waiting")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    // Six banks and two anchors for each: a prompt end and a turn end, with none to spare for chunk ends.
    let mut eng = with_anchors_per_bank(2, || -> Result<_> {
        let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 512, 2, None, false, None, 1)?;
        eng.enable_auto_history_banks(&gpu, 6)?;
        Ok(eng)
    })?;
    eng.set_prefill_chunk_cap(Some(64));
    let mut chats: Vec<Vec<u32>> = (0..6u32).map(|c| toy_tokens(150, 7 + 2 * c, c)).collect();
    for round in 0..4u32 {
        for (c, chat) in chats.iter_mut().enumerate() {
            let hit = toy_turn(&mut eng, &gpu, chat)?;
            // This round's prompt is the last one's plus 20 tokens the model did not write.
            let last_prompt = if round == 0 { 0 } else { chat.len() - 20 };
            assert_eq!(hit, last_prompt, "chat {c}, round {round}");
            chat.extend(toy_tokens(20, 31, 40 + c as u32 + round));
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A long tool loop keeps the anchor where it began. The reasoning a client resends inside the loop is dropped at the
/// next user message, and the prompt then leaves the cached one right there.
#[test]
fn qwen4_tool_loop_keeps_the_anchor_where_it_began() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_tool_loop")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    // Two banks and four anchors in all.
    let mut eng = with_anchors_per_bank(2, || {
        Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 1024, 2, None, false, None, 2)
    })?;
    eng.set_prefill_chunk_cap(Some(256));
    let other = toy_tokens(200, 19, 8);
    toy_turn(&mut eng, &gpu, &other)?;
    // 244 tokens past the last chunk end; each step adds 18.
    let start = toy_tokens(500, 7, 1);
    let mut chat = start.clone();
    for step in 0..25u32 {
        let hit = toy_turn(&mut eng, &gpu, &chat)?;
        assert!(step == 0 || hit == chat.len() - 18, "step {step} resumed at {hit} of {}", chat.len());
        chat.extend(toy_tokens(18, 23, step));
    }
    let dropped = [start.clone(), toy_tokens(60, 41, 3)].concat();
    assert_eq!(eng.reusable_prefix_len(&dropped), start.len());
    // The other chat waited all along.
    assert_eq!(eng.reusable_prefix_len(&[other.clone(), vec![5; 20]].concat()), other.len());
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Chats that share a long opening and then ask different things: the second one shows where they part, and from the
/// third on they resume right there, also after other work has filled every anchor.
#[test]
fn qwen4_third_chat_resumes_where_earlier_ones_parted() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_parted")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 8192, 2, None, false, None, 1)?;
    // Four banks and eight anchors in all.
    let mut eng = with_anchors_per_bank(2, || {
        Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 8192, 2, None, false, None, 4)
    })?;
    eng.set_prefill_chunk_cap(Some(2048));
    oracle.set_prefill_chunk_cap(Some(2048));
    let opening = toy_tokens(3500, 7, 1);
    let ask = |n: u32, mul: u32, add: u32| [opening.clone(), toy_tokens(n, mul, add)].concat();
    let run = |eng: &mut Qwen4Gpu, prompt: &[u32]| -> Result<(usize, Vec<u32>)> {
        let hit = eng.restore_prefix_or_reset(&gpu, prompt, false)?;
        let mut out = Vec::new();
        eng.generate_stream(&gpu, &prompt[hit..], 12, None, &mut |t| {
            out.push(t);
            true
        })?;
        Ok((hit, out))
    };
    assert_eq!(run(&mut eng, &ask(100, 11, 2))?.0, 0);
    assert_eq!(run(&mut eng, &ask(200, 23, 5))?.0, 2048, "only the chunk end is saved so far");
    // Two unrelated prompts of three chunks each want more anchors than are left.
    for c in 0..2 {
        assert_eq!(run(&mut eng, &toy_tokens(6500, 29 + 2 * c, 6))?.0, 0);
    }
    for (chat, (n, mul, add)) in [(300, 41, 3), (150, 53, 2)].into_iter().enumerate() {
        let prompt = ask(n, mul, add);
        let (hit, text) = run(&mut eng, &prompt)?;
        assert_eq!(hit, opening.len(), "chat {}", chat + 3);
        oracle.reset_state(&gpu)?;
        assert_eq!(text, run(&mut oracle, &prompt)?.1, "chat {} differs from a cold run", chat + 3);
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A long prompt also saves its state 32 tokens before the end, for a prompt that differs only in its last words. That
/// anchor takes a free slot or none.
#[test]
fn qwen4_long_prompts_save_a_spare_anchor_before_their_end() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_spare")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let long = toy_tokens(9000, 7, 1);
    let changed_end = |p: &[u32]| [p[..p.len() - 11].to_vec(), vec![5; 20]].concat();
    for (per_bank, want) in [(4usize, 8968usize), (2, 8192)] {
        // Two banks. The prompt has four chunk ends, its own end and the spare to save.
        let mut eng = with_anchors_per_bank(per_bank, || {
            Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 16384, 2, None, false, None, 2)
        })?;
        eng.set_prefill_chunk_cap(Some(2048));
        toy_turn(&mut eng, &gpu, &long)?;
        assert_eq!(eng.reusable_prefix_len(&changed_end(&long)), want, "{per_bank} anchors per bank");
        if per_bank == 4 {
            // Below 8,192 uncached tokens the extra pass is not worth it.
            let short = toy_tokens(8000, 13, 4);
            toy_turn(&mut eng, &gpu, &short)?;
            assert_eq!(eng.reusable_prefix_len(&changed_end(&short)), 6144);
            // A second long prompt when every slot is occupied still saves its spare anchor
            // by evicting stale rank-0 chunk ends, and keeps it through a follow-up turn.
            let long2 = toy_tokens(9000, 17, 3);
            toy_turn(&mut eng, &gpu, &long2)?;
            let followup2 = [long2.clone(), toy_tokens(40, 29, 2)].concat();
            toy_turn(&mut eng, &gpu, &followup2)?;
            assert_eq!(
                eng.reusable_prefix_len(&changed_end(&long2)),
                8968,
                "second long prompt should keep its spare anchor through a follow-up"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Growing history banks stay under the memory cap by emptying the least recently used ones. If a prompt does not
/// fit even alone, it is answered but not saved.
#[test]
fn qwen4_growing_banks_evict_instead_of_passing_the_memory_cap() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_bank_cap")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    // Rotate four conversations through one live sequence and its compact history banks.
    let _env = EnvRestore::set(&[("QWEN4_FULL_BANKS", None), ("LUNATIC_SINGLE_BANK", None)]);
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 32768, 2, None, false, None, 1)?;
    eng.enable_auto_history_banks(&gpu, 4)?;
    // A request for four auto banks can fall back to two or none. Only four can park.
    assert!(eng.can_park(), "expected four auto banks");
    let initial = eng.history_bank_bytes();
    assert!(initial > 0);
    assert_eq!(initial * 32768, eng.full_bank_bytes() * 512, "auto banks start with 512 rows");
    let allocated = || gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let empty = allocated();
    // A 5,000-token prompt grows its bank to 16,384 rows, half of full context. Leave room for two of those.
    let grown = eng.full_bank_bytes() / 4 / 2;
    let cap = empty + 2 * grown;
    let chats: Vec<Vec<u32>> = (0..4u32).map(|c| toy_tokens(5000, 7 + 2 * c, c)).collect();

    // Try the no-room case before growing any bank. Resetting the cache keeps its capacity.
    eng.set_bank_cap_bytes(Some(empty));
    let mut out = Vec::new();
    eng.generate_stream(&gpu, &chats[0], 4, None, &mut |t| {
        out.push(t);
        true
    })?;
    assert_eq!(out.len(), 4);
    assert_eq!(eng.history_bank_bytes(), initial);
    eng.reset_state(&gpu)?;

    eng.set_bank_cap_bytes(Some(cap));
    for (c, chat) in chats.iter().enumerate() {
        assert_eq!(toy_turn(&mut eng, &gpu, chat)?, 0);
        assert!(allocated() <= cap, "chat {c}: {} bytes over the cap", allocated() - cap);
    }
    let next = |c: usize| [chats[c].clone(), vec![5; 20]].concat();
    let kept: Vec<usize> = (0..4).map(|c| eng.reusable_prefix_len(&next(c))).collect();
    assert_eq!(kept, [0, 0, 5000, 5000], "the two latest chats stay");

    assert_eq!(eng.history_bank_bytes(), 2 * grown + initial / 2, "two victims back at their initial size");

    // Restore C after D, then D after C, so both reads must come from a bank.
    let mut warm = Vec::new();
    for c in 2..4 {
        assert_eq!(eng.restore_prefix_or_reset(&gpu, &next(c), false)?, chats[c].len());
        warm.push(eng.step_logits(&gpu, 5, chats[c].len() as u32)?.1);
        assert!(allocated() <= cap);
    }
    // Match the prefill/decode boundary exactly on a cold run.
    for (chat, logits) in chats[2..].iter().zip(warm) {
        eng.reset_state(&gpu)?;
        assert_eq!(eng.eval_logits(&gpu, chat)?.1, 0);
        let (_, cold, _) = eng.step_logits(&gpu, 5, chat.len() as u32)?;
        assert_eq!(logits.len(), cfg.vocab_size as usize);
        assert!(logits.iter().all(|x| x.is_finite()));
        assert!(logits.into_iter().map(f32::to_bits).eq(cold.into_iter().map(f32::to_bits)));
    }
    eprintln!("Qwen4 bank cap: kept {kept:?}, both restored logits matched cold");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// However many long prompts came before, each one in a bank keeps its last chunk end: another question on the same
/// document resumes there. Chunk ends further back share what slots are left.
#[test]
fn qwen4_banks_keep_their_last_chunk_end() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_last_chunk")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = with_anchors_per_bank(4, || {
        Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 8192, 2, None, false, None, 4)
    })?;
    eng.set_prefill_chunk_cap(Some(512));
    // Twelve chunk ends each, for sixteen anchors in all.
    let prompts: Vec<Vec<u32>> = (0..7).map(|c| toy_tokens(6500, 7 + 2 * c, c)).collect();
    for p in &prompts {
        toy_turn(&mut eng, &gpu, p)?;
    }
    let kept: Vec<usize> =
        prompts.iter().map(|p| eng.reusable_prefix_len(&[p[..6400].to_vec(), vec![5; 90]].concat())).collect();
    assert_eq!(kept, [0, 0, 0, 6144, 6144, 6144, 6144], "the four banks hold the last four prompts");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// At T > 0 every emitted token is one draw from the target with one random number. So where every verify width computes
/// what M=1 does, drafting may not change one bit of a seeded reply, wherever it stops, nor of the state it leaves.
#[test]
#[cfg(target_os = "macos")] // `QWEN4_EXACT_VERIFY` and safe math are Metal's
fn qwen4_sampled_tree_drafts_repeat_plain_sampling_and_its_state() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use model::sample::SampleCfg;
    let exact = EnvRestore::set(&[("QWEN4_EXACT_VERIFY", Some("1")), ("LUNATIC_MTL_MATH", Some("safe"))]);
    let Some((gpu, tmp, mut eng)) = toy_engine_with_drafter("lunatic_qwen4_sampled_tree", 1e-3)? else { return Ok(()) };
    drop(exact);
    // Exact seeded-reply identity with plain sampling is the `--spec-reject off` (`LUNATIC_SPEC_REJECT=0`) mode.
    eng.set_spec_reject(false);
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let prompt = toy_tokens(24, 13, 5);
    let mut accepted = 0;
    for always in [true, false] {
        let on = always.then_some("1");
        let _env = EnvRestore::set(&[("LUNATIC_DFLASH_ALWAYS", on), ("LUNATIC_VERIFY_ROWS", always.then_some("all"))]);
        for seed in 1..=60u64 {
            // Few candidates, so that drafts are often right, and a different end on every seed.
            let cfg = SampleCfg { temp: 0.7, top_k: 3, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
            let max_new = 6 + (seed % 17) as usize;
            let quit_at = if seed % 3 == 0 { max_new / 2 } else { usize::MAX };
            // The reply, then the logits after two more tokens, which show the state the reply left.
            let mut reply = |hint: Option<&[u32]>| -> Result<(Vec<u32>, Vec<f32>, usize)> {
                eng.reset_state(&gpu)?;
                let mut out = Vec::new();
                let mut sink = |t: u32| {
                    out.push(t);
                    out.len() != quit_at
                };
                let mut hits = 0;
                match hint {
                    None => drop(eng.generate_stream(&gpu, &prompt, max_new, Some((&cfg, seed)), &mut sink)?),
                    Some(h) => {
                        let sample = Some((&cfg, seed));
                        let views = [h.to_vec()];
                        hits = eng.generate_stream_spec(&gpu, Some(&sc), &prompt, max_new, 7, sample, None, &views, &mut sink)?.accepted;
                    }
                }
                let pos = (prompt.len() + out.len() - 1) as u32;
                eng.step(&gpu, *out.last().unwrap(), pos)?;
                let (_, logits, _) = eng.step_logits(&gpu, 17, pos + 1)?;
                Ok((out, logits, hits))
            };
            let (plain, plain_logits, _) = reply(None)?;
            // Text that is right in places gives the trees a branch beside the drafter's.
            let mut hint = [&prompt[20..], &plain[..]].concat();
            hint.iter_mut().skip(9).step_by(5).for_each(|t| *t = (*t + 1) % 120);
            let (spec, spec_logits, hits) = reply(Some(&hint))?;
            accepted += hits;
            assert_eq!(spec, plain, "seed {seed}, all rows {always}: drafting changed the reply");
            assert!(spec_logits == plain_logits, "seed {seed}, all rows {always}: drafting left another state behind");
        }
    }
    assert!(accepted > 200, "too few accepted drafts to mean anything: {accepted}");
    std::fs::remove_dir_all(tmp)?;
    Ok(())
}

/// Default `spec_reject == true` exact multi-child tree rejection sampling on Metal:
/// - enabled by default,
/// - deterministic for a fixed seed,
/// - accepts stochastic DFlash-2 drafts at `T > 0`,
/// - leaves the exact same GPU state / next-token logits as plain decoding fed the emitted sequence.
#[test]
#[cfg(target_os = "macos")]
fn qwen4_spec_reject_default_on_is_deterministic_and_preserves_state() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use model::sample::SampleCfg;
    let exact = EnvRestore::set(&[
        ("QWEN4_EXACT_VERIFY", Some("1")),
        ("LUNATIC_MTL_MATH", Some("safe")),
        ("LUNATIC_SPEC_REJECT", None),
    ]);
    let Some((gpu, tmp, mut eng)) = toy_engine_with_drafter("lunatic_qwen4_spec_reject_on", 1e-3)? else { return Ok(()) };
    drop(exact);
    assert!(eng.spec_reject(), "spec_reject must be ON by default");
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let prompt = toy_tokens(24, 13, 5);
    // `top_k = 64` over the 128-token toy vocab ensures non-trivial overlap between the untrained toy drafter's
    // top-16 proposals and the toy target's support so pure stochastic rejection genuinely accepts drafts.
    let cfg = SampleCfg { temp: 1.0, top_k: 64, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
    let _env = EnvRestore::set(&[("LUNATIC_DFLASH_ALWAYS", Some("1")), ("LUNATIC_VERIFY_ROWS", Some("all"))]);

    let mut total_acc = 0usize;
    for seed in 1..=16u64 {
        let max_new = 10 + (seed % 9) as usize;
        eng.reset_state(&gpu)?;
        let mut out_a = Vec::new();
        let st_a = eng.generate_stream_spec(&gpu, Some(&sc), &prompt, max_new, 7, Some((&cfg, seed)), None, &[], &mut |t| {
            out_a.push(t);
            true
        })?;
        let pos = (prompt.len() + out_a.len() - 1) as u32;
        eng.step(&gpu, *out_a.last().unwrap(), pos)?;
        let (_, spec_logits, _) = eng.step_logits(&gpu, 17, pos + 1)?;
        total_acc += st_a.accepted;

        // Repeatability for the same seed.
        eng.reset_state(&gpu)?;
        let mut out_b = Vec::new();
        eng.generate_stream_spec(&gpu, Some(&sc), &prompt, max_new, 7, Some((&cfg, seed)), None, &[], &mut |t| {
            out_b.push(t);
            true
        })?;
        assert_eq!(out_a, out_b, "seed {seed}: spec_reject=true must repeat deterministically");

        // Exact GPU state parity against prefilling `prompt` and stepping the exact emitted tokens plainly.
        eng.reset_state(&gpu)?;
        eng.prefill_fast(&gpu, &prompt, false)?;
        for (i, &t) in out_a.iter().enumerate() {
            eng.step(&gpu, t, (prompt.len() + i) as u32)?;
        }
        let (_, plain_logits, _) = eng.step_logits(&gpu, 17, (prompt.len() + out_a.len()) as u32)?;
        assert!(spec_logits == plain_logits, "seed {seed}: spec_reject=true left a different GPU state");
    }
    eprintln!("qwen4_spec_reject_default_on: accepted {total_acc} stochastic drafts across 16 seeds on Metal");
    assert!(total_acc > 10, "expected stochastic drafts to be accepted (got {total_acc})");
    std::fs::remove_dir_all(tmp)?;
    Ok(())
}

/// Criterion E62 (single-lane): `LUNATIC_DECODE_AHEAD=1` and `LUNATIC_DECODE_AHEAD=0` produce
/// bit-for-bit identical tokens and final GPU state on both greedy and sampled (`T=1.0`, fixed
/// seed, `spec_reject=true`) runs, including stop tokens, prediction bursts, and early sink cancel.
#[test]
#[cfg(target_os = "macos")]
fn qwen4_decode_ahead_single_lane_matches_legacy_greedy_and_sampled_bit_for_bit() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use model::sample::SampleCfg;
    let exact = EnvRestore::set(&[
        ("QWEN4_EXACT_VERIFY", Some("1")),
        ("LUNATIC_MTL_MATH", Some("safe")),
        ("LUNATIC_SPEC_REJECT", None),
        ("LUNATIC_DECODE_AHEAD", Some("1")),
    ]);
    let Some((gpu, tmp, mut eng_da)) = toy_engine_with_drafter("lunatic_qwen4_da_single_a", 1e-3)? else {
        return Ok(());
    };
    let Some((gpu_b, tmp_b, mut eng_ref)) = toy_engine_with_drafter("lunatic_qwen4_da_single_b", 1e-3)? else {
        return Ok(());
    };
    drop(exact);
    assert!(eng_da.decode_ahead_active(), "DecodeAhead must be initialized on eng_da");
    let sc_a = Sidecar::open(&tmp.join("toy.qsc"))?;
    let sc_b = Sidecar::open(&tmp_b.join("toy.qsc"))?;
    let prompt = toy_tokens(28, 17, 5);
    let cfg = SampleCfg { temp: 1.0, top_k: 20, top_p: 0.95, min_p: 0.02, presence_penalty: 0.0 };

    let run_one = |eng: &mut Qwen4Gpu,
                   g: &Gpu,
                   sc: &Sidecar,
                   da_val: &str,
                   sample: Option<(&SampleCfg, u64)>,
                   max_new: usize,
                   quit_at: usize,
                   stops: &[u32],
                   pred: Option<&[u32]>|
     -> Result<(Vec<u32>, Vec<f32>, usize)> {
        let _env = EnvRestore::set(&[
            ("LUNATIC_DECODE_AHEAD", Some(da_val)),
            ("LUNATIC_DFLASH_ALWAYS", Some("1")),
            ("LUNATIC_VERIFY_ROWS", Some("all")),
        ]);
        eng.reset_state(g)?;
        eng.set_stop_tokens(stops);
        let mut out = Vec::new();
        let st = eng.generate_stream_spec(g, Some(sc), &prompt, max_new, 7, sample, pred, &[], &mut |t| {
            out.push(t);
            out.len() < quit_at && !stops.contains(&t)
        })?;
        eng.set_stop_tokens(&[]);
        let pos = (prompt.len() + out.len() - 1) as u32;
        eng.step(g, *out.last().unwrap(), pos)?;
        let (_, lg, _) = eng.step_logits(g, 19, pos + 1)?;
        Ok((out, lg, st.accepted))
    };

    // 1. Greedy (plain, with prediction hint, with stop token, and with custom early sink stop).
    let (g_da, g_lg_da, g_acc) = run_one(&mut eng_da, &gpu, &sc_a, "1", None, 24, usize::MAX, &[], None)?;
    let (g_ref, g_lg_ref, _) = run_one(&mut eng_ref, &gpu_b, &sc_b, "0", None, 24, usize::MAX, &[], None)?;
    assert_eq!(g_da, g_ref, "single-lane greedy DA=1 vs DA=0 reply mismatch");
    assert_eq!(g_lg_da, g_lg_ref, "single-lane greedy DA=1 vs DA=0 state mismatch");

    let stop_tok = g_ref[7];
    let (gs_da, gs_lg_da, _) = run_one(&mut eng_da, &gpu, &sc_a, "1", None, 24, usize::MAX, &[stop_tok], Some(&g_ref))?;
    let (gs_ref, gs_lg_ref, _) = run_one(&mut eng_ref, &gpu_b, &sc_b, "0", None, 24, usize::MAX, &[stop_tok], Some(&g_ref))?;
    assert_eq!(gs_da, gs_ref, "single-lane greedy stop+prediction DA=1 vs DA=0 mismatch");
    assert_eq!(gs_lg_da, gs_lg_ref, "single-lane greedy stop+prediction state mismatch");

    let (ge_da, ge_lg_da, _) = run_one(&mut eng_da, &gpu, &sc_a, "1", None, 24, 5, &[], Some(&g_ref))?;
    let (ge_ref, ge_lg_ref, _) = run_one(&mut eng_ref, &gpu_b, &sc_b, "0", None, 24, 5, &[], Some(&g_ref))?;
    assert_eq!(ge_da, ge_ref, "single-lane greedy early-sink DA=1 vs DA=0 mismatch");
    assert_eq!(ge_lg_da, ge_lg_ref, "single-lane greedy early-sink state mismatch");

    // 2. Sampled `T=1.0, top_k=20, top_p=0.95, min_p=0.02` across 6 fixed seeds.
    let mut sampled_acc = 0usize;
    for seed in 1..=6u64 {
        let max_new = 14 + (seed as usize % 7);
        let (s_da, s_lg_da, acc) = run_one(&mut eng_da, &gpu, &sc_a, "1", Some((&cfg, seed)), max_new, usize::MAX, &[], None)?;
        let (s_ref, s_lg_ref, _) = run_one(&mut eng_ref, &gpu_b, &sc_b, "0", Some((&cfg, seed)), max_new, usize::MAX, &[], None)?;
        assert_eq!(s_da, s_ref, "single-lane T=1.0 seed={seed} DA=1 vs DA=0 reply mismatch");
        assert_eq!(s_lg_da, s_lg_ref, "single-lane T=1.0 seed={seed} DA=1 vs DA=0 state mismatch");
        sampled_acc += acc;
    }
    eprintln!("qwen4_decode_ahead_single_lane: greedy_acc={g_acc}, sampled_acc={sampled_acc}");
    std::fs::remove_dir_all(tmp)?;
    std::fs::remove_dir_all(tmp_b)?;
    Ok(())
}

/// Generation that runs into the context end commits the last round before its single-token tail. HTTP requests never get
/// there: their budget ends with the context.
#[test]
#[cfg(target_os = "macos")] // `QWEN4_EXACT_VERIFY` and safe math are Metal's
fn qwen4_drafted_reply_at_the_context_end_equals_plain() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use model::sample::SampleCfg;
    let exact = EnvRestore::set(&[("QWEN4_EXACT_VERIFY", Some("1")), ("LUNATIC_MTL_MATH", Some("safe"))]);
    let Some((gpu, tmp, mut eng)) = toy_drafting_engine("lunatic_qwen4_ctx_end")? else { return Ok(()) };
    drop(exact);
    // Exact seeded-reply identity with plain sampling is the `--spec-reject off` (`LUNATIC_SPEC_REJECT=0`) mode.
    eng.set_spec_reject(false);
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = SampleCfg { temp: 0.7, top_k: 3, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let mut bad = Vec::new();
    for sample in [None, Some((&cfg, 7))] {
        for short in 4..24u32 {
            let prompt = toy_tokens(1024 - short, 13, 5);
            let (mut plain, mut spec) = (Vec::new(), Vec::new());
            eng.reset_state(&gpu)?;
            eng.generate_stream(&gpu, &prompt, 64, sample, &mut |t| { plain.push(t); true })?;
            eng.reset_state(&gpu)?;
            let hint = [&prompt[prompt.len() - 4..], &plain[..]].concat();
            eng.generate_stream_spec(&gpu, Some(&sc), &prompt, 64, 7, sample, Some(&hint), &[], &mut |t| { spec.push(t); true })?;
            if plain != spec {
                bad.push((short, sample.is_some(), plain, spec));
            }
        }
    }
    std::fs::remove_dir_all(tmp)?;
    assert!(bad.is_empty(), "{} of 40 replies differ, e.g. {:?}", bad.len(), bad[0]);
    Ok(())
}

/// Small deterministic generator for the cache fuzz test.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

/// The three next-token distributions after `prompt`, the tokens reused, and the drafter's window if it is whole.
fn fuzz_turn(eng: &mut Qwen4Gpu, gpu: &Gpu, prompt: &[u32]) -> Result<(usize, Vec<Vec<f32>>, Vec<u32>, Option<Vec<f32>>)> {
    let hit = eng.restore_prefix_or_reset(gpu, prompt, false)?;
    let whole = !eng.last_prefix_report().degraded_spec;
    let (mut dists, mut toks) = (Vec::new(), Vec::new());
    let mut observe = |_: u32, d: &[f32]| -> Result<()> {
        dists.push(d.to_vec());
        Ok(())
    };
    // Plain steps leave the drafter's ring as the prefill left it.
    eng.generate_stream_observed(gpu, &prompt[hit..], 3, None, Some(&mut observe), &mut |t| {
        toks.push(t);
        true
    })?;
    let ring = if let (true, Some(df2)) = (whole, eng.dflash2.as_ref()) {
        let rings = gpu.alloc(df2.kv_snapshot_bytes())?;
        let mut items = Vec::new();
        df2.append_save_kv_items(&rings, &mut items);
        gpu.run_items(&items, 1)?;
        let mut out = vec![0u16; rings.size as usize / 2];
        gpu.read_buf(&rings, bytemuck::cast_slice_mut(&mut out))?;
        gpu.allocated.fetch_sub(rings.size, std::sync::atomic::Ordering::Relaxed);
        Some(out.iter().map(|&b| f16::from_bits(b).to_f32()).collect())
    } else {
        None
    };
    Ok((hit, dists, toks, ring))
}

/// Random chats, branches, retries, decisions, cancelled prefills and a changing memory cap: whatever the cache holds,
/// a request gets a cold run's distributions bit for bit and, unless the report says drafting is degraded, a cold run's
/// draft window. Every compared prompt, hint and branch point is a multiple of the 64-token chunk, so that a resumed
/// prefill runs the same chunks as a cold one: the toy model's routing flips on other splits.
#[test]
fn qwen4_prefix_cache_fuzz_matches_cold_runs() -> Result<()> {
    const C: usize = 64;
    const CTX: usize = 8192;
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_cache_fuzz")? else { return Ok(()) };
    if !gpu.coopmat.supported {
        return Ok(());
    }
    let draft = build_toy_dflash2_gguf(&tmp)?;
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let (first_seed, seeds, steps) = (env("FUZZ_FIRST", 0), env("FUZZ_SEEDS", 3), env("FUZZ_STEPS", 80));
    let mut oracle = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, CTX as u32, 8, None, true, Some(&draft), 1)?;
    oracle.set_prefill_chunk_cap(Some(C));
    let alloc_now = || gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let (mut all_hits, mut all_whole, mut all_degraded, mut all_split) = (0, 0, 0, 0);
    for seed in first_seed..first_seed + seeds {
        let mut r = Lcg(seed * 7919 + 17);
        let before_engine = alloc_now();
        let (per_bank, slots) = (2 + r.next(3), 1 + r.next(4));
        let mut eng = with_anchors_per_bank(per_bank, || {
            // Every third seed drafts with MTP: a file that is no drafter turns off the search for one.
            let draft = if seed % 3 == 2 { &g.path } else { &draft };
            Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, CTX as u32, 8, None, true, Some(draft), slots)
        })?;
        let mtp = eng.dflash2.is_none();
        eng.set_prefill_chunk_cap(Some(C));
        let empty = alloc_now();
        let bank_full = eng.full_bank_bytes() / slots as u64;
        eng.set_bank_cap_bytes(Some(empty + bank_full / 2));
        let mut chats: Vec<Vec<u32>> = Vec::new();
        for step in 0..steps {
            let tail = |r: &mut Lcg, chunks: usize| {
                let (m, a) = (r.next(119) + 1, r.next(120));
                (0..chunks * C).map(|i| ((i * m + i / 7 + a) % 120) as u32).collect::<Vec<u32>>()
            };
            let op = r.next(12);
            if op == 0 {
                let caps = [None, Some(empty + bank_full), Some(empty + bank_full / 2), Some(empty)];
                eng.set_bank_cap_bytes(caps[r.next(4)]);
                continue;
            }
            let ci = if chats.is_empty() || (op == 1 && chats.len() < 10) {
                let n = [2, 6, 20, 66, 70][r.next(5)] + r.next(4); // 64 chunks fill a fresh bank
                chats.push(tail(&mut r, n));
                chats.len() - 1
            } else if op <= 4 {
                let from = r.next(chats.len());
                let cut = C * (1 + r.next(chats[from].len() / C));
                let n = 1 + r.next(8);
                let b = [chats[from][..cut].to_vec(), tail(&mut r, n)].concat();
                if chats.len() < 10 {
                    chats.push(b);
                    chats.len() - 1
                } else {
                    let k = r.next(10);
                    chats[k] = b;
                    k
                }
            } else {
                r.next(chats.len())
            };
            if chats[ci].len() + 1200 > CTX {
                chats[ci].truncate(30 * C);
            }
            let prompt = chats[ci].clone();
            let chunks = prompt.len() / C;
            let mut hints = prefix_cache::PromptHints::default();
            if r.next(3) == 0 {
                hints.base_end = Some(C * r.next(chunks));
            }
            if r.next(3) == 0 {
                hints.breakpoints = vec![C * r.next(chunks)];
            }
            eng.set_prompt_hints(hints);
            let what = format!("seed {seed} step {step} op {op} len {}", prompt.len());
            match op {
                // Decisions on part of a chat: no chat loses anything, and the logits are cold ones.
                5 => {
                    let reuse = |eng: &Qwen4Gpu| -> Vec<usize> {
                        chats.iter().map(|c| eng.reusable_prefix_len(&[&c[..], &[5; 20]].concat())).collect()
                    };
                    // An unrelated decision first, in half the cases, drops what only the live cache still held for earlier
                    // decisions: such one-off anchors last until the next cold request.
                    let settled = slots > 1 && r.next(2) == 0;
                    if settled {
                        eng.prime_prefix_ephemeral(&gpu, &tail(&mut r, 1))?;
                    }
                    let before = reuse(&eng);
                    let cut = C * (1 + r.next(chunks));
                    let sfx: Vec<Vec<u32>> = (0..3).map(|k| tail(&mut r, 1)[..3 + 9 * k].to_vec()).collect();
                    let refs: Vec<&[u32]> = sfx.iter().map(|s| &s[..]).collect();
                    eng.prime_prefix_ephemeral(&gpu, &prompt[..cut])?;
                    let (got, _) = eng.eval_logits_batch(&gpu, &prompt[..cut], &refs)?;
                    oracle.reset_state(&gpu)?;
                    oracle.prime_prefix_ephemeral(&gpu, &prompt[..cut])?;
                    let (want, _) = oracle.eval_logits_batch(&gpu, &prompt[..cut], &refs)?;
                    assert!(got == want, "{what}: decision logits differ from a cold run's");
                    if settled {
                        for (c, (b, a)) in before.iter().zip(reuse(&eng)).enumerate() {
                            assert!(a >= *b, "{what}: a decision shortened chat {c} from {b} to {a}");
                        }
                    }
                }
                // A client that leaves during prefill or decode.
                6 => {
                    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    eng.set_cancel_flag(Some(flag.clone()));
                    let (f, us) = (flag.clone(), r.next(30_000) as u64);
                    let t = std::thread::spawn(move || {
                        std::thread::sleep(std::time::Duration::from_micros(us));
                        f.store(true, std::sync::atomic::Ordering::Release);
                    });
                    let hit = eng.restore_prefix_or_reset(&gpu, &prompt, mtp)?;
                    let _ = eng.generate_stream_spec(&gpu, Some(&sc), &prompt[hit..], 8, 7, None, None, &[], &mut |_| {
                        !flag.load(std::sync::atomic::Ordering::Acquire)
                    });
                    t.join().unwrap();
                    eng.set_cancel_flag(None);
                }
                // A drafted turn, and perhaps the next one after it, which resumes at the turn end. Not compared.
                7 | 8 => {
                    let mut text = prompt.clone();
                    for _ in 0..op - 6 {
                        let hit = eng.restore_prefix_or_reset(&gpu, &text, mtp)?;
                        let mut out = Vec::new();
                        let n = 1 + r.next(40);
                        eng.generate_stream_spec(&gpu, Some(&sc), &text[hit..], n, 7, None, None, &[], &mut |t| {
                            out.push(t);
                            true
                        })?;
                        text.extend(out);
                        text.extend(&tail(&mut r, 1)[..21]);
                    }
                }
                _ => {
                    let promised = eng.reusable_prefix_len(&prompt);
                    let (hit, got, _, ring) = fuzz_turn(&mut eng, &gpu, &prompt)?;
                    assert_eq!(hit, promised, "{what}");
                    all_split += usize::from(eng.last_prefix_report().best_lcp_tokens >= hit + 1024);
                    oracle.reset_state(&gpu)?;
                    let (_, want, _, cold_ring) = fuzz_turn(&mut oracle, &gpu, &prompt)?;
                    assert!(got == want, "{what}: resumed at {hit}, logits differ from a cold run's");
                    all_hits += usize::from(hit > 0);
                    if let Some(ring) = ring {
                        all_whole += 1;
                        assert!(Some(ring) == cold_ring, "{what}: resumed at {hit}, draft window differs from a cold run's");
                    } else if !mtp {
                        all_degraded += 1;
                    }
                }
            }
            // The next turn of this chat; the client leaves the reply out.
            if op > 4 && r.next(2) == 0 {
                let n = 1 + r.next(6);
                let t = tail(&mut r, n);
                chats[ci].extend(t);
            }
        }
        drop(eng);
        gpu.allocated.store(before_engine, std::sync::atomic::Ordering::Relaxed);
    }
    eprintln!("{all_hits} hits compared, {all_split} after a split, {all_whole} whole draft windows, {all_degraded} degraded");
    assert!(all_hits > 10 && all_whole > 10, "hardly anything was resumed");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A prompt too large to save even alone leaves the other chats' banks as they were.
#[test]
fn qwen4_prompt_too_large_to_save_evicts_nobody() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_too_large")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 32768, 2, None, false, None, 4)?;
    let empty = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    // Room for one bank grown to half of full context. A 14,000-token prompt needs three quarters.
    eng.set_bank_cap_bytes(Some(empty + eng.full_bank_bytes() / 4 / 2));
    let chat = toy_tokens(5000, 7, 1);
    toy_turn(&mut eng, &gpu, &chat)?;
    let next = [chat.clone(), vec![5; 20]].concat();
    assert_eq!(eng.reusable_prefix_len(&next), chat.len());
    let large = toy_tokens(14000, 11, 2);
    assert_eq!(toy_turn(&mut eng, &gpu, &large)?, 0);
    assert_eq!(eng.reusable_prefix_len(&[large, vec![5; 20]].concat()), 0, "it does not fit");
    assert_eq!(eng.reusable_prefix_len(&next), chat.len(), "the chat was dropped for a prompt that was not saved");
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A growing bank gives up its old storage first, so another chat keeps its bank if both fit in the end. What it held
/// comes back from the live cache: later turns see bit for bit what a bank that never had to grow gives them.
#[test]
fn qwen4_bank_growth_that_fits_evicts_nobody() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_grow_fits")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let run = |full_banks: Option<&str>| -> Result<Vec<Vec<f32>>> {
        let _env = EnvRestore::set(&[("QWEN4_FULL_BANKS", full_banks)]);
        let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 32768, 2, None, false, None, 2)?;
        let full = eng.full_bank_bytes() / 2;
        let without_banks = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) - eng.history_bank_bytes();
        // 5,000 tokens take half a full bank, 17,000 seven eighths: both chats fit with a sixteenth to spare.
        eng.set_bank_cap_bytes(full_banks.is_none().then_some(without_banks + full * 23 / 16));
        let changed = |chat: &[u32]| [chat, &[5; 20]].concat();
        let waiting = toy_tokens(5000, 7, 1);
        let mut growing = toy_tokens(5000, 11, 2);
        toy_turn(&mut eng, &gpu, &waiting)?;
        toy_turn(&mut eng, &gpu, &growing)?;
        let before = growing.clone();
        growing.extend(toy_tokens(12000, 23, 5));
        assert_eq!(toy_turn(&mut eng, &gpu, &growing)?, before.len());
        if full_banks.is_none() {
            let held = eng.history_bank_bytes();
            assert!(held > full * 5 / 4 && held < full * 23 / 16, "the bank did not grow as planned");
        }
        // Each of these takes over the live cache and saves nothing, so the next one's rows come from its bank.
        let mut seen = Vec::new();
        for chat in [&waiting, &before, &waiting, &growing] {
            let (logits, hit) = eng.eval_logits(&gpu, &changed(chat))?;
            assert_eq!(hit, chat.len());
            seen.push(logits);
        }
        Ok(seen)
    };
    let (grown, never_grown) = (run(None)?, run(Some("1"))?);
    for (turn, (a, b)) in grown.iter().zip(&never_grown).enumerate() {
        assert!(a == b, "turn {turn}: a grown bank gives other logits than one that never had to grow");
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Anchors leave memory for the banks: with little to share, a prompt longer than a fresh bank is still saved.
#[test]
fn qwen4_anchors_leave_room_for_banks_to_grow() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_anchor_room")? else { return Ok(()) };
    if !cfg!(target_os = "macos") || gpu.total_heap_bytes() <= 24 << 30 {
        return Ok(()); // no cap on the banks there
    }
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let allocated = || gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let engine = || Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 2048, 2, None, false, None, 1);
    let mut roomy = engine()?;
    let loaded = allocated();
    roomy.enable_auto_history_banks(&gpu, 6)?;
    let all = allocated() - loaded;
    let bank = roomy.full_bank_bytes() / 6;

    // Enough for every bank and anchor, but then for no bank to grow.
    let mut eng = engine()?;
    eng.set_bank_cap_bytes(Some(allocated() + all + bank / 4));
    eng.enable_auto_history_banks(&gpu, 6)?;
    let chat = toy_tokens(1500, 7, 1);
    toy_turn(&mut eng, &gpu, &chat)?;
    assert_eq!(eng.reusable_prefix_len(&[chat.clone(), vec![5; 20]].concat()), chat.len());
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// The copy into a grown bank fails after its old storage is gone. The bank ends up empty and small, its anchors match
/// nothing, its memory is not counted any more, and everything else goes on: the reply, the other bank, the next save.
#[cfg(target_os = "macos")]
#[test]
fn qwen4_failed_bank_growth_leaves_an_empty_bank() -> Result<()> {
    // The device reads its working set once, at creation, hence the separate process.
    if std::env::var_os("LUNATIC_GPU_WS_MB").is_none() {
        let out = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "qwen4_failed_bank_growth_leaves_an_empty_bank", "--nocapture"])
            .env("LUNATIC_GPU_WS_MB", "300")
            .output()?;
        let text = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{text}");
        assert!(text.contains("could not be written") || text.contains("skipping"), "no copy failed: {text}");
        return Ok(());
    }
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_grow_fails")? else {
        eprintln!("skipping: no GPU");
        return Ok(());
    };
    if !gpu.has_metal4() {
        eprintln!("skipping: only Metal 4 refuses to run with weights outside the working set");
        return Ok(());
    }
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let engine = || Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 32768, 2, None, false, None, 2);
    let allocated = || gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let reuse = |eng: &Qwen4Gpu, chat: &[u32]| eng.reusable_prefix_len(&[chat, &[5; 20]].concat());
    let run = |eng: &mut Qwen4Gpu, prompt: &[u32]| -> Result<(usize, Vec<u32>)> {
        let hit = eng.restore_prefix_or_reset(&gpu, prompt, false)?;
        let mut out = Vec::new();
        eng.generate_stream(&gpu, &prompt[hit..], 4, None, &mut |t| {
            out.push(t);
            true
        })?;
        Ok((hit, out))
    };
    let other = toy_tokens(5000, 13, 3);
    let short = toy_tokens(5000, 7, 1);
    let long = [short.clone(), toy_tokens(12000, 11, 2)].concat();
    // The reply without any shortage.
    let start = allocated();
    let want = {
        let mut eng = engine()?;
        run(&mut eng, &short)?;
        run(&mut eng, &long)?.1
    };
    gpu.allocated.store(start, std::sync::atomic::Ordering::Relaxed);

    let mut eng = engine()?;
    run(&mut eng, &other)?;
    run(&mut eng, &short)?;
    // Weights stay in the working set up to 64 MiB below its end. Leave 10 MiB of that: the grown bank takes 13.5 more.
    let ballast = gpu.alloc((300 - 64 - 10 << 20) - allocated())?;
    let (before, bank) = (allocated(), eng.history_bank_bytes() / 2);
    let (hit, got) = run(&mut eng, &long)?;
    assert_eq!((hit, got), (short.len(), want));
    assert_eq!((reuse(&eng, &long), reuse(&eng, &short), reuse(&eng, &other)), (0, 0, other.len()));
    assert!(eng.history_bank_bytes() < bank + bank / 100, "the failed bank still holds memory");
    assert!(allocated() < before - bank * 99 / 100, "the failed bank is still counted");
    // The bank takes the next prompt that fits.
    let next = toy_tokens(3000, 17, 4);
    run(&mut eng, &next)?;
    assert_eq!((reuse(&eng, &next), reuse(&eng, &other)), (next.len(), other.len()));
    drop(ballast);
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// A bank whose MTP rows the live cache lacks keeps them when it grows: the turn after resumes with them, as from a bank
/// that never had to grow. (The toy model accepts no draft, so this does not check the rows themselves.)
#[test]
fn qwen4_growing_bank_keeps_mtp_rows_missing_from_the_live_cache() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_grow_mtp")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let run = |full: Option<&str>| -> Result<(Vec<u32>, usize, usize, u64)> {
        let _env = EnvRestore::set(&[("QWEN4_FULL_BANKS", full)]);
        let mut eng = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 16384, 2, None, true, None, 2)?;
        // A fresh bank holds 4,096 rows. Turn 1 fills it to just below that, with MTP.
        let mut text = toy_tokens(4070, 7, 1);
        eng.restore_prefix_or_reset(&gpu, &text, true)?;
        let mut out = Vec::new();
        eng.generate_stream_mtp(&gpu, &text, 12, 1, &mut |t| {
            out.push(t);
            true
        })?;
        text.extend(&out[..out.len() - 1]);
        // The same text again, undrafted: it resumes at the prompt end, so the live MTP rows stop there, and its reply
        // outgrows the bank.
        let hit = eng.restore_prefix_or_reset(&gpu, &text, false)?;
        assert_eq!(hit, 4070);
        let mut out = Vec::new();
        eng.generate_stream(&gpu, &text[hit..], 40, None, &mut |t| {
            out.push(t);
            true
        })?;
        let next = [&text[..], &toy_tokens(20, 31, 4)].concat();
        let hit = eng.restore_prefix_or_reset(&gpu, &next, true)?;
        assert_eq!(hit, text.len(), "the turn end keeps its MTP state");
        let mut out = Vec::new();
        let st = eng.generate_stream_mtp(&gpu, &next[hit..], 40, 1, &mut |t| {
            out.push(t);
            true
        })?;
        Ok((out, st.accepted, st.drafted, eng.history_bank_bytes()))
    };
    let (grown, never_grown) = (run(None)?, run(Some("1"))?);
    eprintln!("accepted {} of {} drafts", grown.1, grown.2);
    assert!(grown.3 < never_grown.3);
    assert_eq!((grown.0, grown.1, grown.2), (never_grown.0, never_grown.1, never_grown.2));
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[cfg(target_os = "macos")]
#[allow(dead_code)]
#[path = "common/qwen4_toy.rs"]
mod lanes_toy;

/// While a second lane prefills in chunks with another lane running, `between` runs lane decode rounds
/// (which use `PleTable::start_prefetch` / `gather_into`) or yields early. Chunk `c+1`'s PLE prefetch
/// must neither be in-flight during `between` (where lane rounds clobber/stall on it) nor left dangling
/// after an early yield, and the admitted lane must still produce exact tokens.
#[cfg(target_os = "macos")]
#[test]
fn qwen4_between_does_not_clobber_ple_prefetch() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if kernels::qwen4::verify_nax_ok(&g) => g,
        _ => return Ok(()),
    };
    let t = lanes_toy::toy();

    let _env = EnvRestore::set(&[("LUNATIC_PLE_PREAD", Some("1"))]);
    let mut eng = Qwen4Gpu::new_with_lanes(&t.target, &t.cfg, &t.sc, &gpu, 256, 8, None, false, None, 2, 2)?;
    assert_eq!(eng.max_lanes(), 2);

    let prompt0: Vec<u32> = (0..20).map(|i| 3 + ((i * 3 + 2) % 60) as u32).collect();
    // Distinct tokens in chunk 1 (indices 16..32) so PLE rows are guaranteed cold misses on first prefill.
    let prompt1: Vec<u32> = (0..40).map(|i| 70 + ((i * 7 + 5) % 400) as u32).collect();
    let prompt2: Vec<u32> = (0..40).map(|i| 90 + ((i * 11 + 3) % 400) as u32).collect();

    // Baseline first token of prompt1 alone.
    eng.reset_state(&gpu)?;
    let mut want_first = None;
    eng.generate_stream(&gpu, &prompt1, 1, None, &mut |tok| {
        want_first = Some(tok);
        false
    })?;
    let want_first = want_first.expect("baseline first token");

    // Fresh engine so PLE cache is cold for prompt1/prompt2.
    let mut eng = Qwen4Gpu::new_with_lanes(&t.target, &t.cfg, &t.sc, &gpu, 256, 8, None, false, None, 2, 2)?;
    let req0 = model::qwen4_gpu::lanes::LaneRequest {
        prompt: &prompt0,
        max_new: 16,
        n_draft: 0,
        sample: None,
        prediction: None,
        shadow_views: &[],
    };
    let a0 = eng.lane_admit(&gpu, Some(&t.sc), &req0, &mut |_| Ok(true))?;
    let lane0 = match a0.outcome {
        model::qwen4_gpu::lanes::Admission::Lane(l) => l,
        other => anyhow::bail!("expected lane0 admission, got {other:?}"),
    };

    // Force multi-chunk prefill (16 + 16 + 8) while lane0 is running so `between` fires twice.
    eng.set_prefill_chunk_cap(Some(16));
    let req1 = model::qwen4_gpu::lanes::LaneRequest {
        prompt: &prompt1,
        max_new: 8,
        n_draft: 0,
        sample: None,
        prediction: None,
        shadow_views: &[],
    };
    let mut between_calls = 0usize;
    let mut saw_in_flight_in_between = false;
    let a1 = eng.lane_admit(&gpu, Some(&t.sc), &req1, &mut |q4| {
        between_calls += 1;
        if q4.ple_prefetch_in_flight() {
            saw_in_flight_in_between = true;
        }
        // Run a real lane decode round inside `between` (which calls `ple.start_prefetch` + `gather_into`).
        let _ = q4.lanes_round(&gpu, Some(&t.sc), &mut |_, _| true)?;
        Ok(true)
    })?;
    assert!(between_calls >= 2, "expected multi-chunk between callbacks, got {between_calls}");
    assert!(
        !saw_in_flight_in_between,
        "chunk c+1 PLE prefetch must not be in flight when `between` runs lane decode rounds"
    );
    assert_eq!(a1.first, Some(want_first), "lane1 first token must match cold baseline");

    // End lane1, then test early yield (`between` returns `Ok(false)`) with fresh cold tokens.
    if let model::qwen4_gpu::lanes::Admission::Lane(l1) = a1.outcome {
        eng.lane_end(&gpu, l1)?;
    }
    let req2 = model::qwen4_gpu::lanes::LaneRequest {
        prompt: &prompt2,
        max_new: 8,
        n_draft: 0,
        sample: None,
        prediction: None,
        shadow_views: &[],
    };
    let res = eng.lane_admit(&gpu, Some(&t.sc), &req2, &mut |q4| {
        assert!(
            !q4.ple_prefetch_in_flight(),
            "chunk c+1 PLE prefetch must not be in flight on early yield"
        );
        Ok(false)
    });
    assert!(res.is_err(), "early yield should cancel prefill");
    assert!(!eng.ple_prefetch_in_flight(), "dangling PLE prefetch left in flight after early yield");
    eng.lane_end(&gpu, lane0)?;
    Ok(())
}

/// Deferred `PromptEnd` checkpointing in `generate_stream_spec`:
/// - Token 0 is emitted before bank copy, and `PendingLive` `PromptEnd` is bound to the bank at `GenEnd`,
///   preserving `last_prompt_len` for branch-(b) follow-ups and exact-hit prompt retries.
/// - `max_new == 1` and early-stop-on-token-0 turns still flush and bind `PromptEnd` cleanly.
#[cfg(target_os = "macos")]
#[test]
fn qwen4_deferred_prompt_end_preserves_anchors_and_followup_branch() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if kernels::qwen4::verify_nax_ok(&g) => g,
        _ => return Ok(()),
    };
    let t = lanes_toy::toy();
    let mut eng = Qwen4Gpu::new_with_slots(
        &t.target,
        &t.cfg,
        &t.sc,
        &gpu,
        256,
        8,
        None,
        false,
        Some(t.drafter.as_path()),
        2,
    )?;

    let p1: Vec<u32> = (0..32).map(|i| 5 + ((i * 7 + 3) % 400) as u32).collect();
    let other: Vec<u32> = (0..32).map(|i| 10 + ((i * 11 + 1) % 400) as u32).collect();

    // Baseline cold outputs for p1.
    eng.reset_state(&gpu)?;
    let mut cold_out = Vec::new();
    eng.generate_stream(&gpu, &p1, 6, None, &mut |tok| {
        cold_out.push(tok);
        true
    })?;

    // Turn 1 via `generate_stream_spec` (deferred PromptEnd -> single bank sync at GenEnd).
    eng.reset_state(&gpu)?;
    let mut out_other = Vec::new();
    let hit0 = eng.restore_prefix_or_reset(&gpu, &other, false)?;
    assert_eq!(hit0, 0);
    eng.generate_stream_spec(&gpu, Some(&t.sc), &other, 4, 7, None, None, &[], &mut |tok| {
        out_other.push(tok);
        true
    })?;

    let hit1 = eng.restore_prefix_or_reset(&gpu, &p1, false)?;
    assert_eq!(hit1, 0);
    let mut out1 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&t.sc), &p1, 6, 7, None, None, &[], &mut |tok| {
        out1.push(tok);
        true
    })?;
    assert_eq!(out1, cold_out, "speculative turn 1 output must match cold greedy baseline");

    // Both PromptEnd (32) and GenEnd (32 + 5 = 37) must be bound to the bank and reusable!
    let mut p1_followup = p1.clone();
    p1_followup.extend_from_slice(&[99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114]);
    assert_eq!(
        eng.reusable_prefix_len(&p1_followup),
        p1.len(),
        "deferred PromptEnd must be bound to bank after GenEnd"
    );
    let mut p1_gen_ext = p1.clone();
    p1_gen_ext.extend_from_slice(&out1[..out1.len() - 1]);
    p1_gen_ext.extend_from_slice(&[77, 78, 79, 80]);
    assert_eq!(
        eng.reusable_prefix_len(&p1_gen_ext),
        p1.len() + out1.len() - 1,
        "GenEnd must be bound to bank after turn 1"
    );

    // Turn 2: re-serialized follow-up on p1 must update p1's bank via branch (b) WITHOUT evicting `other`!
    let hit2 = eng.restore_prefix_or_reset(&gpu, &p1_followup, false)?;
    assert_eq!(hit2, p1.len());
    let mut out2 = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&t.sc), &p1_followup[hit2..], 4, 7, None, None, &[], &mut |tok| {
        out2.push(tok);
        true
    })?;
    assert_eq!(
        eng.reusable_prefix_len(&[&other[..], &[50, 51, 52, 53]].concat()),
        other.len(),
        "branch-(b) follow-up on p1 must preserve `last_prompt_len` and not evict `other`'s bank"
    );
    assert_eq!(
        eng.reusable_prefix_len(&[&p1_followup[..], &[60, 61, 62, 63]].concat()),
        p1_followup.len(),
        "turn 2 PromptEnd must be bound"
    );

    // Exact-hit retry on `p1_followup` must hit all `p1_followup.len()` tokens and produce identical token 0!
    let hit_exact = eng.restore_prefix_or_reset(&gpu, &p1_followup, false)?;
    assert_eq!(hit_exact, p1_followup.len(), "exact prompt retry must reuse deferred PromptEnd");
    let mut retry_out = Vec::new();
    eng.generate_stream_spec(&gpu, Some(&t.sc), &p1_followup[hit_exact..], 1, 7, None, None, &[], &mut |tok| {
        retry_out.push(tok);
        true
    })?;
    assert_eq!(retry_out[0], out2[0], "exact-hit token 0 must match original turn 2 token 0");

    // `max_new == 1` and immediate stop on token 0 must still flush PromptEnd into a bank!
    let p_stop: Vec<u32> = (0..28).map(|i| 200 + ((i * 5 + 1) % 250) as u32).collect();
    let hit_s = eng.restore_prefix_or_reset(&gpu, &p_stop, false)?;
    assert_eq!(hit_s, 0);
    eng.generate_stream_spec(&gpu, Some(&t.sc), &p_stop, 8, 7, None, None, &[], &mut |_| false)?;
    assert_eq!(
        eng.reusable_prefix_len(&[&p_stop[..], &[11, 12, 13, 14]].concat()),
        p_stop.len(),
        "stop-on-token-0 turn must still flush PromptEnd into a bank"
    );
    Ok(())
}

/// When all anchor slots are occupied, `generate_stream_spec`'s deferred `PendingLive` `PromptEnd`
/// on a follow-up turn must pass its planned bank to `choose_anchor_slot` so it supersedes the bank's
/// previous `PromptEnd` rather than evicting its near-end `SPARE` anchor.
#[cfg(target_os = "macos")]
#[test]
fn qwen4_deferred_prompt_end_keeps_spare_anchor_through_spec_followup() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_q4_spare_spec")? else { return Ok(()) };
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    // 2 banks x 3 = 6 anchors, `chunk_cap = 4096` (`9000 / 4096 + 3 = 5 <= 6` so `keeps_spare` is true):
    // After `other` + `long` + `followup1`, every non-SPARE slot has rank >= 1 except the bank's own
    // PromptEnd (which drops from rank 2 to rank 0 only when `save_pending_prompt_anchor` passes its
    // planned bank to `choose_anchor_slot`). `followup2` must supersede PromptEnd, keeping SPARE(8968).
    let mut eng = with_anchors_per_bank(3, || {
        Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 16384, 2, None, false, None, 2)
    })?;
    eng.set_prefill_chunk_cap(Some(4096));

    let other = toy_tokens(128, 11, 5);
    let long2 = toy_tokens(9000, 17, 3);
    let changed_end = [long2[..long2.len() - 11].to_vec(), vec![5; 20]].concat();
    let followup1 = [long2.clone(), toy_tokens(40, 29, 2)].concat();
    let followup2 = [followup1.clone(), toy_tokens(40, 31, 4)].concat();

    // Pass a tiny prediction slice so `generate_stream_spec` runs its speculative/deferred-PromptEnd
    // loop (instead of falling back to plain `generate_stream`).
    let pred = [1u32, 2, 3];
    for p in [&other, &long2] {
        let hit = eng.restore_prefix_or_reset(&gpu, p, false)?;
        eng.generate_stream_spec(&gpu, Some(&sc), &p[hit..], 4, 0, None, Some(&pred), &[], &mut |_| true)?;
    }
    assert_eq!(eng.reusable_prefix_len(&changed_end), 8968, "long2 should save SPARE anchor at 8968");

    for f in [&followup1, &followup2] {
        let hit = eng.restore_prefix_or_reset(&gpu, f, false)?;
        eng.generate_stream_spec(&gpu, Some(&sc), &f[hit..], 4, 0, None, Some(&pred), &[], &mut |_| true)?;
        assert_eq!(
            eng.reusable_prefix_len(&changed_end),
            8968,
            "deferred PromptEnd on follow-up must supersede bank PromptEnd, keeping SPARE anchor at 8968"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

/// Small-tail `verify_nax` dispatch in `first_token_inner` (`n in 2..=batch_m`, including `n = 16`):
/// greedy and sampled (`T > 0`) outputs after a warm prefix match cold M=1 step-by-step decoding,
/// exact-hit retries return identical token 0, and subsequent DFlash-2 speculative rounds stay healthy.
#[cfg(target_os = "macos")]
#[test]
fn qwen4_small_tail_verify_nax_matches_reference_and_exact_retry() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if kernels::qwen4::verify_nax_ok(&g) => g,
        _ => return Ok(()),
    };
    let t = lanes_toy::toy();
    let mut eng = Qwen4Gpu::new_with_slots(
        &t.target,
        &t.cfg,
        &t.sc,
        &gpu,
        512,
        16,
        None,
        false,
        Some(t.drafter.as_path()),
        4,
    )?;

    let base: Vec<u32> = (0..40).map(|i| 5 + ((i * 7 + 3) % 400) as u32).collect();
    let hit0 = eng.restore_prefix_or_reset(&gpu, &base, false)?;
    assert_eq!(hit0, 0);
    eng.generate_stream_spec(&gpu, Some(&t.sc), &base, 2, 7, None, None, &[], &mut |_| true)?;

    let cfg = model::sample::SampleCfg { temp: 0.6, top_k: 32, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    for tail_len in [2usize, 3, 7, 15, 16] {
        let mut full = base.clone();
        full.extend((0..tail_len).map(|i| 100 + ((i * 13 + tail_len * 3) % 300) as u32));

        // Reference greedy token 0 + follow-up logits via clean cold M=1 steps.
        let mut ref_eng = Qwen4Gpu::new_with_slots(
            &t.target,
            &t.cfg,
            &t.sc,
            &gpu,
            512,
            1,
            None,
            false,
            None,
            1,
        )?;
        let mut ref_logits = Vec::new();
        for (i, &tok) in full.iter().enumerate() {
            let (_, lg, _) = ref_eng.step_logits(&gpu, tok, i as u32)?;
            if i + 1 == full.len() {
                ref_logits = lg;
            }
        }
        let ref_top1 = ref_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;

        // Warm-prefix greedy run hitting `can_small_verify` (`n = tail_len`).
        let hit = eng.restore_prefix_or_reset(&gpu, &full, false)?;
        assert_eq!(hit, base.len(), "tail_len={tail_len}: expected base prefix hit");
        let mut got_greedy = Vec::new();
        eng.generate_stream_spec(&gpu, Some(&t.sc), &full[hit..], 12, 7, None, None, &[], &mut |tok| {
            got_greedy.push(tok);
            true
        })?;
        assert_eq!(got_greedy.len(), 12);
        let got_score = ref_logits[got_greedy[0] as usize];
        let best_score = ref_logits[ref_top1 as usize];
        assert!(
            best_score - got_score < 0.05,
            "tail_len={tail_len}: greedy token 0 {} (score {got_score:.4}) far from M=1 top-1 {ref_top1} ({best_score:.4})",
            got_greedy[0]
        );

        // Exact-hit retry must reuse PromptEnd and emit identical greedy token 0!
        let hit_exact = eng.restore_prefix_or_reset(&gpu, &full, false)?;
        assert_eq!(hit_exact, full.len(), "tail_len={tail_len}: exact retry must hit full prompt");
        let mut retry_out = Vec::new();
        eng.generate_stream_spec(&gpu, Some(&t.sc), &full[hit_exact..], 1, 7, None, None, &[], &mut |tok| {
            retry_out.push(tok);
            true
        })?;
        assert_eq!(retry_out[0], got_greedy[0], "tail_len={tail_len}: exact-hit token 0 mismatch");

        // Warm-prefix sampled (`T > 0`) run hitting `can_small_verify` with full logits.
        let mut full_s = base.clone();
        full_s.extend((0..tail_len).map(|i| 200 + ((i * 11 + tail_len * 5) % 250) as u32));
        let hit_s = eng.restore_prefix_or_reset(&gpu, &full_s, false)?;
        assert_eq!(hit_s, base.len());
        let mut got_sampled = Vec::new();
        eng.generate_stream_spec(&gpu, Some(&t.sc), &full_s[hit_s..], 10, 7, Some((&cfg, 42)), None, &[], &mut |tok| {
            got_sampled.push(tok);
            true
        })?;
        assert_eq!(got_sampled.len(), 10);

        // Exact-hit sampled retry with same seed must produce identical token 0!
        let hit_se = eng.restore_prefix_or_reset(&gpu, &full_s, false)?;
        assert_eq!(hit_se, full_s.len());
        let mut retry_s = Vec::new();
        eng.generate_stream_spec(&gpu, Some(&t.sc), &full_s[hit_se..], 1, 7, Some((&cfg, 42)), None, &[], &mut |tok| {
            retry_s.push(tok);
            true
        })?;
        assert_eq!(retry_s[0], got_sampled[0], "tail_len={tail_len}: sampled exact-hit token 0 mismatch");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn qwen4_deferred_prompt_end_does_not_drop_gen_end() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.2 >= 32 => g,
        _ => return Ok(()),
    };
    let t = lanes_toy::toy();
    let toy_tokens = |n: u32, mul: u32, add: u32| -> Vec<u32> {
        (0..n).map(|i| 3 + ((i * mul + add) % (lanes_toy::VOCAB as u32 - 3))).collect()
    };

    unsafe { std::env::set_var("QWEN4_ANCHORS_PER_SLOT", "3") };
    let eng_res = Qwen4Gpu::new_with_slots(&t.target, &t.cfg, &t.sc, &gpu, 16384, 2, None, false, None, 2);
    unsafe { std::env::remove_var("QWEN4_ANCHORS_PER_SLOT") };
    let mut eng = eng_res?;
    eng.set_prefill_chunk_cap(Some(4096));

    let other = toy_tokens(128, 11, 5);
    let long2 = toy_tokens(9000, 17, 3);
    let changed_end = [long2[..long2.len() - 11].to_vec(), vec![5; 20]].concat();
    let followup1 = [long2.clone(), toy_tokens(40, 29, 2)].concat();

    let pred = [4u32, 5, 6];
    for p in [&other, &long2] {
        let hit = eng.restore_prefix_or_reset(&gpu, p, false)?;
        eng.generate_stream_spec(&gpu, Some(&t.sc), &p[hit..], 4, 0, None, Some(&pred), &[], &mut |_| true)?;
    }
    assert_eq!(eng.reusable_prefix_len(&changed_end), 8968, "long2 must save SPARE anchor at 8968");

    // Follow-up turn extending `long2` by 40 tokens, generating a 60-token reply (59 tokens in GenEnd >= 40).
    let hit1 = eng.restore_prefix_or_reset(&gpu, &followup1, false)?;
    assert_eq!(hit1, long2.len(), "followup1 must resume from long2 PromptEnd");
    let mut reply1 = Vec::new();
    eng.generate_stream_spec(
        &gpu,
        Some(&t.sc),
        &followup1[hit1..],
        60,
        0,
        None,
        Some(&pred),
        &[],
        &mut |tok| {
            reply1.push(tok);
            true
        },
    )?;
    assert_eq!(reply1.len(), 60, "expected 60 generated tokens");
    assert_eq!(eng.reusable_prefix_len(&changed_end), 8968, "SPARE anchor at 8968 must survive follow-up turn");

    let mut turn3 = followup1.clone();
    turn3.extend_from_slice(&reply1[..reply1.len() - 1]);
    turn3.extend_from_slice(&toy_tokens(20, 37, 7));
    let expected_gen_end = followup1.len() + reply1.len() - 1;
    let got_reuse = eng.reusable_prefix_len(&turn3);
    assert_eq!(
        got_reuse, expected_gen_end,
        "Turn 3 must reuse followup1's GenEnd ({expected_gen_end}), got {got_reuse}"
    );
    Ok(())
}

fn load_exact_width_dump_engine(
    gpu: &Gpu,
    g: &Gguf,
    cfg: &Qwen4Config,
    sc: &Sidecar,
    exact: bool,
) -> Result<Qwen4Gpu> {
    let _env = EnvRestore::set(&[
        ("QWEN4_DEBUG_LAYER_DUMP", Some("1")),
        ("LUNATIC_QWEN4_EXACT_WIDTH", if exact { Some("1") } else { None }),
    ]);
    Qwen4Gpu::new_with_slots(g, cfg, sc, gpu, 256, 8, None, false, None, 1)
}

fn run_prefix_and_verify_dump(
    gpu: &Gpu,
    eng: &mut Qwen4Gpu,
    prefix: &[u32],
    verify: &[u32],
    dump_m: usize,
) -> Result<Vec<f32>> {
    eng.reset_state(gpu)?;
    for (i, &tok) in prefix.iter().enumerate() {
        let _ = eng.step_logits(gpu, tok, i as u32)?;
    }
    let _ = eng.step_verify_slice(gpu, verify, prefix.len() as u32, None)?;
    eng.debug_layer_dump_m(gpu, dump_m)
}

fn assert_layer_dump_bits_equal(a: &[f32], b: &[f32], n_layer: usize, hc_dim: usize, n_rows: usize, stride_b: usize, label: &str) {
    assert_eq!(a.len(), n_rows * n_layer * hc_dim, "{label}: width a layout");
    assert_eq!(b.len(), stride_b * n_layer * hc_dim, "{label}: width b layout");
    for il in 0..n_layer {
        for r in 0..n_rows {
            for k in 0..hc_dim {
                let x = a[(il * n_rows + r) * hc_dim + k];
                let y = b[(il * stride_b + r) * hc_dim + k];
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{label}: layer {il} row {r} col {k}: {x} vs {y}"
                );
            }
        }
    }
}

#[test]
fn qwen4_exact_width_graphs_bit_parity_toy() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((gpu, tmp, g)) = toy_branch_engine("lunatic_qwen4_exact_width_parity")? else {
        return Ok(());
    };
    if gpu.apple_family() != 9 {
        return Ok(());
    }
    let sc = Sidecar::open(&tmp.join("toy.qsc"))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let n_layer = cfg.n_layer() as usize;
    let hc_dim = cfg.hc_dim() as usize;
    let prefix: Vec<u32> = (0..32).map(|i| 100 + (i % 50)).collect();
    let all_tokens: Vec<u32> = vec![11, 22, 33, 44, 55, 66, 77];
    let mut exact = load_exact_width_dump_engine(&gpu, &g, &cfg, &sc, true)?;
    let mut padded = load_exact_width_dump_engine(&gpu, &g, &cfg, &sc, false)?;
    for n in 5..=7usize {
        let de = run_prefix_and_verify_dump(&gpu, &mut exact, &prefix, &all_tokens[..n], n)?;
        let dp = run_prefix_and_verify_dump(&gpu, &mut padded, &prefix, &all_tokens[..n], 8)?;
        assert_layer_dump_bits_equal(
            &de,
            &dp,
            n_layer,
            hc_dim,
            n,
            8,
            &format!("toy exact-width M={n} vs padded M=8"),
        );
    }
    std::fs::remove_dir_all(tmp)?;
    Ok(())
}

#[test]
#[ignore = "requires QWEN4_REAL_GGUF pointing at the real Qwen4 GGUF"]
fn qwen4_exact_width_graphs_bit_parity_real() -> Result<()> {
    let _gpu_lk = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(path) = std::env::var("QWEN4_REAL_GGUF") else { return Ok(()) };
    // Exact-width graphs are Apple9-only; Apple8 takes the padded graph and has no slot for m.
    if Gpu::new()?.apple_family() != 9 {
        return Ok(());
    }
    let g = Gguf::open(Path::new(&path))?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let n_layer = cfg.n_layer() as usize;
    let hc_dim = cfg.hc_dim() as usize;
    let prefix: Vec<u32> = (0..48).map(|i| 100 + (i % 50)).collect();
    let all_tokens: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70];
    for n in 5..=7usize {
        let de = {
            let gpu = Gpu::new()?;
            let sc = model::weight_image::open(&g, &gpu, 16_384, 256 * 16_384)?;
            let mut eng = load_exact_width_dump_engine(&gpu, &g, &cfg, &sc, true)?;
            run_prefix_and_verify_dump(&gpu, &mut eng, &prefix, &all_tokens[..n], n)?
        };
        let dp = {
            let gpu = Gpu::new()?;
            let sc = model::weight_image::open(&g, &gpu, 16_384, 256 * 16_384)?;
            let mut eng = load_exact_width_dump_engine(&gpu, &g, &cfg, &sc, false)?;
            run_prefix_and_verify_dump(&gpu, &mut eng, &prefix, &all_tokens[..n], 8)?
        };
        assert_layer_dump_bits_equal(
            &de,
            &dp,
            n_layer,
            hc_dim,
            n,
            8,
            &format!("real exact-width M={n} vs padded M=8"),
        );
    }
    Ok(())
}
