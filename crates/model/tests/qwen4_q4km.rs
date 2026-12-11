//! End-to-end GPU parity & regression test for `ggml-org/Qwen4-35B-A3B-Q4_K_M.gguf` mixed quantization:
//! - Mixed `Q4_K` (`gate_exps`, `up_exps`) + `Q6_K` (`down_exps`, `down_shexp`, `attn_v`, `output.weight`)
//! - Quantized `Q4_K` Layer-1 `ple_key.weight` & `ple_value.weight`
//! - Embedded single-file `Q5_0` `per_layer_token_embd.weight`
//! - `BF16` hyper-connection (`hc_*`), `ssm_beta_alpha`, `indexer.*`, and `ple_conv1d` weights
//! - Verifies 3-way numerical agreement across:
//!   1. `M=1` sequential decode (`step_logits`: `gemv_kq` + `gemv_id_misc` + `QUANT` PLE)
//!   2. Batched `Qwen4Prefill` (`eval_logits`: `qwen4_mm` + `qwen4_moe_mm` CoopMat / `simdgroup_matrix`)
//!   3. Batched `M=2` MTP speculative decode (`step_batch` + `generate_stream_mtp`)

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
    let n_embd = 256usize;
    let hc = 4usize;
    let hc_dim = hc * n_embd; // 1024
    let lr = 256usize;
    let vocab = 256usize;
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
        ($e:expr) => {{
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
    macro_rules! add_f32 { ($n:expr, $d:expr, $s:expr, $b:expr) => { push_f32(&mut tensors, &mut seed, $n, $d, $s, $b) }; }
    macro_rules! add_bf16 { ($n:expr, $d:expr, $s:expr) => { push_bf16(&mut tensors, &mut seed, $n, $d, $s) }; }
    macro_rules! add_q4k { ($n:expr, $d:expr, $s:expr) => { push_q4k(&mut tensors, &mut seed, $n, $d, $s) }; }
    macro_rules! add_q6k { ($n:expr, $d:expr, $s:expr) => { push_q6k(&mut tensors, &mut seed, $n, $d, $s) }; }

    // Match ggml-org/Qwen4-35B-A3B-Q4_K_M.gguf tensor types 1:1
    add_q4k!("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 0.35);
    add_f32!("output_hc_norm.weight".into(), vec![hc_dim as u64], 0.15, 1.0);
    add_bf16!("output_hc_down.weight".into(), vec![hc_dim as u64, lr as u64], 0.05);
    add_bf16!("output_hc_up.weight".into(), vec![lr as u64, hc_dim as u64], 0.05);
    add_q6k!("output.weight".into(), vec![n_embd as u64, vocab as u64], 0.15);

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
            add_q4k!(p("ple_key.weight"), vec![ple_emb_dim as u64, hc_dim as u64], 0.08);
            add_q4k!(p("ple_value.weight"), vec![ple_emb_dim as u64, n_embd as u64], 0.08);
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
            add_q4k!(p("attn_output.weight"), vec![(nh * hd) as u64, n_embd as u64], 0.05);
        }

        add_f32!(p("hc_ffn_norm.weight"), vec![hc_dim as u64], 0.1, 1.0);
        add_bf16!(p("hc_ffn_down_inject.weight"), vec![hc_dim as u64, (lr + hc) as u64], 0.05);
        add_bf16!(p("hc_ffn_up.weight"), vec![lr as u64, hc_dim as u64], 0.05);

        add_f32!(p("ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], 0.15, 0.0);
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

#[test]
fn qwen4_q4km_q6k_experts_and_quantized_ple_3way_parity() -> Result<()> {
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.1 >= 32 => g,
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
            Q8 | Iq4Nl | Q4_0 | Iq2Xxs | Iq3Xxs => {
                raw[off..off + 2].copy_from_slice(&d_small);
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
            Iq2Xs | Iq2S | Iq3S | Iq4Xs => {
                raw[off..off + 2].copy_from_slice(&d_small);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Iq1S => {
                raw[off..off + 2].copy_from_slice(&d_small);
                for j in 2..bb {
                    raw[off + j] = next_b();
                }
            }
            Iq1M => {
                for j in 0..48 {
                    raw[off + j] = next_b();
                }
                // Pack valid f16 `d` into high 4 bits of each of the 4 u16 scale words!
                let d_bits = f16::from_f32(0.015 + 0.002 * ((idx % 5) as f32)).to_bits();
                for si in 0..4 {
                    let lo12 = (u16::from(next_b()) | (u16::from(next_b()) << 8)) & 0x0FFF;
                    let hi4 = ((d_bits >> (4 * si)) & 0xF) << 12;
                    let w = lo12 | hi4;
                    raw[off + 48 + si * 2..off + 50 + si * 2].copy_from_slice(&w.to_le_bytes());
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
    use kernels::inkling::*;
    use kernels::qwen4::*;
    use quant::Canonical::*;
    use vk::Item;

    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.1 >= 32 => g,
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
    use quant::Canonical::*;
    let gpu = match Gpu::new() {
        Ok(g) if g.subgroup.1 >= 32 => g,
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
    macro_rules! kv { ($e:expr) => {{ $e; n_kv += 1; }}; }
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
            Iq3S => 21, Iq2S => 22, Iq4Xs => 23, Iq1M => 29, Bf16 => 30, Nvfp4 => 40,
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
