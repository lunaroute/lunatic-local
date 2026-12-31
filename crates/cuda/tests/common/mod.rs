use half::{bf16, f16};
use quant::Canonical;

/// Deterministic finite block generator (clamps embedded FP16 scale headers to normal small magnitudes so no random Inf/NaN scales occur).
pub fn finite_quant_blocks(c: Canonical, n_blocks: usize, seed: u64) -> Vec<u8> {
    let bb = c.block_bytes() as usize;
    let mut s = seed | 1;
    let mut out = vec![0u8; n_blocks * bb];
    for b in out.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 24) as u8;
    }
    let scale_bits = f16::from_f32(0.03125).to_bits().to_le_bytes();
    let min_bits = f16::from_f32(0.015625).to_bits().to_le_bytes();
    for blk in out.chunks_exact_mut(bb) {
        match c {
            Canonical::Q8 | Canonical::Q4_0 | Canonical::Q5_0 | Canonical::Iq4Nl | Canonical::Iq4Xs
            | Canonical::Iq1S | Canonical::Iq2Xxs | Canonical::Iq2Xs | Canonical::Iq2S
            | Canonical::Iq3Xxs | Canonical::Iq3S => {
                blk[0..2].copy_from_slice(&scale_bits);
            }
            Canonical::Q4_1 | Canonical::Q5_1 | Canonical::Q4K | Canonical::Q5K => {
                blk[0..2].copy_from_slice(&scale_bits);
                blk[2..4].copy_from_slice(&min_bits);
            }
            Canonical::Iq1M => {
                let d_bits = f16::from_f32(0.03125).to_bits();
                for si in 0..4 {
                    let lo12 = u16::from_le_bytes([blk[48 + si * 2], blk[49 + si * 2]]) & 0x0FFF;
                    let w = lo12 | (((d_bits >> (4 * si)) & 0xF) << 12);
                    blk[48 + si * 2..50 + si * 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            Canonical::Q2K => {
                blk[80..82].copy_from_slice(&scale_bits);
                blk[82..84].copy_from_slice(&min_bits);
            }
            Canonical::Q3K => {
                blk[108..110].copy_from_slice(&scale_bits);
            }
            Canonical::Q6K => {
                blk[208..210].copy_from_slice(&scale_bits);
            }
            Canonical::Nvfp4 => {
                for j in 0..4 {
                    blk[j] = (blk[j] & 0x3F).max(0x10);
                }
            }
            Canonical::Mxfp4 => {
                blk[0] = 122;
            }
            Canonical::F16 => {
                for (j, ch) in blk.chunks_exact_mut(2).enumerate() {
                    let v = (((ch[0] as usize + j * 13) % 31) as f32 - 15.0) * 0.03125;
                    ch.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            Canonical::Bf16 => {
                for (j, ch) in blk.chunks_exact_mut(2).enumerate() {
                    let v = (((ch[0] as usize + j * 17) % 31) as f32 - 15.0) * 0.03125;
                    ch.copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            Canonical::F32 => {
                for (j, ch) in blk.chunks_exact_mut(4).enumerate() {
                    let v = (((ch[0] as usize + j * 19) % 31) as f32 - 15.0) * 0.03125;
                    ch.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}

// ---- Synthetic Qwen4 GGUF builder (shared with the `qwen4_slots_parity` tests) ----
use anyhow::Result;
use std::path::Path;
pub fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
pub fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
pub fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}
pub fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) {
    put_str(v, k);
    put_u32(v, 8);
    put_str(v, val);
}
pub fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) {
    put_str(v, k);
    put_u32(v, 4);
    put_u32(v, val);
}
pub fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) {
    put_str(v, k);
    put_u32(v, 6);
    v.extend_from_slice(&val.to_le_bytes());
}
pub fn put_kv_bool_arr(v: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 7);
    put_u64(v, vals.len() as u64);
    for &b in vals {
        v.push(u8::from(b));
    }
}
pub fn put_kv_u32_arr(v: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 4);
    put_u64(v, vals.len() as u64);
    for &x in vals {
        put_u32(v, x);
    }
}
pub fn put_kv_u64_arr(v: &mut Vec<u8>, k: &str, vals: &[u64]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 10);
    put_u64(v, vals.len() as u64);
    for &x in vals {
        put_u64(v, x);
    }
}

pub fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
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

pub fn pack_q8_0(vals: &[f32]) -> Vec<u8> {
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

pub struct TensorDef {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32, // 0 = F32, 8 = Q8_0
    pub bytes: Vec<u8>,
}

pub fn write_gguf(path: &Path, kvs: &[u8], n_kv: u64, tensors: &[TensorDef]) -> Result<()> {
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
pub fn build_toy_qwen4(dir: &Path) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    build_toy_qwen4_parameterized(dir, false)
}

pub fn build_toy_qwen4_parameterized(dir: &Path, tp4_shapes: bool) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    build_toy_qwen4_with_head(dir, tp4_shapes, None)
}

/// Widen only the screened fixtures to the production Q6KP/Q8P loader thresholds.
pub fn build_toy_qwen4_with_head(
    dir: &Path,
    tp4_shapes: bool,
    screened_head: Option<Canonical>,
) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let (n_embd, vocab) = if screened_head.is_some() {
        (256usize, 16384usize)
    } else {
        (64, if tp4_shapes { 128 } else { 96 })
    };
    let hc = 4usize;
    let hc_dim = hc * n_embd;
    let lr = 32usize;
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
    let output_dims = vec![n_embd as u64, vocab as u64];
    if let Some(c) = screened_head {
        seed += 1;
        tensors.push(TensorDef {
            name: "output.weight".into(),
            dims: output_dims,
            ty: ggml_type_id(c),
            bytes: realistic_quant_blocks(c, n_embd * vocab / c.block_elems() as usize, seed),
        });
    } else {
        add_q8!("output.weight".into(), output_dims, if tp4_shapes { 0.45 } else { 0.15 });
    }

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

fn ggml_type_id(c: Canonical) -> u32 {
    match c {
        Canonical::F32 => 0,
        Canonical::F16 => 1,
        Canonical::Q8 => 8,
        Canonical::Q4K => 12,
        Canonical::Q6K => 14,
        Canonical::Iq4Xs => 23,
        Canonical::Bf16 => 30,
        Canonical::Nvfp4 => 40,
        _ => panic!("unmapped test type {c:?}"),
    }
}

fn realistic_quant_blocks(c: Canonical, nb: usize, seed: u64) -> Vec<u8> {
    let mut data = finite_quant_blocks(c, nb, seed);
    if c == Canonical::Q6K {
        // `Q6_K` multiplies `d * int8_subscale[-128..127] * q6[-32..31]`; set `d = 1/1024` so weights
        // sit in `[-3.84, 3.84]` (matching `Q8_0`) instead of `±123` saturating `tanhf` to `1.0f32`.
        let d_bits = half::f16::from_f32(1.0 / 1024.0).to_bits().to_le_bytes();
        for blk in data.chunks_exact_mut(c.block_bytes() as usize) {
            blk[208..210].copy_from_slice(&d_bits);
        }
    }
    data
}

fn f32_bytes(n: usize, seed: u64, base: f32, amp: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        let v = base + amp * u;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ---- Synthetic DFlash-2 selector drafter (shared by the Glimmer and Qwen4 tree tests) ----

fn put_kv_bool(out: &mut Vec<u8>, k: &str, v: bool) {
    put_str(out, k);
    out.extend_from_slice(&7u32.to_le_bytes());
    out.push(u8::from(v));
}

fn bf16_bytes(n: usize, seed: u64, amp: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    let mut s = seed ^ 0x517C_C1B7_2722_0A95;
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        let b = bf16::from_f32(u * amp);
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

/// [`write_glimmer_dflash2_gguf`] with an explicit `dflash.block_size` / `dflash.selector_top_k`
/// (Qwen4's DFlash-2 drafters are `block_size = 8`).
#[allow(clippy::too_many_arguments)]
pub fn write_toy_dflash2_selector(
    path: &Path,
    n_layer: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_swa: u32,
    vocab: u32,
    target_layers: &[u32],
    canon: Canonical,
    block_size: u32,
    selector_top_k: u32,
) -> Result<()> {
    const ALIGN: u64 = 32;
    let rank = 256u32;
    let group_sz = 16u32;
    let kern = 2u32;
    let dyn_dim = 2 * kern * (n_embd / group_sz);
    let mask_id = vocab - 1;

    let mut kv = Vec::new();
    let mut n_kv_entries = 0u64;
    put_kv_u32(&mut kv, "general.alignment", ALIGN as u32);
    n_kv_entries += 1;
    put_kv_str(&mut kv, "general.architecture", "dflash");
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.block_count", n_layer);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.context_length", 8192);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.embedding_length", n_embd);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.head_count", n_head);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.head_count_kv", n_kv);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.key_length", head_dim);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.value_length", head_dim);
    n_kv_entries += 1;
    put_kv_bool(&mut kv, "dflash.attention.causal", false);
    n_kv_entries += 1;
    put_kv_f32(&mut kv, "dflash.rope.freq_base", 500_000.0);
    n_kv_entries += 1;
    put_kv_f32(&mut kv, "dflash.attention.layer_norm_rms_epsilon", 1e-5);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.block_size", block_size);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.conv_kernel_size", kern);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.conv_group_size", group_sz);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.selector_rank", rank);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.selector_top_k", selector_top_k);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.sliding_window", n_swa);
    n_kv_entries += 1;
    put_kv_u32_arr(&mut kv, "dflash.target_layers", target_layers);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", mask_id);
    n_kv_entries += 1;

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let push_q = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                  name: &str,
                  cols: u32,
                  rows: u32,
                  c: Canonical,
                  scale: Option<f32>,
                  seed: u64| {
        let be = c.block_elems() as usize;
        let nb = (cols as usize / be) * rows as usize;
        tensors.push((
            format!("{name}.weight"),
            vec![cols as u64, rows as u64],
            ggml_type_id(c),
            realistic_quant_blocks(c, nb, seed),
        ));
        if let Some(sc) = scale {
            tensors.push((format!("{name}.scale"), vec![1], 0, sc.to_le_bytes().to_vec()));
        }
    };

    tensors.push(("selector_hidden.weight".into(), vec![n_embd as u64, rank as u64], 30, bf16_bytes((n_embd * rank) as usize, 701, 0.05)));
    tensors.push(("selector_predecessor.weight".into(), vec![rank as u64, vocab as u64], 30, bf16_bytes((rank * vocab) as usize, 702, 0.05)));
    tensors.push(("selector_successor.weight".into(), vec![rank as u64, vocab as u64], 30, bf16_bytes((rank * vocab) as usize, 703, 0.05)));
    let fc_sc = if canon == Canonical::Nvfp4 { Some(1.2e-4) } else { None };
    push_q(&mut tensors, "fc", n_embd * target_layers.len() as u32, n_embd, canon, fc_sc, 704);
    tensors.push(("enc.output_norm.weight".into(), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, 705, 1.0, 0.1)));
    tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, 706, 1.0, 0.1)));

    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    for l in 0..n_layer {
        let p = format!("blk.{l}");
        let sl = (l as u64 + 1) * 5000;
        let asc = if canon == Canonical::Nvfp4 { Some(1.7e-4) } else { None };
        let fsc = if canon == Canonical::Nvfp4 { Some(2.0e-4) } else { None };
        tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 1, 1.0, 0.1)));
        tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 2, 1.0, 0.1)));
        tensors.push((format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], 0, f32_bytes(head_dim as usize, sl + 3, 1.0, 0.1)));
        tensors.push((format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], 0, f32_bytes(head_dim as usize, sl + 4, 1.0, 0.1)));
        tensors.push((format!("{p}.attn_conv_base"), vec![n_embd as u64, 2, 2], 0, f32_bytes((n_embd * 4) as usize, sl + 5, 0.25, 0.1)));
        tensors.push((format!("{p}.attn_conv_proj.weight"), vec![n_embd as u64, dyn_dim as u64], 30, bf16_bytes((n_embd * dyn_dim) as usize, sl + 6, 0.05)));
        tensors.push((format!("{p}.ffn_conv_base"), vec![n_embd as u64, 2, 2], 0, f32_bytes((n_embd * 4) as usize, sl + 7, 0.25, 0.1)));
        tensors.push((format!("{p}.ffn_conv_proj.weight"), vec![n_embd as u64, dyn_dim as u64], 30, bf16_bytes((n_embd * dyn_dim) as usize, sl + 8, 0.05)));

        push_q(&mut tensors, &format!("{p}.attn_q"), n_embd, q_dim, canon, asc, sl + 10);
        push_q(&mut tensors, &format!("{p}.attn_k"), n_embd, kv_dim, canon, asc, sl + 11);
        push_q(&mut tensors, &format!("{p}.attn_v"), n_embd, kv_dim, canon, asc, sl + 12);
        push_q(&mut tensors, &format!("{p}.attn_output"), q_dim, n_embd, canon, asc, sl + 13);
        push_q(&mut tensors, &format!("{p}.ffn_gate"), n_embd, n_ff, canon, fsc, sl + 14);
        push_q(&mut tensors, &format!("{p}.ffn_up"), n_embd, n_ff, canon, fsc, sl + 15);
        push_q(&mut tensors, &format!("{p}.ffn_down"), n_ff, n_embd, canon, fsc, sl + 16);
    }

    let mut offs = Vec::with_capacity(tensors.len());
    let mut off = 0u64;
    for (_, _, _, data) in &tensors {
        offs.push(off);
        off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&n_kv_entries.to_le_bytes());
    buf.extend_from_slice(&kv);
    for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
        put_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&o.to_le_bytes());
    }
    while buf.len() as u64 % ALIGN != 0 {
        buf.push(0);
    }
    let data_start = buf.len() as u64;
    for ((_, _, _, data), o) in tensors.iter().zip(&offs) {
        while buf.len() as u64 - data_start < *o {
            buf.push(0);
        }
        buf.extend_from_slice(data);
    }
    std::fs::write(path, buf)?;
    Ok(())
}

