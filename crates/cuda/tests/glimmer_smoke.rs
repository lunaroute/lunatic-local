#![cfg(feature = "cuda")]
//! Synthetic small `muse-glimmer` GGUF end-to-end parity test (GPU vs. CPU F32 oracle).

use anyhow::Result;
use cuda::runtime::{init, Device};
use cuda::{GlimmerQ4kCuda, GlimmerCudaConfig};
use gguf::Gguf;
use quant::{dequant_row, Canonical};
use std::path::Path;
use std::sync::Arc;

fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_str(v: &mut Vec<u8>, s: &str) { put_u64(v, s.len() as u64); v.extend_from_slice(s.as_bytes()); }
fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) { put_str(v, k); put_u32(v, 8); put_str(v, val); }
fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) { put_str(v, k); put_u32(v, 4); put_u32(v, val); }
fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) { put_str(v, k); put_u32(v, 6); v.extend_from_slice(&val.to_le_bytes()); }
fn put_kv_bool_arr(v: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_str(v, k); put_u32(v, 9); put_u32(v, 7); put_u64(v, vals.len() as u64);
    for &b in vals { v.push(u8::from(b)); }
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
        for &d in &t.dims { put_u64(&mut hdr, d); }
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

fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals { out.extend_from_slice(&v.to_le_bytes()); }
    out
}

struct Dims {
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    vocab: usize,
    n_swa: u32,
}

fn q4k_block_bytes(seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut b = vec![0u8; 144];
    let d = half::f16::from_f32(0.0009765625).to_bits().to_le_bytes();
    let mn = half::f16::from_f32(0.00048828125).to_bits().to_le_bytes();
    b[0..2].copy_from_slice(&d);
    b[2..4].copy_from_slice(&mn);
    for v in b[4..].iter_mut() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        *v = (s >> 40) as u8;
    }
    b
}

/// `Q8_0` block: 2-byte f16 scale + 32 signed codes (34 bytes / 32 weights).
fn q8_0_block_bytes(seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut b = vec![0u8; 34];
    let d = half::f16::from_f32(0.0078125).to_bits().to_le_bytes();
    b[0..2].copy_from_slice(&d);
    for v in b[2..].iter_mut() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        *v = ((s >> 40) as i8 / 16) as u8;
    }
    b
}

const TOY_F32: u8 = 0;
const TOY_Q4K: u8 = 1;
const TOY_Q8: u8 = 2;

fn build_toy_glimmer(path: &Path, quant: u8, h: usize, n_layer: usize) -> Result<Dims> {
    let d = Dims {
        n_layer,
        n_embd: h,
        n_ff: 512,
        n_head: 4,
        n_kv: 1,
        hd: 128,
        vocab: 257, // Exercise a final 64-row tile with just one valid row.
        n_swa: 16,
    };
    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "muse-glimmer"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Glimmer"));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.block_count", d.n_layer as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.embedding_length", d.n_embd as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", d.n_ff as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count", d.n_head as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", d.n_kv as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.key_length", d.hd as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.value_length", d.hd as u32));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.rope.freq_base_swa", 500000.0));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.logit_scale", 0.25));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", 20.0));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", d.n_swa));
    kv!({
        let pat: Vec<bool> = (0..d.n_layer).map(|i| i % 2 == 0).collect();
        put_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &pat)
    });
    kv!(put_kv_u32(&mut kv, "muse-glimmer.context_length", 4096));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2));

    let mut tensors: Vec<TensorDef> = Vec::new();
    fn push_tensor(tensors: &mut Vec<TensorDef>, quant: u8, name: &str, dims: Vec<u64>, seed: u64, scale: f32) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        if quant == TOY_Q4K && dims.len() == 2 && (dims[0] as usize) % 256 == 0 {
            let n_blocks = ne / 256;
            let mut bytes = Vec::with_capacity(n_blocks * 144);
            for blk in 0..n_blocks {
                bytes.extend_from_slice(&q4k_block_bytes(seed.wrapping_mul(131).wrapping_add(blk as u64)));
            }
            tensors.push(TensorDef { name: name.to_string(), dims, ty: 12, bytes });
        } else if quant == TOY_Q8 && dims.len() == 2 && (dims[0] as usize) % 32 == 0 {
            let n_blocks = ne / 32;
            let mut bytes = Vec::with_capacity(n_blocks * 34);
            for blk in 0..n_blocks {
                bytes.extend_from_slice(&q8_0_block_bytes(seed.wrapping_mul(131).wrapping_add(blk as u64)));
            }
            tensors.push(TensorDef { name: name.to_string(), dims, ty: 8, bytes });
        } else {
            tensors.push(TensorDef { name: name.to_string(), dims, ty: 0, bytes: f32_bytes(&gen_f32(ne, seed, scale)) });
        }
    }
    let h = d.n_embd as u64;
    let qd = (d.n_head * d.hd) as u64;
    let kvd = (d.n_kv * d.hd) as u64;
    let ff = d.n_ff as u64;
    push_tensor(&mut tensors, quant, "token_embd.weight", vec![h, d.vocab as u64], 11, 0.5);
    push_tensor(&mut tensors, quant, "output.weight", vec![h, d.vocab as u64], 12, 0.1);
    push_tensor(&mut tensors, quant, "output_norm.weight", vec![h], 13, 1.0);
    for l in 0..d.n_layer {
        let s = 100 + l as u64 * 40;
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_q.weight"), vec![h, qd], s + 1, 0.05);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_k.weight"), vec![h, kvd], s + 2, 0.05);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_v.weight"), vec![h, kvd], s + 3, 0.05);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_gate.weight"), vec![h, qd], s + 4, 0.05);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_output.weight"), vec![qd, h], s + 5, 0.05);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.ffn_gate.weight"), vec![h, ff], s + 6, 0.05);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.ffn_up.weight"), vec![h, ff], s + 7, 0.05);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.ffn_down.weight"), vec![ff, h], s + 8, 0.05);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_norm.weight"), vec![h], s + 9, 1.0);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.post_attention_norm.weight"), vec![h], s + 10, 1.0);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.ffn_norm.weight"), vec![h], s + 11, 1.0);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.post_ffw_norm.weight"), vec![h], s + 12, 1.0);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_q_norm.weight"), vec![d.hd as u64], s + 13, 1.0);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_k_norm.weight"), vec![d.hd as u64], s + 14, 1.0);
    }
    write_gguf(path, &kv, n_kv_cnt, &tensors)?;
    Ok(d)
}

fn rms_norm(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let sc = (ss / x.len() as f64 + eps as f64).sqrt().recip() as f32;
    if let Some(w) = w {
        for (v, &wi) in x.iter_mut().zip(w.iter()) { *v = *v * sc * wi; }
    } else {
        for v in x.iter_mut() { *v *= sc; }
    }
}

fn matvec(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).unwrap();
    let k = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let canon = Canonical::from_ggml(t.ty.unwrap()).unwrap();
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let row_bytes = (k / be) * bb;
    let bytes = g.tensor_bytes(name)?;
    // W4A8 path: emulate the GPU's Q8_1_16 activation quantization (d = amax/127 per 32-block).
    // GPU norms round activations to BF16 before feeding either BF16 HMMA or Q8_1_16 quantization.
    let xb: Vec<f32> = x.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
    let xq: Vec<f32> = if canon == Canonical::Q4K || canon == Canonical::Q5K || canon == Canonical::Q6K || canon == Canonical::Q8 {
        let mut v = vec![0.0f32; k];
        for b in 0..(k / 32) {
            let blk = &xb[b * 32..(b + 1) * 32];
            let amax = blk.iter().fold(0.0f32, |m, &a| m.max(a.abs()));
            let d = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            for i in 0..32 {
                // Match __float2int_rn, including exact half-way inputs.
                let q = (blk[i] * inv).round_ties_even().clamp(-127.0, 127.0);
                v[b * 32 + i] = q * d;
            }
        }
        v
    } else {
        xb
    };
    let mut row_buf = vec![0.0f32; k];
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        dequant_row(canon, &bytes[r * row_bytes..(r + 1) * row_bytes], &mut row_buf);
        let mut s = 0.0f64;
        for i in 0..k { s += (row_buf[i] as f64) * (xq[i] as f64); }
        out[r] = s as f32;
    }
    Ok(out)
}

fn dequant_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).unwrap();
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.unwrap()).unwrap();
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn apply_rope_head(v: &mut [f32], pos: usize, base: f32) {
    let hd = v.len();
    let half = hd / 2;
    for i in 0..half {
        let freq = (base as f64).powf(-(2.0 * i as f64) / hd as f64);
        let ang = pos as f64 * freq;
        let (sn, cs) = ang.sin_cos();
        let x0 = v[2 * i] as f64;
        let x1 = v[2 * i + 1] as f64;
        v[2 * i] = (x0 * cs - x1 * sn) as f32;
        v[2 * i + 1] = (x0 * sn + x1 * cs) as f32;
    }
}

struct CpuState {
    cfg: GlimmerCudaConfig,
    k_cache: Vec<Vec<Vec<f32>>>,
    v_cache: Vec<Vec<Vec<f32>>>,
}

fn cpu_step(g: &Gguf, st: &mut CpuState, tok: u32, prefill_tc: bool) -> Result<Vec<f32>> {
    let bf = |x| half::bf16::from_f32(x).to_f32();
    let c = st.cfg.clone();
    let h = c.n_embd as usize;
    let nh = c.n_head as usize;
    let nkv = c.n_kv as usize;
    let hd = c.head_dim as usize;
    let gqa = nh / nkv;
    let pos = st.k_cache[0].len();
    let mut x = vec![0.0f32; h];
    // token embedding row (supports F32 or Q4_K)
    let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").unwrap();
    let cols = t.dims[0] as usize;
    let canon = Canonical::from_ggml(t.ty.unwrap()).unwrap();
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let raw = g.tensor_bytes("token_embd.weight")?;
    let off = tok as usize * row_bytes;
    dequant_row(canon, &raw[off..off + row_bytes], &mut x);
    rms_norm(&mut x, None, c.rms_eps);
    let attn_scale = 1.0f32 / (hd as f32).sqrt();
    for l in 0..c.n_layer as usize {
        let attn_norm = dequant_vec(g, &format!("blk.{l}.attn_norm.weight"))?;
        let mut attn_inp = x.clone();
        rms_norm(&mut attn_inp, Some(&attn_norm), c.rms_eps);
        let mut q = matvec(g, &format!("blk.{l}.attn_q.weight"), &attn_inp)?;
        let mut k = matvec(g, &format!("blk.{l}.attn_k.weight"), &attn_inp)?;
        let v = matvec(g, &format!("blk.{l}.attn_v.weight"), &attn_inp)?;
        let qn = dequant_vec(g, &format!("blk.{l}.attn_q_norm.weight"))?;
        let kn = dequant_vec(g, &format!("blk.{l}.attn_k_norm.weight"))?;
        for ih in 0..nh { rms_norm(&mut q[ih * hd..(ih + 1) * hd], Some(&qn), c.rms_eps); }
        for ik in 0..nkv { rms_norm(&mut k[ik * hd..(ik + 1) * hd], Some(&kn), c.rms_eps); }
        if c.use_rope[l] {
            for ih in 0..nh { apply_rope_head(&mut q[ih * hd..(ih + 1) * hd], pos, c.rope_base); }
            for ik in 0..nkv { apply_rope_head(&mut k[ik * hd..(ik + 1) * hd], pos, c.rope_base); }
        }
        // Both GPU attention paths read back a packed F16 KV cache.
        let cache_row = |row: Vec<f32>| row.into_iter().map(|x| half::f16::from_f32(x).to_f32()).collect();
        st.k_cache[l].push(cache_row(k));
        st.v_cache[l].push(cache_row(v));
        let t_start = if c.is_swa[l] && pos + 1 > c.n_swa as usize { pos + 1 - c.n_swa as usize } else { 0 };
        let mut attn_out = vec![0.0f32; nh * hd];
        for ih in 0..nh {
            let ik = ih / gqa;
            let mut scores = Vec::new();
            let mut m = f32::NEG_INFINITY;
            for t in t_start..=pos {
                let kt = &st.k_cache[l][t][ik * hd..(ik + 1) * hd];
                let mut dot = 0.0f64;
                for d in 0..hd {
                    let (qv, kv) = (q[ih * hd + d], kt[d]);
                    let (qv, kv) = if prefill_tc { (bf(qv), bf(kv)) } else { (qv, kv) };
                    dot += (qv as f64) * (kv as f64);
                }
                let s = (dot as f32) * attn_scale;
                if s > m { m = s; }
                scores.push(s);
            }
            let out = &mut attn_out[ih * hd..(ih + 1) * hd];
            if prefill_tc {
                // Single-split Tensor Core prefill rounds P and V before PV,
                // but uses unrounded probabilities for the softmax denominator.
                // The 32-key tiles begin at the CTA's earliest visible key.
                let group_rows = 128 / gqa;
                let q0 = pos / group_rows * group_rows;
                let k0 = if c.is_swa[l] { (q0 + 1).saturating_sub(c.n_swa as usize) } else { 0 };
                let mut peak = f32::NEG_INFINITY;
                let mut sum = 0.0f32;
                for start in (k0..=pos).step_by(32) {
                    let end = (start + 32).min(pos + 1);
                    let first = start.max(t_start);
                    if first >= end { continue; }
                    let tile = &scores[first - t_start..end - t_start];
                    let next = tile.iter().copied().fold(peak, f32::max);
                    let alpha = (peak - next).exp();
                    peak = next;
                    sum *= alpha;
                    for v in out.iter_mut() { *v *= alpha; }
                    for (i, &score) in tile.iter().enumerate() {
                        let p = (score - peak).exp();
                        sum += p;
                        let vt = &st.v_cache[l][first + i][ik * hd..(ik + 1) * hd];
                        for d in 0..hd { out[d] += bf(p) * bf(vt[d]); }
                    }
                }
                for v in out { *v = bf(*v / sum); }
            } else {
                let mut sum = 0.0f64;
                for s in &mut scores { let e = (*s - m).exp(); *s = e; sum += e as f64; }
                let inv = (1.0 / sum) as f32;
                for (idx, t) in (t_start..=pos).enumerate() {
                    let w = scores[idx] * inv;
                    let vt = &st.v_cache[l][t][ik * hd..(ik + 1) * hd];
                    for d in 0..hd { out[d] += w * vt[d]; }
                }
            }
        }
        let gate = matvec(g, &format!("blk.{l}.attn_gate.weight"), &attn_inp)?;
        for i in 0..attn_out.len() {
            attn_out[i] *= 1.0f32 / (1.0f32 + (-gate[i]).exp());
        }
        let mut o = matvec(g, &format!("blk.{l}.attn_output.weight"), &attn_out)?;
        let post_attn = dequant_vec(g, &format!("blk.{l}.post_attention_norm.weight"))?;
        rms_norm(&mut o, Some(&post_attn), c.post_norm_eps);
        for i in 0..h { x[i] += o[i]; }
        let ffn_norm = dequant_vec(g, &format!("blk.{l}.ffn_norm.weight"))?;
        let mut ffn_in = x.clone();
        rms_norm(&mut ffn_in, Some(&ffn_norm), c.rms_eps);
        let fg = matvec(g, &format!("blk.{l}.ffn_gate.weight"), &ffn_in)?;
        let fu = matvec(g, &format!("blk.{l}.ffn_up.weight"), &ffn_in)?;
        let mut fmid = vec![0.0f32; fg.len()];
        for i in 0..fg.len() {
            let silu = fg[i] / (1.0f32 + (-fg[i]).exp());
            fmid[i] = silu * fu[i];
        }
        let mut ffn_out = matvec(g, &format!("blk.{l}.ffn_down.weight"), &fmid)?;
        let post_ffn = dequant_vec(g, &format!("blk.{l}.post_ffw_norm.weight"))?;
        rms_norm(&mut ffn_out, Some(&post_ffn), c.post_norm_eps);
        for i in 0..h { x[i] += ffn_out[i]; }
    }
    let out_norm = dequant_vec(g, "output_norm.weight")?;
    rms_norm(&mut x, Some(&out_norm), c.rms_eps);
    let mut logits = matvec(g, "output.weight", &x)?;
    for v in &mut logits {
        *v *= c.logit_scale;
        let cap = c.final_logit_softcapping;
        if cap > 0.0 { *v = (*v / cap).tanh() * cap; }
    }
    Ok(logits)
}

/// Opt-in real-checkpoint regression for the documented TP=1 code prompt.
/// Requires the model, its prebuilt sidecar and the sibling DFlash-2 GGUF.
#[test]
#[ignore = "set GLIMMER_TEST_GGUF to the Muse Glimmer 1.5 30B Q4_K GGUF"]
fn glimmer_dflash_reset_parity() -> Result<()> {
    let Some(path) = std::env::var_os("GLIMMER_TEST_GGUF") else { return Ok(()) };
    let path = Path::new(&path);
    let draft = cuda::glimmer_q4k::discover_glimmer_dflash(path, None)
        .ok_or_else(|| anyhow::anyhow!("missing sibling DFlash-2 GGUF"))?;
    init()?;
    let ord = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let g = Arc::new(Gguf::open(path)?);
    let sc = sidecar::Sidecar::open(&path.with_extension("qsc"))?;
    let tokenizer = tokenizer::Tokenizer::from_gguf(&g)?;
    let mut prompt = vec![g.meta.get_u32("tokenizer.ggml.bos_token_id").unwrap()];
    prompt.extend(tokenizer.encode(concat!(
        "Write a complete Python implementation of a binary search tree with insert, delete, ",
        "search, and in-order traversal methods. Include type hints and docstrings. ",
        "Then explain the time complexity of each operation.",
    ))?);
    let mut engine = GlimmerQ4kCuda::open(Device::get(ord)?, g, &sc, 8192, 512, None)?;
    let generate = |engine: &mut GlimmerQ4kCuda| -> Result<_> {
        engine.reset()?;
        let mut ids = Vec::new();
        let stats = engine.generate_stream(&prompt, 512, None, &mut |id| {
            ids.push(id);
            true
        })?;
        assert_eq!(ids.len(), 512);
        Ok((ids, stats.rounds, stats.accepted))
    };
    let (greedy, _, _) = generate(&mut engine)?;
    engine.attach_dflash(&draft)?;
    let first = generate(&mut engine)?;
    assert_eq!(first.0, greedy);
    assert!(first.2 > 0);
    // The first generation changes the shortlist. Reset must restore both
    // token IDs and weights, not merely rewind the target KV position.
    assert_eq!(generate(&mut engine)?, first);

    // Depth-seeded T=0.7 DFlash-2 Tree-16 verification on TP=1 must draft, accept, and replay identically.
    let scfg = cuda::CudaSampleCfg { temp: 0.7, top_k: 40, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };
    let run_sampled = |eng: &mut GlimmerQ4kCuda| -> Result<(Vec<u32>, usize)> {
        eng.reset()?;
        let mut ids = Vec::new();
        let st = eng.generate_stream(&prompt, 128, Some((&scfg, 42)), &mut |id| {
            ids.push(id);
            id != 200001
        })?;
        assert!(st.drafted > 0, "expected T>0 DFlash-2 drafting on GlimmerQ4kCuda");
        Ok((ids, st.accepted))
    };
    let (s1, acc1) = run_sampled(&mut engine)?;
    let (s2, acc2) = run_sampled(&mut engine)?;
    assert_eq!(s1, s2, "T=0.7 DFlash-2 Tree-16 must replay deterministically after reset");
    assert!(acc1 > 0 && acc2 > 0, "expected positive T=0.7 tree acceptance");
    Ok(())
}

#[test]
fn glimmer_toy_parity() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() { return Ok(()); }
    init()?;
    let dir = tempfile::tempdir()?;
    let model_path = dir.path().join("toy-glimmer.gguf");
    let quant = if std::env::var("GLIMMER_TOY_Q8").map(|v| v == "1").unwrap_or(false) {
        TOY_Q8
    } else if std::env::var("GLIMMER_TOY_Q4K").map(|v| v == "1").unwrap_or(false) {
        TOY_Q4K
    } else {
        TOY_F32
    };
    let h: usize = std::env::var("GLIMMER_TOY_H").ok().and_then(|s| s.parse().ok()).unwrap_or(512);
    let nl: usize = std::env::var("GLIMMER_TOY_L").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
    build_toy_glimmer(&model_path, quant, h, nl)?;
    let g = Arc::new(Gguf::open(&model_path)?);
    let sc_path = model_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let cfg = GlimmerCudaConfig::from_gguf(&g)?;
    let ord: usize = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(ord)?;
    // Keep the longest parity prefix in a single prefill launch so it
    // exercises a third 64-token tile and the split-K heuristic cutover.
    let mut eng = GlimmerQ4kCuda::open(dev, g.clone(), &sc, 256, 192, None)?;

    let toks = [1u32, 7, 19, 250];
    let mut cpu = CpuState { cfg: cfg.clone(), k_cache: vec![Vec::new(); cfg.n_layer as usize], v_cache: vec![Vec::new(); cfg.n_layer as usize] };
    let mut cpu_logits = Vec::new();
    for &t in &toks { cpu_logits = cpu_step(&g, &mut cpu, t, false)?; }

    eng.reset()?;
    let gpu = eng.prefill_logits(&toks, false)?;
    let max_abs = cpu_logits.iter().zip(gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let cpu_top = cpu_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    let gpu_top = gpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    eprintln!("prefill vs CPU: max_abs={max_abs:.6} cpu_top={:?} gpu_top={:?}", cpu_top, gpu_top);
    for i in 0..8 { eprintln!("  [{i}] cpu={:.5} gpu={:.5}", cpu_logits[i], gpu[i]); }

    eng.reset()?;
    let mut step_logits = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        let pos = eng.pos();
        let (_, l) = eng.step_logits(t, pos)?;
        step_logits = l;
        let _ = i;
    }
    let max_step = cpu_logits.iter().zip(step_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("step vs CPU: max_abs={max_step:.6}");
    for i in 0..8 { eprintln!("  [{i}] cpu={:.5} step={:.5}", cpu_logits[i], step_logits[i]); }
    assert!(max_abs < 5e-2, "prefill parity failed: {max_abs}");
    assert!(max_step < 5e-2, "step parity failed: {max_step}");

    // Exercise partial and full grouped verify tiles and the prefill cutover.
    // Compare the same prefix to the sequential oracle across the SWA boundary.
    let mut prefix = toks.to_vec();
    for len in [15, 16, 17, 32, 63, 64, 65, 129] {
        if len == 17 {
            // Above 16 the entire prefix uses single-split BF16 attention.
            for layer in cpu.k_cache.iter_mut().chain(&mut cpu.v_cache) { layer.clear(); }
            for &t in &prefix { cpu_step(&g, &mut cpu, t, true)?; }
        }
        while prefix.len() < len {
            let t = (prefix.len() * 37 % cfg.vocab_size as usize) as u32;
            cpu_logits = cpu_step(&g, &mut cpu, t, len > 16)?;
            prefix.push(t);
        }
        eng.reset()?;
        let logits = eng.prefill_logits(&prefix, false)?;
        assert_eq!(logits.len(), cpu_logits.len());
        let worst = cpu_logits.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("m={len} prefill max_abs={worst:.6}");
        for (i, (&expected, &actual)) in cpu_logits.iter().zip(&logits).enumerate() {
            assert!((expected - actual).abs() < 5e-2,
                "m={len}, logit {i}: CPU {expected}, GPU {actual}");
        }
    }
    Ok(())
}

/// Compare the overlapped projection/transport/norm path to a whole-buffer
/// FP8 collective on the same two ranks. Include the DFlash taps for every
/// row, not just the last-token logits. Run with `--ignored` on a GPU pair.
#[test]
#[ignore = "requires two CUDA devices"]
fn glimmer_tp_prefill_pipeline_parity() -> Result<()> {
    use cuda::glimmer_q4k::{GlimmerHead, GlimmerRank, GlimmerTpComm};
    use cuda::runtime::{Context, DeviceBuffer};

    init()?;
    let dir = tempfile::tempdir()?;
    let model = dir.path().join("tp-glimmer.gguf");
    let (h, chunk, layers) = (1024, 512, 2);
    build_toy_glimmer(&model, TOY_Q4K, h, layers)?;
    let g = Arc::new(Gguf::open(&model)?);
    let cfg = GlimmerCudaConfig::from_gguf(&g)?;
    let sc_path = model.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let first = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let devices = [Device::get(first)?, Device::get(first + 1)?];
    let ctxs = [Context::primary(&devices[0])?, Context::primary(&devices[1])?];
    let comm = GlimmerTpComm::open(&ctxs, h * 16, h * chunk, 64)?;
    let mut ranks = Vec::new();
    for (r, dev) in devices.into_iter().enumerate() {
        let sc = sidecar::Sidecar::open(&sc_path)?;
        let mut rank = GlimmerRank::open(
            dev, g.clone(), &sc, cfg.clone(), cfg.shard(r, 2)?, chunk, chunk,
            Some(comm.endpoints[r].clone()), 0,
        )?;
        let taps = DeviceBuffer::alloc(&rank.ctx, chunk * h * layers * 2)?;
        rank.set_dflash_taps(taps.ptr(), vec![1, 2]);
        ranks.push((rank, taps));
    }
    for m in [256, 385, 512] {
        let ids: Vec<u32> = (0..m).map(|i| (i * 37 % 257) as u32).collect();
        let mut run = |min_bytes: usize, sentinel: u8| -> Result<Vec<_>> {
            std::thread::scope(|scope| {
                let mut jobs = Vec::new();
                for (rank, taps) in &mut ranks {
                    let ids = &ids;
                    jobs.push(scope.spawn(move || -> Result<_> {
                        rank.tp.as_mut().unwrap().dma_min_bytes = min_bytes;
                        let mut bytes = vec![sentinel; m * h * layers * 2];
                        taps.write(0, &bytes)?;
                        rank.prefill_chunk(ids, 0, GlimmerHead::LastLogits, true)?;
                        taps.read(0, &mut bytes)?;
                        Ok((bytes, rank.read_local_logits(1)?))
                    }));
                }
                jobs.into_iter().map(|job| job.join().unwrap()).collect()
            })
        };
        // Only the unsliced payload meets this threshold; both cases use FP8.
        let serial = run(m * h * 2, 0xaa)?;
        let piped = run(1, 0x55)?;
        for (r, (a, b)) in serial.iter().zip(&piped).enumerate() {
            assert!(a.0 == b.0, "rank {r}, m={m}: DFlash tap mismatch");
            assert_eq!(a.1, b.1, "rank {r}, m={m}: logits mismatch");
        }
    }
    Ok(())
}

// Exercise the 6656-wide fast path and the packed half-warp sums. Unit
// residuals and a zero projection make the pre-norm weights the output.
#[test]
fn glimmer_post_norm_half_warp_sums() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() { return Ok(()); }
    use cuda::params::GlimmerPostArgs;
    use cuda::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Stream};

    init()?;
    let ord = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(ord)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let n = 6656usize;
    let expected: Vec<i8> = (0..n).map(|i| match (i / 32) % 5 {
        0 => 0,
        1 => -127,
        2 => 127,
        3 if i % 32 < 16 => -127,
        3 => 127,
        _ if i % 32 == 0 => 127,
        _ => (((i * 73) % 255) as i16 - 127) as i8,
    }).collect();
    let weights: Vec<f32> = expected.iter().map(|&q| q as f32).collect();
    let alloc = |bytes| DeviceBuffer::alloc(&ctx, bytes);
    let residual = alloc(n * 4)?;
    residual.write(0, bytemuck::cast_slice(&vec![1.0f32; n]))?;
    let sub = alloc(n * 4)?;
    sub.zero()?;
    let pre = alloc(n * 4)?;
    pre.write(0, bytemuck::cast_slice(&weights))?;
    let bf = alloc(n * 2)?;
    let q8 = alloc(n)?;
    let ds = alloc(n / 16 * 8)?;
    let mut args = GlimmerPostArgs {
        sub_in: sub.ptr(), h: residual.ptr(), post_norm_w: pre.ptr(), pre_norm_w: pre.ptr(),
        out_bf16: bf.ptr(), out_q8: q8.ptr(), out_ds: ds.ptr(),
        m: 1, dim: n as i32, eps_post: 1e-5, eps_pre: 0.0, ..Default::default()
    };
    unsafe {
        kernels.launch("gl_post_norm_res_pre_norm_q8",
            &LaunchConfig::new([1, 1, 1], [512, 1, 1], &stream), &mut args)?;
    }
    stream.synchronize()?;
    let mut actual = vec![0i8; n];
    let mut scales = vec![[0f32; 2]; n / 16];
    q8.read(0, bytemuck::cast_slice_mut(&mut actual))?;
    ds.read(0, bytemuck::cast_slice_mut(&mut scales))?;
    for (i, block) in expected.chunks_exact(16).enumerate() {
        assert_eq!(block, &actual[i * 16..(i + 1) * 16], "Q8 block {i}");
        let d = if (i / 2) % 5 == 0 { 0.0 } else { 1.0 };
        assert_eq!(scales[i], [d, block.iter().map(|&q| q as f32).sum()], "DS block {i}");
    }
    Ok(())
}

// Isolate projection parity from the F16/BF16 attention rounding above.
// Compare the raw bytes, including each unreduced plane for uneven split-K.
#[test]
fn glimmer_prefill_tiles_match_imma32() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() { return Ok(()); }
    use cuda::params::QscLinearArgs;
    use cuda::runtime::{Context, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};

    init()?;
    let ord = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(ord)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if sm.cc_num() != 86 { return Ok(()); }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let (n, k, max_m) = (256usize, 1280usize, 193usize);
    let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
        let d = DeviceBuffer::alloc(&ctx, bytes.len())?;
        d.write(0, bytes)?;
        Ok(d)
    };
    let mut params = Vec::new();
    let mut codes = Vec::new();
    for i in 0..n * k / 256 {
        let block = q4k_block_bytes(i as u64 + 1);
        params.extend_from_slice(&block[..16]);
        codes.extend_from_slice(&block[16..]);
    }
    let codes = upload(&codes)?;
    let params = upload(&params)?;
    let mut uniform = Vec::new();
    let mut packed = Vec::new();
    for i in 0..(n * k / 256) as u32 {
        let min = (i % 32 * 2 + 1) as u8;
        let d = (i * 19) % 8192;
        let bias = (i * 23) % 8192;
        uniform.extend((0x1000 + d as u16).to_le_bytes());
        uniform.extend((bias as u16).to_le_bytes());
        uniform.extend([1; 4]);
        uniform.extend([min | ((min >> 4) << 6); 4]);
        uniform.extend([(min << 4) | 1; 4]);
        packed.extend((d | (bias << 13) | ((i % 32) << 27)).to_le_bytes());
    }
    let uniform = upload(&uniform)?;
    let packed = upload(&packed)?;
    let x: Vec<i8> = (0..max_m * k).map(|i| ((i * 37) % 255) as i8).collect();
    let mut ds = Vec::new();
    for (i, chunk) in x.chunks_exact(16).enumerate() {
        let d = (1 + (i / 2) % 31) as f32 * 0.001;
        ds.extend([d, d * chunk.iter().map(|&q| q as f32).sum::<f32>()]);
    }
    let x = upload(bytemuck::cast_slice(&x))?;
    let ds = upload(bytemuck::cast_slice(&ds))?;
    for (m, split, mode) in [(17usize, 1usize, 0), (64, 1, 1), (65, 3, 1), (129, 1, 0), (193, 3, 0)] {
        let bytes = m * n * split * if split == 1 && mode == 0 { 2 } else { 4 };
        let run = |kernel: &str, tile: usize, sentinel: u8, params: &DeviceBuffer, fmt: i32| -> Result<Vec<u8>> {
            let mut data = vec![sentinel; bytes];
            let out = upload(&data)?;
            let mut args = QscLinearArgs {
                codes: codes.ptr(), params: params.ptr(), x: x.ptr(), x_q8_ds: ds.ptr(), out: out.ptr(),
                m: m as i32, n: n as i32, k: k as i32, fmt, x_is_q8: 1,
                mode: mode | ((split as i32) << 8), ..Default::default()
            };
            let grid = [m.div_ceil(tile) as u32, (n / 128) as u32, split as u32];
            unsafe { kernels.launch(kernel, &LaunchConfig::new(grid, [256, 1, 1], &stream), &mut args)?; }
            stream.synchronize()?;
            out.read(0, &mut data)?;
            Ok(data)
        };
        let generic = "qsc_gemm_imma32_q4k_tiled_128x128";
        let reference = run(generic, 128, 0xaa, &params, 5)?;
        let actual = run("gl_prefill_q4k_64x128", 64, 0x55, &params, 5)?;
        let diff = reference.iter().zip(&actual).position(|(a, b)| a != b);
        assert_eq!(diff, None, "first differing byte at m={m}, split={split}, mode={mode}");
        let reference = run(generic, 128, 0xaa, &uniform, 5)?;
        for (kernel, tile) in [(generic, 128), ("gl_prefill_q4k_compact_64x128", 64)] {
            let actual = run(kernel, tile, 0x55, &packed, -0x1001)?;
            let diff = reference.iter().zip(&actual).position(|(a, b)| a != b);
            assert_eq!(diff, None, "{kernel} compact m={m}, split={split}, mode={mode}");
        }
    }
    for m in [1usize, 7, 16] {
        let run = |compact: bool| -> Result<Vec<u8>> {
            let mut bytes = vec![if compact { 0xaa } else { 0x55 }; m * n * 2 * 4];
            let out = upload(&bytes)?;
            let mut args = cuda::params::GlimmerGemmArgs {
                codes: codes.ptr(), params: if compact { packed.ptr() } else { uniform.ptr() },
                x_q8: x.ptr(), x_ds: ds.ptr(), out: out.ptr(), partials: out.ptr(),
                n: n as i32, k: k as i32, m: m as i32, split_k: 2,
                out_is_bf16: 0, compact_base: if compact { 0x1001 } else { 0 },
            };
            let kernel = match (m, compact) {
                (1, _) => "gl_gemv_q4k_m1_tiled",
                (_, true) => "gl_gemm_q4k_m16_compact",
                _ => "gl_gemm_q4k_m16_tiled4",
            };
            let cfg = LaunchConfig::new([(n / 64) as u32, 2, 1], [128, 1, 1], &stream);
            unsafe { kernels.launch(kernel, &cfg, &mut args)?; }
            stream.synchronize()?;
            out.read(0, &mut bytes)?;
            Ok(bytes)
        };
        let (reference, actual) = (run(false)?, run(true)?);
        let diff = reference.iter().zip(&actual).position(|(a, b)| a != b);
        assert_eq!(diff, None, "compact split planes at m={m}");
    }
    Ok(())
}

/// Build a synthetic canonical `Q8_0` matrix (`rows x cols`, `cols % 64 == 0`) on device.
fn q8_weight(
    ctx: &cuda::runtime::Context,
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<cuda::qsc_cuda::QscLinear> {
    let mut codes = Vec::with_capacity(rows * cols);
    let mut params = Vec::with_capacity(rows * cols / 32 * 2);
    let n_blocks = rows * cols / 32;
    for i in 0..n_blocks {
        let b = q8_0_block_bytes(seed.wrapping_mul(977).wrapping_add(i as u64));
        params.extend_from_slice(&b[..2]);
        codes.extend_from_slice(&b[2..]);
    }
    Ok(cuda::qsc_cuda::QscLinear::from_host_streams(
        ctx,
        Canonical::Q8,
        &codes,
        &params,
        rows,
        cols,
        None,
    )?)
}

/// Kernel-level `M <= 16` verify GEMM check + micro-benchmark for the canonical `Q8_0`
/// Split-K path against the current split-free dispatch, at the real 52-layer Glimmer
/// shapes (`H = 6656`, `FF = 19968`) sharded at `TP = 2` and `TP = 4`.
#[test]
#[ignore = "GPU kernel micro-benchmark"]
fn glimmer_q8_verify_splitk_bench() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() { return Ok(()); }
    use cuda::runtime::{Context, DeviceBuffer, Kernels, Sm, Stream};
    init()?;
    let ord: usize = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(ord)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_imma_s8() { return Ok(()); }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let smc = kernels.sm_count as usize;
    eprintln!("sm_86={} SMs={smc}", sm.cc_num() == 86);

    let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
        let d = DeviceBuffer::alloc(&ctx, bytes.len())?;
        d.write(0, bytes)?;
        Ok(d)
    };
    let shapes: [(usize, usize, &str); 10] = [
        (512, 1024, "toy H=1024 q/gate"),
        (1024, 512, "toy H=1024 out/down"),
        (128, 1024, "toy H=1024 k/v"),
        (512, 512, "toy H=512 q/gate"),
        (2048, 6656, "attn_q/gate TP=2"),
        (1024, 6656, "attn_q/gate TP=4"),
        (128, 6656, "attn_k/v TP=2/4"),
        (6656, 6656, "attn_output / ffn_down TP=2"),
        (9984, 6656, "ffn_gate/up TP=2"),
        (4992, 6656, "ffn_gate/up TP=4"),
    ];
    let ms_list: Vec<usize> = std::env::var("GLIMMER_BENCH_M")
        .ok()
        .map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect())
        .unwrap_or_else(|| vec![16]);
    let iters: usize = std::env::var("GLIMMER_BENCH_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(50);
    let partials = DeviceBuffer::alloc(&ctx, 64 << 20)?;

    for m in ms_list {
    for (n, k, label) in shapes {
        let w = q8_weight(&ctx, n, k, 7)?;
        let x: Vec<i8> = (0..m * k).map(|i| ((i * 31 + 7) % 255) as i8).collect();
        let mut ds = Vec::new();
        for (i, chunk) in x.chunks_exact(16).enumerate() {
            let d = (1 + (i / 2) % 31) as f32 * 0.001;
            ds.extend([d, d * chunk.iter().map(|&q| q as f32).sum::<f32>()]);
        }
        let x = upload(bytemuck::cast_slice(&x))?;
        let ds = upload(bytemuck::cast_slice(&ds))?;
        let out = upload(&vec![0u8; m * n * 2])?;

        let run = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            for _ in 0..5 { f()?; }
            stream.synchronize()?;
            let t = std::time::Instant::now();
            for _ in 0..iters { f()?; }
            stream.synchronize()?;
            Ok(t.elapsed().as_secs_f64() * 1000.0 / iters as f64)
        };

        // Reference: the current split-free dispatch (`_m16_tc` when rows >= 1024,
        // `m16_coal` when rows >= 256, sub-warp GEMV otherwise).
        let base_ms = run(&|| {
            w.launch_prequant(&kernels, &stream, 0, x.ptr(), ds.ptr(), out.ptr(), m, 0, 0.0, 0)
        })?;
        let mut base_out = vec![0u8; m * n * 2];
        out.read(0, &mut base_out)?;

        let mut line = format!("{n:>5}x{k} {label:<28} m={m} base={base_ms:7.3} ms");
        let splits: &[usize] = if m <= 16 { &[2, 4, 8, 16, 24, 32] } else { &[2, 4, 8] };
        for &split in splits {
            if split > k / 128 { continue; }
            let ms = run(&|| {
                let _ = w.launch_verify_splitk(
                    &kernels, &stream, x.ptr(), ds.ptr(), out.ptr(), 0, partials.ptr(), m, split,
                )?;
                Ok(())
            })?;
            let mut got = vec![0u8; m * n * 2];
            out.read(0, &mut got)?;
            // BF16 outputs must agree closely between the two kernels/split trees.
            let mut max_rel = 0.0f32;
            for (a, b) in base_out.chunks_exact(2).zip(got.chunks_exact(2)) {
                let fa = half::bf16::from_bits(u16::from_le_bytes([a[0], a[1]])).to_f32();
                let fb = half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
                let denom = fa.abs().max(fb.abs()).max(1e-3);
                max_rel = max_rel.max((fa - fb).abs() / denom);
            }
            line.push_str(&format!(" | sk{split}={ms:7.3} ({:.2}x)", base_ms / ms));
            assert!(max_rel < 5e-2, "{label} n={n} split={split}: max_rel={max_rel}");
            if split == 4 { line.push_str(&format!(" rel={max_rel:.4}")); }
        }
        eprintln!("{line}");
        // Prefill (`m > 16`): the split-free `launch_prequant` vs `try_launch_prefill_splitk`.
        if m > 16 {
            let base_ms = run(&|| {
                w.launch_prequant(&kernels, &stream, 0, x.ptr(), ds.ptr(), out.ptr(), m, 0, 0.0, 0)
            })?;
            let mut line = format!("  prefill {n:>5}x{k} {label:<28} m={m} base={base_ms:7.3} ms");
            for split in [2usize, 4, 8] {
                let ms = run(&|| {
                    let _ = w.try_launch_prefill_splitk(
                        &kernels, &stream, x.ptr(), ds.ptr(), out.ptr(), m, 0,
                        partials.ptr(), 64 << 20, split,
                    )?;
                    Ok(())
                })?;
                line.push_str(&format!(" | sk{split}={ms:7.3} ({:.2}x)", base_ms / ms));
            }
            eprintln!("{line}");
        }
    }
    }
    Ok(())
}

/// `M = 1` decode: the narrow `attn_k` / `attn_v` shards (128 rows) fall out of the
/// 2-row/warp GEMV into the sub-warp kernel; `try_launch_m1_splitk` should beat it.
#[test]
#[ignore = "GPU kernel micro-benchmark"]
fn glimmer_q8_m1_splitk_bench() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() { return Ok(()); }
    use cuda::runtime::{Context, DeviceBuffer, Kernels, Sm, Stream};
    init()?;
    let ord: usize = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(ord)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_imma_s8() { return Ok(()); }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    eprintln!("sm_86={} SMs={}", sm.cc_num() == 86, kernels.sm_count);

    let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
        let d = DeviceBuffer::alloc(&ctx, bytes.len())?;
        d.write(0, bytes)?;
        Ok(d)
    };
    let iters: usize = std::env::var("GLIMMER_BENCH_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(200);
    let partials = DeviceBuffer::alloc(&ctx, 64 << 20)?;
    for (n, k, label) in [
        (128usize, 6656usize, "attn_k/v TP=2/4"),
        (256, 6656, "256-row TP=2"),
        (512, 6656, "512-row"),
        (2048, 6656, "attn_q/gate TP=2 (control)"),
    ] {
        let w = q8_weight(&ctx, n, k, 11)?;
        let x: Vec<i8> = (0..k).map(|i| ((i * 19 + 3) % 255) as i8).collect();
        let mut ds = Vec::new();
        for (i, chunk) in x.chunks_exact(16).enumerate() {
            let d = (1 + (i / 2) % 31) as f32 * 0.001;
            ds.extend([d, d * chunk.iter().map(|&q| q as f32).sum::<f32>()]);
        }
        let x = upload(bytemuck::cast_slice(&x))?;
        let ds = upload(bytemuck::cast_slice(&ds))?;
        let out = upload(&vec![0u8; n * 4])?;
        let run = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            for _ in 0..10 { f()?; }
            stream.synchronize()?;
            let t = std::time::Instant::now();
            for _ in 0..iters { f()?; }
            stream.synchronize()?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / iters as f64)
        };
        let base_us = run(&|| {
            w.launch_prequant(&kernels, &stream, 0, x.ptr(), ds.ptr(), out.ptr(), 1, 0, 0.0, 0)
        })?;
        let mut line = format!("{n:>5}x{k} {label:<28} m=1 base={base_us:7.2} us");
        for split in [2usize, 3, 4, 6, 8, 12, 16, 24, 32] {
            let us = run(&|| {
                let ok = w.try_launch_m1_splitk(
                    &kernels, &stream, 0, x.ptr(), ds.ptr(), partials.ptr(), split,
                )?;
                if !ok { return Ok(()); }
                let mut ra = cuda::params::QscSplitKReduceArgs {
                    partials: partials.ptr(),
                    out: out.ptr(),
                    total_elems: n as i32,
                    split_k: split as i32,
                    mode: 0,
                    unpadded_n: 0,
                    n: n as i32,
                    softcap: 0.0,
                };
                unsafe {
                    kernels.launch(
                        "qsc_splitk_reduce_f32",
                        &cuda::runtime::LaunchConfig::new([(n as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream),
                        &mut ra,
                    )?;
                }
                Ok(())
            })?;
            line.push_str(&format!(" | sk{split}={us:6.2} ({:.2}x)", base_us / us));
        }
        eprintln!("{line}");
    }
    Ok(())
}

#[test]
fn glimmer_q4k_mm_tp1_and_tp2_parity() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    use cuda::glimmer_q4k::TpNGlimmer;
    use cuda::GlimmerCuda;
    use model::vision::{EncodedImage, InputSegment};

    init()?;
    let tmp = std::env::temp_dir().join(format!("toy_glimmer_mm_{}.gguf", std::process::id()));
    let qsc = tmp.with_extension("qsc");
    let h = 512usize;
    let n_layer = 2usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let n_ff = 512usize;
    let vocab = 256usize;
    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "muse-glimmer"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Glimmer-MM"));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.block_count", n_layer as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.embedding_length", h as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count", n_head as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", n_kv as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.rope.freq_base_swa", 500000.0));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.logit_scale", 0.25));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", 20.0));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", 16));
    kv!(put_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &[true, false]));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.context_length", 1024));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2));

    let mut tensors = Vec::new();
    let push_t = |tensors: &mut Vec<TensorDef>, name: &str, dims: Vec<u64>, seed: u64, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        if dims.len() == 2 && (dims[0] as usize) % 256 == 0 {
            let n_blocks = ne / 256;
            let mut bytes = Vec::with_capacity(n_blocks * 144);
            for blk in 0..n_blocks {
                bytes.extend_from_slice(&q4k_block_bytes(seed.wrapping_mul(131).wrapping_add(blk as u64)));
            }
            tensors.push(TensorDef { name: name.into(), dims, ty: 12, bytes });
        } else {
            let vals = gen_f32(ne, seed, scale);
            let mut bytes = Vec::with_capacity(ne * 4);
            for v in vals { bytes.extend_from_slice(&v.to_le_bytes()); }
            tensors.push(TensorDef { name: name.into(), dims, ty: 0, bytes });
        }
    };
    let qd = (n_head * hd) as u64;
    let kvd = (n_kv * hd) as u64;
    push_t(&mut tensors, "token_embd.weight", vec![h as u64, vocab as u64], 11, 0.5);
    push_t(&mut tensors, "output.weight", vec![h as u64, vocab as u64], 12, 0.1);
    push_t(&mut tensors, "output_norm.weight", vec![h as u64], 13, 1.0);
    for l in 0..n_layer {
        let s = 100 + l as u64 * 40;
        push_t(&mut tensors, &format!("blk.{l}.attn_q.weight"), vec![h as u64, qd], s + 1, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_k.weight"), vec![h as u64, kvd], s + 2, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_v.weight"), vec![h as u64, kvd], s + 3, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_gate.weight"), vec![h as u64, qd], s + 4, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_output.weight"), vec![qd, h as u64], s + 5, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_gate.weight"), vec![h as u64, n_ff as u64], s + 6, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_up.weight"), vec![h as u64, n_ff as u64], s + 7, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_down.weight"), vec![n_ff as u64, h as u64], s + 8, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_norm.weight"), vec![h as u64], s + 9, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.post_attention_norm.weight"), vec![h as u64], s + 10, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.ffn_norm.weight"), vec![h as u64], s + 11, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.post_ffw_norm.weight"), vec![h as u64], s + 12, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.attn_q_norm.weight"), vec![hd as u64], s + 13, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.attn_k_norm.weight"), vec![hd as u64], s + 14, 1.0);
    }
    write_gguf(&tmp, &kv, n_kv_cnt, &tensors)?;
    let g = Arc::new(Gguf::open(&tmp)?);
    sidecar::build(&g, &qsc, 4096)?;
    let sc = sidecar::Sidecar::open(&qsc)?;

    // 12 text tokens + 8 image tokens + 5 text tokens = 25 tokens (crosses chunk=16 boundary inside image!).
    let img = EncodedImage {
        n_tokens: 8,
        nx: 4,
        ny: 2,
        is_mrope: false,
        embds: gen_f32(8 * h, 777, 0.8),
        encode_ms: 0.0,
    };
    let segs = [
        InputSegment::Text(&[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45]),
        InputSegment::Image(&img),
        InputSegment::Text(&[50, 55, 60, 65, 70]),
    ];

    // 1. Reference general GlimmerCuda (W4A16, chunk=64)
    let mut ref_eng = GlimmerCuda::open_default(&g, &sc, 128, 64, false, None, 1, Some(0))?;
    let (ref_logits, ref_cached) = ref_eng.eval_logits_mm(&segs)?;
    assert_eq!(ref_cached, 0);

    // 2. Tiled GlimmerQ4kCuda TP=1 single-chunk (chunk=64) vs split-chunk (chunk=16, splits image across chunks 0 & 1)
    let mut q4k_c64 = GlimmerQ4kCuda::open(Device::get(0)?, g.clone(), &sc, 128, 64, None)?;
    let (c64_logits, c64_cached) = q4k_c64.eval_logits_mm(&segs)?;
    assert_eq!(c64_cached, 0);
    let dot: f64 = ref_logits.iter().zip(&c64_logits).map(|(&a, &b)| a as f64 * b as f64).sum();
    let n_ref: f64 = ref_logits.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
    let n_c64: f64 = c64_logits.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
    let cos_ref = dot / (n_ref * n_c64);
    eprintln!("GlimmerQ4kCuda (W4A8) vs GlimmerCuda (W4A16) eval_logits_mm cosine={cos_ref:.6}");
    assert!(cos_ref > 0.99, "GlimmerQ4kCuda vs GlimmerCuda cosine={cos_ref:.6}");

    let mut q4k_tp1 = GlimmerQ4kCuda::open(Device::get(0)?, g.clone(), &sc, 128, 16, None)?;
    let (tp1_logits, tp1_cached) = q4k_tp1.eval_logits_mm(&segs)?;
    assert_eq!(tp1_cached, 0);
    let max_diff_chunk = c64_logits.iter().zip(&tp1_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("GlimmerQ4kCuda chunk=16 vs chunk=64 eval_logits_mm max_diff={max_diff_chunk:.6}");
    assert!(max_diff_chunk < 0.12, "GlimmerQ4kCuda chunk=16 vs chunk=64 diff={max_diff_chunk:.5}");
    let (c64_toks, _) = q4k_c64.chat_stream_mm(&segs, 8, None, &mut |_| true)?;
    let (tp1_toks, _) = q4k_tp1.chat_stream_mm(&segs, 8, None, &mut |_| true)?;
    assert_eq!(tp1_toks, c64_toks, "GlimmerQ4kCuda chunk=16 vs chunk=64 chat_stream_mm mismatch");

    // 2b. Multimodal prefix KV reuse parity (same image + different suffix, and different image collision guard)
    let segs_b = [
        InputSegment::Text(&[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45]),
        InputSegment::Image(&img),
        InputSegment::Text(&[80, 85, 90, 95, 100]),
    ];
    let (warm_b, hit_b) = q4k_c64.eval_logits_mm(&segs_b)?;
    assert_eq!(hit_b, 20, "expected full 12 text + 8 image prefix hit on TP=1");
    q4k_c64.reset()?;
    let (cold_b, hit_cold) = q4k_c64.eval_logits_mm(&segs_b)?;
    assert_eq!(hit_cold, 0);
    let reuse_diff = warm_b.iter().zip(&cold_b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("GlimmerQ4kCuda TP=1 mm prefix-reuse vs cold max_diff={reuse_diff:.6} (hit={hit_b})");
    assert!(reuse_diff < 5e-2, "TP=1 mm prefix reuse diff={reuse_diff:.6}");

    let img_other = EncodedImage {
        n_tokens: 8,
        nx: 4,
        ny: 2,
        is_mrope: false,
        embds: gen_f32(8 * h, 999, 0.8),
        encode_ms: 0.0,
    };
    let segs_other = [
        InputSegment::Text(&[1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45]),
        InputSegment::Image(&img_other),
        InputSegment::Text(&[80, 85, 90, 95, 100]),
    ];
    let (_, hit_other) = q4k_c64.eval_logits_mm(&segs_other)?;
    assert_eq!(hit_other, 12, "different image must not match previous image rows");

    // 3. TpNGlimmer TP=2 with chunk=16 (if >= 2 GPUs)
    if Device::count()? >= 2 {
        let mut q4k_tp2 = TpNGlimmer::open(vec![Device::get(0)?, Device::get(1)?], g.clone(), &qsc, 128, 16, None)?;
        let (tp2_logits, tp2_cached) = q4k_tp2.eval_logits_mm(&segs)?;
        assert_eq!(tp2_cached, 0);
        let max_diff_tp2 = tp1_logits.iter().zip(&tp2_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("TpNGlimmer TP=2 vs TP=1 eval_logits_mm max_diff={max_diff_tp2:.6}");
        assert!(max_diff_tp2 < 0.1, "TpNGlimmer TP=2 eval_logits_mm diff={max_diff_tp2:.5} vs TP=1");
        let (tp2_toks, _) = q4k_tp2.chat_stream_mm(&segs, 8, None, &mut |_| true)?;
        assert_eq!(tp2_toks, tp1_toks, "TpNGlimmer TP=2 chat_stream_mm mismatch vs TP=1");

        // TP=2 multimodal prefix KV reuse
        let (tp2_warm_b, tp2_hit_b) = q4k_tp2.eval_logits_mm(&segs_b)?;
        assert_eq!(tp2_hit_b, 20, "expected full 12 text + 8 image prefix hit on TP=2");
        q4k_tp2.reset()?;
        let (tp2_cold_b, _) = q4k_tp2.eval_logits_mm(&segs_b)?;
        let tp2_reuse_diff = tp2_warm_b.iter().zip(&tp2_cold_b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("TpNGlimmer TP=2 mm prefix-reuse vs cold max_diff={tp2_reuse_diff:.6} (hit={tp2_hit_b})");
        assert!(tp2_reuse_diff < 5e-2, "TP=2 mm prefix reuse diff={tp2_reuse_diff:.6}");
    }

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&qsc);
    Ok(())
}

#[test]
fn glimmer_q4k_eval_logits_batch_tp1_and_tp2_parity() -> Result<()> {
    use cuda::glimmer_q4k::TpNGlimmer;
    if init().is_err() {
        eprintln!("no CUDA driver; skipping glimmer_q4k_eval_logits_batch_tp1_and_tp2_parity");
        return Ok(());
    }
    let n_dev = Device::count().unwrap_or(0);
    if n_dev == 0 {
        eprintln!("no CUDA GPU; skipping glimmer_q4k_eval_logits_batch_tp1_and_tp2_parity");
        return Ok(());
    }
    let tmp = std::env::temp_dir().join(format!("glimmer_q4k_seg_batch_{}.gguf", std::process::id()));
    let qsc = tmp.with_extension("qsc");
    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&qsc);

    let h = 512usize;
    let n_layer = 2usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let n_ff = 512usize;
    let vocab = 256usize;
    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "muse-glimmer"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Glimmer-SegBatch"));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.block_count", n_layer as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.embedding_length", h as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count", n_head as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", n_kv as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.rope.freq_base_swa", 500000.0));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.logit_scale", 0.25));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", 20.0));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", 16));
    kv!(put_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &[true, false]));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.context_length", 1024));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2));

    let mut tensors = Vec::new();
    let push_t = |tensors: &mut Vec<TensorDef>, name: &str, dims: Vec<u64>, seed: u64, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        if dims.len() == 2 && (dims[0] as usize) % 256 == 0 {
            let n_blocks = ne / 256;
            let mut bytes = Vec::with_capacity(n_blocks * 144);
            for blk in 0..n_blocks {
                bytes.extend_from_slice(&q4k_block_bytes(seed.wrapping_mul(131).wrapping_add(blk as u64)));
            }
            tensors.push(TensorDef { name: name.into(), dims, ty: 12, bytes });
        } else {
            let vals = gen_f32(ne, seed, scale);
            let mut bytes = Vec::with_capacity(ne * 4);
            for v in vals { bytes.extend_from_slice(&v.to_le_bytes()); }
            tensors.push(TensorDef { name: name.into(), dims, ty: 0, bytes });
        }
    };
    let qd = (n_head * hd) as u64;
    let kvd = (n_kv * hd) as u64;
    push_t(&mut tensors, "token_embd.weight", vec![h as u64, vocab as u64], 11, 0.5);
    push_t(&mut tensors, "output.weight", vec![h as u64, vocab as u64], 12, 0.1);
    push_t(&mut tensors, "output_norm.weight", vec![h as u64], 13, 1.0);
    for l in 0..n_layer {
        let s = 100 + l as u64 * 40;
        push_t(&mut tensors, &format!("blk.{l}.attn_q.weight"), vec![h as u64, qd], s + 1, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_k.weight"), vec![h as u64, kvd], s + 2, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_v.weight"), vec![h as u64, kvd], s + 3, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_gate.weight"), vec![h as u64, qd], s + 4, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_output.weight"), vec![qd, h as u64], s + 5, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_gate.weight"), vec![h as u64, n_ff as u64], s + 6, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_up.weight"), vec![h as u64, n_ff as u64], s + 7, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_down.weight"), vec![n_ff as u64, h as u64], s + 8, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_norm.weight"), vec![h as u64], s + 9, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.post_attention_norm.weight"), vec![h as u64], s + 10, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.ffn_norm.weight"), vec![h as u64], s + 11, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.post_ffw_norm.weight"), vec![h as u64], s + 12, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.attn_q_norm.weight"), vec![hd as u64], s + 13, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.attn_k_norm.weight"), vec![hd as u64], s + 14, 1.0);
    }
    write_gguf(&tmp, &kv, n_kv_cnt, &tensors)?;
    let g = Arc::new(Gguf::open(&tmp)?);
    sidecar::build(&g, &qsc, 4096)?;
    let sc = sidecar::Sidecar::open(&qsc)?;

    // Prefix > n_swa (=16) so SWA ring wrap is exercised!
    let prefix: Vec<u32> = (0..24u32).map(|i| 1 + (i * 13) % 240).collect();
    let s0: Vec<u32> = vec![10, 20, 30];
    let s1: Vec<u32> = vec![40, 50, 60, 70, 80, 90, 100, 110, 120];
    let s2: Vec<u32> = vec![130];
    let s3: Vec<u32> = vec![140, 150, 160, 170, 180];
    let s4: Vec<u32> = vec![190, 200, 210, 220, 230, 240, 5, 15, 25, 35, 45];
    let suffixes: Vec<&[u32]> = vec![&s0, &s1, &s2, &s3, &s4];
    let rev_suffixes: Vec<&[u32]> = suffixes.iter().rev().copied().collect();

    // 1. TP=1: sequential reference vs segmented batch + order invariance + prefix immutability + edge cases
    {
        let mut eng = GlimmerQ4kCuda::open(Device::get(0)?, g.clone(), &sc, 128, 64, None)?;
        let mut seq_ref = Vec::with_capacity(suffixes.len());
        for suf in &suffixes {
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            eng.reset()?;
            let (l, _) = eng.eval_logits(&full)?;
            seq_ref.push(l);
        }

        // Cold segmented batch
        eng.reset()?;
        let (bat_fwd, cached_cold) = eng.eval_logits_batch(&prefix, &suffixes)?;
        assert_eq!(cached_cold, (suffixes.len() - 1) * prefix.len());
        assert_eq!(bat_fwd.len(), suffixes.len());

        // Warm segmented batch in reversed order (tests both exact prefix reuse AND order invariance!)
        let (bat_rev, cached_warm) = eng.eval_logits_batch(&prefix, &rev_suffixes)?;
        assert_eq!(cached_warm, suffixes.len() * prefix.len());

        let mut max_seq_diff = 0.0f32;
        let mut max_rev_diff = 0.0f32;
        for (i, (ref_l, fwd_l)) in seq_ref.iter().zip(&bat_fwd).enumerate() {
            let rev_l = &bat_rev[suffixes.len() - 1 - i];
            let d_seq = ref_l.iter().zip(fwd_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let d_rev = fwd_l.iter().zip(rev_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            max_seq_diff = max_seq_diff.max(d_seq);
            max_rev_diff = max_rev_diff.max(d_rev);
            let arg_ref = ref_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let arg_fwd = fwd_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(arg_ref, arg_fwd, "TP=1 seg {i} argmax mismatch ({arg_ref} vs {arg_fwd})");
        }
        eprintln!(
            "GlimmerQ4kCuda TP=1 eval_logits_batch: max_seq_diff={max_seq_diff:.6}, order_rev_diff={max_rev_diff:.6}"
        );
        assert!(max_seq_diff < 5e-2, "TP=1 max_seq_diff={max_seq_diff:.6}");
        assert!(max_rev_diff < 1e-4, "TP=1 order_rev_diff={max_rev_diff:.6}");

        // Edge cases: Q=0, Q=1, empty prefix, empty suffix error, ctx overflow error, follow-up decode
        assert!(eng.eval_logits_batch(&prefix, &[])?.0.is_empty());
        assert!(eng.eval_logits_batch(&prefix, &[&[][..]]).is_err());
        let (q1, _) = eng.eval_logits_batch(&prefix, &[&s0[..]])?;
        assert_eq!(q1.len(), 1);
        let (ep, _) = eng.eval_logits_batch(&[], &[&s0[..], &s1[..]])?;
        assert_eq!(ep.len(), 2);
        let too_long = vec![1u32; 120];
        assert!(eng.eval_logits_batch(&prefix, &[&too_long[..]]).is_err());

        // Multi-sub-batch consistency (Q=18 > GLIMMER_MAX_SMALL_M=16)
        let many: Vec<&[u32]> = (0..18).map(|i| suffixes[i % suffixes.len()]).collect();
        let (bat_many, _) = eng.eval_logits_batch(&prefix, &many)?;
        assert_eq!(bat_many.len(), 18);
        let d_sub = bat_many[0].iter().zip(&bat_many[15]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d_sub < 1e-3, "TP=1 cross-sub-batch diff={d_sub:.6}");
    }

    // 2. TP=2: segmented batch parity & order invariance across two GPUs
    if n_dev >= 2 {
        let mut tp2 = TpNGlimmer::open(
            vec![Device::get(0)?, Device::get(1)?],
            g.clone(),
            &qsc,
            128,
            16,
            None,
        )?;
        let mut seq_ref = Vec::with_capacity(suffixes.len());
        for suf in &suffixes {
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            tp2.reset()?;
            let (l, _) = tp2.eval_logits(&full)?;
            seq_ref.push(l);
        }
        tp2.reset()?;
        let (bat_fwd, cached_cold) = tp2.eval_logits_batch(&prefix, &suffixes)?;
        assert_eq!(cached_cold, (suffixes.len() - 1) * prefix.len());
        let (bat_rev, cached_warm) = tp2.eval_logits_batch(&prefix, &rev_suffixes)?;
        assert_eq!(cached_warm, suffixes.len() * prefix.len());

        let mut max_seq_diff = 0.0f32;
        let mut max_rev_diff = 0.0f32;
        for (i, (ref_l, fwd_l)) in seq_ref.iter().zip(&bat_fwd).enumerate() {
            let rev_l = &bat_rev[suffixes.len() - 1 - i];
            let d_seq = ref_l.iter().zip(fwd_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let d_rev = fwd_l.iter().zip(rev_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            max_seq_diff = max_seq_diff.max(d_seq);
            max_rev_diff = max_rev_diff.max(d_rev);
            let arg_ref = ref_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let arg_fwd = fwd_l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(arg_ref, arg_fwd, "TP=2 seg {i} argmax mismatch ({arg_ref} vs {arg_fwd})");
        }
        eprintln!(
            "TpNGlimmer TP=2 eval_logits_batch: max_seq_diff={max_seq_diff:.6}, order_rev_diff={max_rev_diff:.6}"
        );
        // On Ampere TP=2, crossing chunk/AllReduce boundaries between cold sequential (`prefix ++ suf`)
        // and primed segmented batches introduces BF16/FP8 reduction-order drift (~0.07 on toy weights),
        // while exact order invariance (`order_rev_diff == 0.0`) proves zero cross-segment leakage.
        assert!(max_seq_diff < 0.12, "TP=2 max_seq_diff={max_seq_diff:.6}");
        assert!(max_rev_diff == 0.0, "TP=2 order_rev_diff={max_rev_diff:.6}");
    }

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&qsc);
    Ok(())
}

#[test]
#[ignore = "requires GLIMMER_TEST_GGUF (e.g. Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)"]
fn glimmer_q4k_eval_logits_batch_real_bench() -> Result<()> {
    use cuda::glimmer_q4k::TpNGlimmer;
    init()?;
    let path = std::path::PathBuf::from(
        std::env::var("GLIMMER_TEST_GGUF")
            .unwrap_or_else(|_| "/home/eran/work/models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into()),
    );
    let qsc = path.with_extension("qsc");
    let g = Arc::new(Gguf::open(&path)?);
    if !qsc.exists() {
        sidecar::build(&g, &qsc, 4096)?;
    }
    let sc = sidecar::Sidecar::open(&qsc)?;
    let tp: usize = std::env::var("GLIMMER_TEST_TP").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let devs: Vec<Device> = match std::env::var("GLIMMER_TEST_DEVS") {
        Ok(s) => s
            .split(',')
            .map(|p| Device::get(p.trim().parse::<usize>().unwrap()))
            .collect::<Result<Vec<_>>>()?,
        Err(_) => (0..tp).map(Device::get).collect::<Result<Vec<_>>>()?,
    };

    // Realistic /v1/decisions workload: 512-tok shared context prefix + Q=8 independent 32-tok question suffixes.
    let prefix: Vec<u32> = (0..512u32).map(|i| 100 + (i * 37) % 30000).collect();
    let sufs_owned: Vec<Vec<u32>> = (0..8u32)
        .map(|q| (0..32u32).map(|i| 500 + ((q * 997 + i * 53) % 30000)).collect())
        .collect();
    let suffixes: Vec<&[u32]> = sufs_owned.iter().map(|v| v.as_slice()).collect();
    let rev_suffixes: Vec<&[u32]> = suffixes.iter().rev().copied().collect();

    if devs.len() == 1 {
        let mut eng = GlimmerQ4kCuda::open(devs[0], g.clone(), &sc, 2048, 512, None)?;
        // Warmup + sequential baseline (prefix primed once, then Q=8 eval_logits reusing prefix)
        eng.reset()?;
        let _ = eng.prime_prefix(&prefix)?;
        let mut seq_ref = Vec::with_capacity(suffixes.len());
        let t_seq = std::time::Instant::now();
        for suf in &suffixes {
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            let (l, _) = eng.eval_logits(&full)?;
            seq_ref.push(l);
        }
        let seq_ms = t_seq.elapsed().as_secs_f64() * 1e3;

        // Warmup segmented
        eng.reset()?;
        let _ = eng.eval_logits_batch(&prefix, &suffixes)?;

        // Timed warm segmented (prefix already live)
        let t_bat = std::time::Instant::now();
        let (bat_fwd, cached) = eng.eval_logits_batch(&prefix, &suffixes)?;
        let bat_ms = t_bat.elapsed().as_secs_f64() * 1e3;
        let (bat_rev, _) = eng.eval_logits_batch(&prefix, &rev_suffixes)?;

        let mut max_seq = 0.0f32;
        let mut max_rev = 0.0f32;
        let mut min_cos = 1.0f64;
        let mut arg_ok = 0usize;
        for i in 0..suffixes.len() {
            let d_s = seq_ref[i].iter().zip(&bat_fwd[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let d_r = bat_fwd[i].iter().zip(&bat_rev[suffixes.len() - 1 - i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let dot: f64 = seq_ref[i].iter().zip(&bat_fwd[i]).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na = seq_ref[i].iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            let nb = bat_fwd[i].iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
            min_cos = min_cos.min(dot / (na * nb));
            max_seq = max_seq.max(d_s);
            max_rev = max_rev.max(d_r);
            let a1 = seq_ref[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let a2 = bat_fwd[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            if a1 == a2 { arg_ok += 1; }
        }
        eprintln!(
            "REAL Glimmer 30B Q4_K TP=1 (P=512, Q=8x32): seq={seq_ms:.2} ms, bat={bat_ms:.2} ms, speedup={:.2}x, cached={cached}, argmax={arg_ok}/{}, min_cos={min_cos:.6}, max_seq_diff={max_seq:.6}, order_rev_diff={max_rev:.6}",
            seq_ms / bat_ms,
            suffixes.len()
        );
        assert_eq!(max_rev, 0.0, "order invariance broken");
        assert!(min_cos > 0.999, "min_cos={min_cos:.6}");
    } else {
        let mut tp_eng = TpNGlimmer::open(devs.clone(), g.clone(), &qsc, 2048, 512, None)?;
        tp_eng.reset()?;
        let _ = tp_eng.prime_prefix(&prefix)?;
        let mut seq_ref = Vec::with_capacity(suffixes.len());
        let t_seq = std::time::Instant::now();
        for suf in &suffixes {
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            let (l, _) = tp_eng.eval_logits(&full)?;
            seq_ref.push(l);
        }
        let seq_ms = t_seq.elapsed().as_secs_f64() * 1e3;

        tp_eng.reset()?;
        let _ = tp_eng.eval_logits_batch(&prefix, &suffixes)?;

        let t_bat = std::time::Instant::now();
        let (bat_fwd, cached) = tp_eng.eval_logits_batch(&prefix, &suffixes)?;
        let bat_ms = t_bat.elapsed().as_secs_f64() * 1e3;
        let (bat_rev, _) = tp_eng.eval_logits_batch(&prefix, &rev_suffixes)?;

        let mut max_seq = 0.0f32;
        let mut max_rev = 0.0f32;
        let mut min_cos = 1.0f64;
        let mut arg_ok = 0usize;
        for i in 0..suffixes.len() {
            let d_s = seq_ref[i].iter().zip(&bat_fwd[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let d_r = bat_fwd[i].iter().zip(&bat_rev[suffixes.len() - 1 - i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let dot: f64 = seq_ref[i].iter().zip(&bat_fwd[i]).map(|(&a, &b)| a as f64 * b as f64).sum();
            let na = seq_ref[i].iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            let nb = bat_fwd[i].iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
            min_cos = min_cos.min(dot / (na * nb));
            max_seq = max_seq.max(d_s);
            max_rev = max_rev.max(d_r);
            let a1 = seq_ref[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let a2 = bat_fwd[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            if a1 == a2 { arg_ok += 1; }
        }
        eprintln!(
            "REAL Glimmer 30B Q4_K TP={} (P=512, Q=8x32): seq={seq_ms:.2} ms, bat={bat_ms:.2} ms, speedup={:.2}x, cached={cached}, argmax={arg_ok}/{}, min_cos={min_cos:.6}, max_seq_diff={max_seq:.6}, order_rev_diff={max_rev:.6}",
            devs.len(),
            seq_ms / bat_ms,
            suffixes.len()
        );
        assert_eq!(max_rev, 0.0, "order invariance broken");
        assert!(min_cos > 0.999, "min_cos={min_cos:.6}");
    }
    Ok(())
}

#[test]
fn glimmer_cuda_kv_snapshot_round_trip() -> Result<()> {
    let dev = match Device::get(0) {
        Ok(d) => d,
        Err(_) => return Ok(()),
    };
    let dir = std::env::temp_dir().join(format!("lunatic_glimmer_kv_snap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let gguf_path = dir.join("toy_glimmer.gguf");
    let qsc_path = dir.join("toy_glimmer.qsc");

    let n_layer = 2usize;
    let h = 256usize;
    let n_ff = 512usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let vocab = 256usize;
    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "muse-glimmer"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Glimmer-Snap"));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.block_count", n_layer as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.embedding_length", h as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count", n_head as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", n_kv as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.rope.freq_base_swa", 500000.0));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.logit_scale", 0.25));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", 20.0));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", 16));
    kv!(put_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &[true, false]));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.context_length", 1024));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1));
    kv!(put_kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2));

    let mut tensors = Vec::new();
    let push_t = |tensors: &mut Vec<TensorDef>, name: &str, dims: Vec<u64>, seed: u64, scale: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        if dims.len() == 2 && (dims[0] as usize) % 256 == 0 {
            let n_blocks = ne / 256;
            let mut bytes = Vec::with_capacity(n_blocks * 144);
            for blk in 0..n_blocks {
                bytes.extend_from_slice(&q4k_block_bytes(seed.wrapping_mul(131).wrapping_add(blk as u64)));
            }
            tensors.push(TensorDef { name: name.into(), dims, ty: 12, bytes });
        } else {
            let vals = gen_f32(ne, seed, scale);
            let mut bytes = Vec::with_capacity(ne * 4);
            for v in vals { bytes.extend_from_slice(&v.to_le_bytes()); }
            tensors.push(TensorDef { name: name.into(), dims, ty: 0, bytes });
        }
    };
    let qd = (n_head * hd) as u64;
    let kvd = (n_kv * hd) as u64;
    push_t(&mut tensors, "token_embd.weight", vec![h as u64, vocab as u64], 11, 0.5);
    push_t(&mut tensors, "output.weight", vec![h as u64, vocab as u64], 12, 0.1);
    push_t(&mut tensors, "output_norm.weight", vec![h as u64], 13, 1.0);
    for l in 0..n_layer {
        let s = 100 + l as u64 * 40;
        push_t(&mut tensors, &format!("blk.{l}.attn_q.weight"), vec![h as u64, qd], s + 1, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_k.weight"), vec![h as u64, kvd], s + 2, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_v.weight"), vec![h as u64, kvd], s + 3, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_gate.weight"), vec![h as u64, qd], s + 4, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_output.weight"), vec![qd, h as u64], s + 5, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_gate.weight"), vec![h as u64, n_ff as u64], s + 6, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_up.weight"), vec![h as u64, n_ff as u64], s + 7, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.ffn_down.weight"), vec![n_ff as u64, h as u64], s + 8, 0.05);
        push_t(&mut tensors, &format!("blk.{l}.attn_norm.weight"), vec![h as u64], s + 9, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.post_attention_norm.weight"), vec![h as u64], s + 10, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.ffn_norm.weight"), vec![h as u64], s + 11, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.post_ffw_norm.weight"), vec![h as u64], s + 12, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.attn_q_norm.weight"), vec![hd as u64], s + 13, 1.0);
        push_t(&mut tensors, &format!("blk.{l}.attn_k_norm.weight"), vec![hd as u64], s + 14, 1.0);
    }
    write_gguf(&gguf_path, &kv, n_kv_cnt, &tensors)?;
    let g = Arc::new(Gguf::open(&gguf_path)?);
    sidecar::build(&g, &qsc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&qsc_path)?;

    let turn1: Vec<u32> = (0..24u32).map(|i| 1 + (i * 7) % 240).collect();
    let turn2_suffix: Vec<u32> = (0..6u32).map(|i| 10 + (i * 11) % 230).collect();

    // ---- 1. GlimmerQ4kCuda ----
    {
        let snap_path = dir.join("q4k.kv");
        let mut r1 = GlimmerQ4kCuda::open(dev.clone(), g.clone(), &sc, 256, 32, None)?;
        r1.set_kv_snapshot_path(Some(snap_path.clone()))?;
        let mut t1_out = Vec::new();
        r1.generate_stream(&turn1, 8, None, &mut |t| { t1_out.push(t); true })?;
        let saved_hist = r1.tok_hist().to_vec();
        assert!(r1.save_kv_snapshot()?);

        let mut turn2_prompt = saved_hist.clone();
        turn2_prompt.extend_from_slice(&turn2_suffix);
        let mut ref_out = Vec::new();
        let hit1 = r1.restore_prefix_or_reset(&turn2_prompt)?;
        assert_eq!(hit1, saved_hist.len());
        r1.generate_stream(&turn2_prompt[hit1..], 10, None, &mut |t| { ref_out.push(t); true })?;

        let mut r2 = GlimmerQ4kCuda::open(dev.clone(), g.clone(), &sc, 256, 32, None)?;
        r2.set_kv_snapshot_path(Some(snap_path.clone()))?;
        assert!(r2.restore_kv_snapshot()?);
        assert_eq!(r2.tok_hist(), saved_hist.as_slice());

        let mut got_out = Vec::new();
        let hit2 = r2.restore_prefix_or_reset(&turn2_prompt)?;
        assert_eq!(hit2, saved_hist.len());
        r2.generate_stream(&turn2_prompt[hit2..], 10, None, &mut |t| { got_out.push(t); true })?;
        assert_eq!(r2.last_prefix_hit, saved_hist.len());
        assert_eq!(got_out, ref_out, "GlimmerQ4kCuda restored Turn-2 output must be bit-exact");

        // Mismatched ctx -> ignored cleanly.
        let mut r_bad = GlimmerQ4kCuda::open(dev.clone(), g.clone(), &sc, 512, 32, None)?;
        r_bad.set_kv_snapshot_path(Some(snap_path.clone()))?;
        assert!(!r_bad.restore_kv_snapshot()?);
        assert!(r_bad.tok_hist().is_empty());

        // Truncated/corrupt -> ignored cleanly.
        std::fs::write(&snap_path, b"QKC1short")?;
        assert!(!r2.restore_kv_snapshot()?);
        assert!(r2.tok_hist().is_empty());
    }

    // ---- 2. GlimmerCuda (general engine) ----
    {
        let snap_path = dir.join("gen.kv");
        let mut r1 = cuda::GlimmerCuda::open_default(&g, &sc, 256, 32, false, None, 0, Some(0))?;
        r1.set_kv_snapshot_path(Some(snap_path.clone()))?;
        let mut t1_out = Vec::new();
        r1.generate_stream(&turn1, 8, None, &mut |t| { t1_out.push(t); true })?;
        let saved_hist = r1.tok_hist().to_vec();
        assert!(r1.save_kv_snapshot()?);

        let mut turn2_prompt = saved_hist.clone();
        turn2_prompt.extend_from_slice(&turn2_suffix);
        let mut ref_out = Vec::new();
        r1.generate_stream(&turn2_prompt, 10, None, &mut |t| { ref_out.push(t); true })?;

        let mut r2 = cuda::GlimmerCuda::open_default(&g, &sc, 256, 32, false, None, 0, Some(0))?;
        r2.set_kv_snapshot_path(Some(snap_path.clone()))?;
        assert!(r2.restore_kv_snapshot()?);
        assert_eq!(r2.tok_hist(), saved_hist.as_slice());

        let mut got_out = Vec::new();
        r2.generate_stream(&turn2_prompt, 10, None, &mut |t| { got_out.push(t); true })?;
        assert_eq!(r2.last_prefix_hit(), saved_hist.len());
        assert_eq!(got_out, ref_out, "GlimmerCuda restored Turn-2 output must be bit-exact");

        // Mismatched ctx -> ignored cleanly.
        let mut r_bad = cuda::GlimmerCuda::open_default(&g, &sc, 512, 32, false, None, 0, Some(0))?;
        r_bad.set_kv_snapshot_path(Some(snap_path.clone()))?;
        assert!(!r_bad.restore_kv_snapshot()?);
        assert!(r_bad.tok_hist().is_empty());
    }

    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("GlimmerQ4kCuda & GlimmerCuda KV snapshot round-trip PASSED!");
    Ok(())
}

#[test]
#[ignore]
fn glimmer_real_kv_snapshot_bench() -> Result<()> {
    let model_path = std::env::var("GLIMMER_TEST_GGUF")
        .unwrap_or_else(|_| "/home/eran/work/models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into());
    let draft_path = std::env::var("GLIMMER_TEST_DRAFT")
        .unwrap_or_else(|_| "/home/eran/work/models/glimmer/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into());
    let dev_idx: usize = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let dev = Device::get(dev_idx)?;
    let g = Arc::new(Gguf::open(Path::new(&model_path))?);
    let sc_path = Path::new(&model_path).with_extension("qsc");
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let snap_path = std::path::PathBuf::from("/dev/shm/glimmer_bench_test.kv");
    let _ = std::fs::remove_file(&snap_path);

    let turn1: Vec<u32> = (0..2048u32).map(|i| 100 + (i * 37) % 30_000).collect();
    let turn2_suffix: Vec<u32> = (0..16u32).map(|i| 500 + (i * 19) % 20_000).collect();

    let mut r1 = GlimmerQ4kCuda::open(
        dev.clone(),
        g.clone(),
        &sc,
        8192,
        512,
        Some(Path::new(&draft_path)),
    )?;
    r1.set_kv_snapshot_path(Some(snap_path.clone()))?;
    let mut t1_out = Vec::new();
    let t_cold = std::time::Instant::now();
    r1.generate_stream_dflash(&turn1, 32, &mut |t| { t1_out.push(t); true })?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;
    let saved_hist = r1.tok_hist().to_vec();
    let t_save = std::time::Instant::now();
    assert!(r1.save_kv_snapshot()?);
    let save_ms = t_save.elapsed().as_secs_f64() * 1e3;
    let file_mib = std::fs::metadata(&snap_path)?.len() as f64 / 1_048_576.0;

    let mut turn2_prompt = saved_hist.clone();
    turn2_prompt.extend_from_slice(&turn2_suffix);
    let mut ref_out = Vec::new();
    let hit1 = r1.restore_prefix_or_reset(&turn2_prompt)?;
    assert_eq!(hit1, saved_hist.len());
    r1.generate_stream_dflash(&turn2_prompt[hit1..], 32, &mut |t| { ref_out.push(t); true })?;
    drop(r1);

    let mut r2 = GlimmerQ4kCuda::open(
        dev,
        g.clone(),
        &sc,
        8192,
        512,
        Some(Path::new(&draft_path)),
    )?;
    r2.set_kv_snapshot_path(Some(snap_path.clone()))?;
    let t_rest = std::time::Instant::now();
    assert!(r2.restore_kv_snapshot()?);
    let rest_ms = t_rest.elapsed().as_secs_f64() * 1e3;

    let mut got_out = Vec::new();
    let t_warm = std::time::Instant::now();
    let hit2 = r2.restore_prefix_or_reset(&turn2_prompt)?;
    assert_eq!(hit2, saved_hist.len());
    r2.generate_stream_dflash(&turn2_prompt[hit2..], 32, &mut |t| { got_out.push(t); true })?;
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1e3;
    let exact = got_out.iter().zip(&ref_out).filter(|(a, b)| a == b).count();
    let _ = std::fs::remove_file(&snap_path);
    eprintln!(
        "REAL Glimmer 30B Q4_K + DFlash-2 KV snapshot (2048+32 tok, {file_mib:.1} MiB): save={save_ms:.1} ms, restore={rest_ms:.1} ms, cold_turn1={cold_ms:.1} ms, restored_turn2={warm_ms:.1} ms, hit={}/{}, exact={exact}/{}",
        r2.last_prefix_hit,
        saved_hist.len(),
        ref_out.len()
    );
    assert_eq!(r2.last_prefix_hit, saved_hist.len());
    assert_eq!(got_out, ref_out, "real 30B + DFlash-2 restored Turn-2 output must be bit-exact");
    Ok(())
}
