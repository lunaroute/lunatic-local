//! Synthetic multi-quantization parity suite for native CUDA Hy-MT3 (`hunyuan-dense`):
//! all 23 `Canonical` GGUF formats, prefill (`fl_attn_prefill_tc`) vs M=1 decode
//! (`fl_attn_decode_gqa8_part`) vs a CPU F32 oracle, tied and untied `output.weight`.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::runtime::{init, Device};
use half::{bf16, f16};
use quant::Canonical;
use std::path::Path;

fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_str(v: &mut Vec<u8>, s: &str) { put_u64(v, s.len() as u64); v.extend_from_slice(s.as_bytes()); }
fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) { put_str(v, k); put_u32(v, 8); put_str(v, val); }
fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) { put_str(v, k); put_u32(v, 4); put_u32(v, val); }
fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) { put_str(v, k); put_u32(v, 6); v.extend_from_slice(&val.to_le_bytes()); }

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

fn ggml_type_id(c: Canonical) -> u32 {
    let want = c.ggml();
    (0..=50u32).find(|&id| gguf::GgufType::from_u32(id) == Some(want)).expect("ggml type id")
}

/// Well-conditioned, finite, zero-mean-ish blocks for any of the 23 `Canonical` formats.
fn synth_canon_bytes(c: Canonical, n_elems: usize, seed: u64) -> Vec<u8> {
    let be = c.block_elems() as usize;
    let bb = c.block_bytes() as usize;
    assert_eq!(n_elems % be, 0, "n_elems {n_elems} not divisible by block_elems {be} for {c:?}");
    let n_blks = n_elems / be;
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03) | 1;
    let mut out = vec![0u8; n_blks * bb];
    for b in out.iter_mut() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *b = (s >> 24) as u8;
    }
    let scale_for = |base: f32, bi: usize| -> [u8; 2] {
        let v = base * (0.7 + ((bi % 5) as f32) * 0.15);
        f16::from_f32(v).to_bits().to_le_bytes()
    };
    for (bi, blk) in out.chunks_exact_mut(bb).enumerate() {
        match c {
            Canonical::Q8 => blk[0..2].copy_from_slice(&scale_for(0.0008, bi)),
            Canonical::Q4_0 => blk[0..2].copy_from_slice(&scale_for(0.008, bi)),
            Canonical::Q4_1 => {
                blk[0..2].copy_from_slice(&scale_for(0.008, bi));
                blk[2..4].copy_from_slice(&f16::from_f32(-0.06).to_bits().to_le_bytes());
            }
            Canonical::Q5_0 => blk[0..2].copy_from_slice(&scale_for(0.004, bi)),
            Canonical::Q5_1 => {
                blk[0..2].copy_from_slice(&scale_for(0.004, bi));
                blk[2..4].copy_from_slice(&f16::from_f32(-0.06).to_bits().to_le_bytes());
            }
            Canonical::Iq4Nl => blk[0..2].copy_from_slice(&scale_for(0.0008, bi)),
            Canonical::Iq4Xs => blk[0..2].copy_from_slice(&scale_for(0.0001, bi)),
            Canonical::Q2K => {
                blk[80..82].copy_from_slice(&scale_for(0.003, bi));
                blk[82..84].copy_from_slice(&scale_for(0.004, bi));
            }
            Canonical::Q3K => blk[108..110].copy_from_slice(&scale_for(0.0008, bi)),
            Canonical::Q4K => {
                blk[0..2].copy_from_slice(&scale_for(0.0005, bi));
                blk[2..4].copy_from_slice(&scale_for(0.004, bi));
            }
            Canonical::Q5K => {
                blk[0..2].copy_from_slice(&scale_for(0.0003, bi));
                blk[2..4].copy_from_slice(&scale_for(0.004, bi));
            }
            Canonical::Q6K => blk[208..210].copy_from_slice(&scale_for(0.0003, bi)),
            Canonical::Iq1S => blk[0..2].copy_from_slice(&scale_for(0.008, bi)),
            Canonical::Iq1M => {
                let d_bits = f16::from_f32(0.008).to_bits();
                for si in 0..4 {
                    let lo12 = u16::from_le_bytes([blk[48 + si * 2], blk[49 + si * 2]]) & 0x0FFF;
                    let w = lo12 | (((d_bits >> (4 * si)) & 0xF) << 12);
                    blk[48 + si * 2..50 + si * 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            Canonical::Iq2Xxs | Canonical::Iq2Xs | Canonical::Iq2S | Canonical::Iq3Xxs | Canonical::Iq3S => {
                blk[0..2].copy_from_slice(&scale_for(0.0005, bi));
            }
            Canonical::Nvfp4 => {
                for j in 0..4 {
                    blk[j] = 0x18u8 + ((bi + j) as u8 & 0x07u8);
                }
            }
            Canonical::Mxfp4 => {
                blk[0] = 118u8 + (bi as u8 & 3u8);
            }
            Canonical::F16 => {
                let v = (((bi * 11 + seed as usize) % 31) as f32 - 15.0) * 0.004;
                blk.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            Canonical::Bf16 => {
                let v = (((bi * 13 + seed as usize) % 31) as f32 - 15.0) * 0.004;
                blk.copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            Canonical::F32 => {
                let v = (((bi * 17 + seed as usize) % 31) as f32 - 15.0) * 0.004;
                blk.copy_from_slice(&v.to_le_bytes());
            }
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

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
}

/// Build the toy `hunyuan-dense` GGUF. `tied` omits `output.weight` and reuses `token_embd.weight`.
fn build_toy_hunyuan(tmp: &Path, tied: bool, mixed_qkv: bool) -> Result<(gguf::Gguf, sidecar::Sidecar)> {
    use Canonical::*;
    let all_23 = [
        Q4_0, Q4_1, Q5_0, Q5_1, Q8, Q2K, Q3K, Q4K, Q5K, Q6K,
        Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs,
        Nvfp4, F16, Bf16, F32,
    ];
    let hd = 128usize;
    let n_head = 2usize;
    let n_kv = 1usize;
    let n_embd = n_head * hd; // Hunyuan: hidden == n_head * head_dim
    let n_ff = 256usize;
    let vocab = 128usize;
    let n_layer = 6usize;

    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "hunyuan-dense"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Hunyuan-All23"));
    kv!(put_kv_u32(&mut kv, "hunyuan-dense.block_count", n_layer as u32));
    kv!(put_kv_u32(&mut kv, "hunyuan-dense.embedding_length", n_embd as u32));
    kv!(put_kv_u32(&mut kv, "hunyuan-dense.feed_forward_length", n_ff as u32));
    kv!(put_kv_u32(&mut kv, "hunyuan-dense.attention.head_count", n_head as u32));
    kv!(put_kv_u32(&mut kv, "hunyuan-dense.attention.head_count_kv", n_kv as u32));
    kv!(put_kv_u32(&mut kv, "hunyuan-dense.attention.key_length", hd as u32));
    kv!(put_kv_u32(&mut kv, "hunyuan-dense.attention.value_length", hd as u32));
    kv!(put_kv_f32(&mut kv, "hunyuan-dense.attention.layer_norm_rms_epsilon", 1e-5));
    kv!(put_kv_f32(&mut kv, "hunyuan-dense.rope.freq_base", 11_158_840.0));
    kv!(put_kv_u32(&mut kv, "hunyuan-dense.context_length", 512));

    let mut tensors = Vec::new();
    let mut seed = 4101u64;
    let mut q_idx = 0usize;
    let mut next_q = || -> Canonical {
        let c = all_23[q_idx % all_23.len()];
        q_idx += 1;
        c
    };
    let push_f32 = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        let vals: Vec<f32> = gen_f32(ne, *sd, scale).into_iter().map(|v| v + bias).collect();
        ts.push(TensorDef { name, dims, ty: 0, bytes: bytemuck::cast_slice(&vals).to_vec() });
    };
    let push_c = |ts: &mut Vec<TensorDef>, sd: &mut u64, name: String, dims: Vec<u64>, c: Canonical| {
        let ne: usize = dims.iter().product::<u64>() as usize;
        *sd += 1;
        ts.push(TensorDef { name, dims, ty: ggml_type_id(c), bytes: synth_canon_bytes(c, ne, *sd) });
    };

    let c_emb = next_q();
    push_c(&mut tensors, &mut seed, "token_embd.weight".into(), vec![n_embd as u64, vocab as u64], c_emb);
    push_f32(&mut tensors, &mut seed, "output_norm.weight".into(), vec![n_embd as u64], 0.1, 1.0);
    if !tied {
        let c_out = next_q();
        push_c(&mut tensors, &mut seed, "output.weight".into(), vec![n_embd as u64, vocab as u64], c_out);
    }

    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        push_f32(&mut tensors, &mut seed, p("attn_norm.weight"), vec![n_embd as u64], 0.05, 1.0);
        // Same-format QKV exercises the fused `DevQkv::Fused` path; cycling exercises `Split`.
        let (c_q, c_k, c_v) = if mixed_qkv {
            (next_q(), next_q(), next_q())
        } else {
            let c = next_q();
            (c, c, c)
        };
        push_c(&mut tensors, &mut seed, p("attn_q.weight"), vec![n_embd as u64, (n_head * hd) as u64], c_q);
        push_c(&mut tensors, &mut seed, p("attn_k.weight"), vec![n_embd as u64, (n_kv * hd) as u64], c_k);
        push_c(&mut tensors, &mut seed, p("attn_v.weight"), vec![n_embd as u64, (n_kv * hd) as u64], c_v);
        push_f32(&mut tensors, &mut seed, p("attn_q_norm.weight"), vec![hd as u64], 0.05, 1.0);
        push_f32(&mut tensors, &mut seed, p("attn_k_norm.weight"), vec![hd as u64], 0.05, 1.0);
        let c_o = next_q();
        push_c(&mut tensors, &mut seed, p("attn_output.weight"), vec![(n_head * hd) as u64, n_embd as u64], c_o);
        // Hunyuan names the FFN pre-norm `ffn_norm` (not Qwen3.5's `post_attention_norm`).
        push_f32(&mut tensors, &mut seed, p("ffn_norm.weight"), vec![n_embd as u64], 0.05, 1.0);
        let (c_g, c_u) = if mixed_qkv { (next_q(), next_q()) } else { let c = next_q(); (c, c) };
        push_c(&mut tensors, &mut seed, p("ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], c_g);
        push_c(&mut tensors, &mut seed, p("ffn_up.weight"), vec![n_embd as u64, n_ff as u64], c_u);
        let c_d = next_q();
        push_c(&mut tensors, &mut seed, p("ffn_down.weight"), vec![n_ff as u64, n_embd as u64], c_d);
    }
    assert!(q_idx >= 21, "expected broad format coverage: q_idx={q_idx}");

    let gg_path = tmp.join(if tied { "hy-tied.gguf" } else { "hy-untied.gguf" });
    write_gguf(&gg_path, &kv, n_kv_cnt, &tensors)?;
    let g = gguf::Gguf::open(&gg_path)?;
    let sc_path = gg_path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;
    Ok((g, sc))
}

/// Pure-Rust F32 CPU oracle for `hunyuan-dense`: GQA-4 (no sigmoid gate), per-head Q/K RMSNorm,
/// full-128 NeoX RoPE, SwiGLU FFN, tied/untied head. Mirrors the CUDA kernel math.
fn cpu_oracle(g: &gguf::Gguf, prompt: &[u32], tied: bool) -> Result<Vec<f32>> {
    use model::cpu::{dequant_full, matvec, rms_norm, rope_head, silu};
    let cfg = cuda::HyCudaConfig::from_gguf(g)?;
    let e = cfg.n_embd as usize;
    let n_head = cfg.n_head as usize;
    let n_kv = cfg.n_kv as usize;
    let hd = cfg.head_dim as usize;
    let n_ff = cfg.n_ff as usize;
    let n_layer = cfg.n_layer as usize;
    let eps = cfg.rms_eps;
    let base = cfg.rope_base;
    let scale = 1.0 / (hd as f32).sqrt();

    let emb = dequant_full(g, "token_embd.weight")?;
    let out_norm = dequant_full(g, "output_norm.weight")?;
    let out_w = if tied {
        emb.clone()
    } else {
        dequant_full(g, "output.weight")?
    };

    struct Layer {
        attn_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        qn: Vec<f32>,
        kn: Vec<f32>,
        wo: Vec<f32>,
        ffn_norm: Vec<f32>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }
    let mut layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        layers.push(Layer {
            attn_norm: dequant_full(g, &p("attn_norm.weight"))?,
            wq: dequant_full(g, &p("attn_q.weight"))?,
            wk: dequant_full(g, &p("attn_k.weight"))?,
            wv: dequant_full(g, &p("attn_v.weight"))?,
            qn: dequant_full(g, &p("attn_q_norm.weight"))?,
            kn: dequant_full(g, &p("attn_k_norm.weight"))?,
            wo: dequant_full(g, &p("attn_output.weight"))?,
            ffn_norm: dequant_full(g, &p("ffn_norm.weight"))?,
            gate: dequant_full(g, &p("ffn_gate.weight"))?,
            up: dequant_full(g, &p("ffn_up.weight"))?,
            down: dequant_full(g, &p("ffn_down.weight"))?,
        });
    }
    let mut k_all = vec![vec![0.0f32; prompt.len() * n_kv * hd]; n_layer];
    let mut v_all = vec![vec![0.0f32; prompt.len() * n_kv * hd]; n_layer];

    let mut h = vec![0.0f32; e];
    for (pos, &tok) in prompt.iter().enumerate() {
        h.copy_from_slice(&emb[tok as usize * e..(tok as usize + 1) * e]);
        for (il, lw) in layers.iter().enumerate() {
            let xn = rms_norm(&h, &lw.attn_norm, eps);
            let q_raw = matvec(&lw.wq, e, &xn);
            let k_raw = matvec(&lw.wk, e, &xn);
            let v_raw = matvec(&lw.wv, e, &xn);
            let mut q = vec![0.0f32; n_head * hd];
            for hh in 0..n_head {
                let src = &q_raw[hh * hd..(hh + 1) * hd];
                let mut head = rms_norm(src, &lw.qn, eps);
                rope_head(&mut head, pos as u32, hd, base);
                q[hh * hd..(hh + 1) * hd].copy_from_slice(&head);
            }
            let mut k = vec![0.0f32; n_kv * hd];
            for hh in 0..n_kv {
                let src = &k_raw[hh * hd..(hh + 1) * hd];
                let mut head = rms_norm(src, &lw.kn, eps);
                rope_head(&mut head, pos as u32, hd, base);
                k[hh * hd..(hh + 1) * hd].copy_from_slice(&head);
            }
            // GPU KV cache is f16: mirror that rounding.
            let at = pos * n_kv * hd;
            for (i, &kv) in k.iter().enumerate() {
                k_all[il][at + i] = f16::from_f32(kv).to_f32();
            }
            for (i, &vv) in v_raw.iter().enumerate() {
                v_all[il][at + i] = f16::from_f32(vv).to_f32();
            }
            let rep = n_head / n_kv;
            let mut attn_out = vec![0.0f32; n_head * hd];
            for hh in 0..n_head {
                let kvh = hh / rep;
                let qh = &q[hh * hd..(hh + 1) * hd];
                let mut scores = vec![0.0f32; pos + 1];
                for (t, sc) in scores.iter_mut().enumerate() {
                    let kt = &k_all[il][t * n_kv * hd + kvh * hd..t * n_kv * hd + kvh * hd + hd];
                    *sc = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                let mx = scores.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                let sum: f32 = scores.iter().map(|v| (v - mx).exp()).sum();
                for (t, sc) in scores.iter().enumerate() {
                    let w = (sc - mx).exp() / sum;
                    let vt = &v_all[il][t * n_kv * hd + kvh * hd..t * n_kv * hd + kvh * hd + hd];
                    let oh = &mut attn_out[hh * hd..(hh + 1) * hd];
                    for i in 0..hd {
                        oh[i] += w * vt[i];
                    }
                }
            }
            let attn = matvec(&lw.wo, n_head * hd, &attn_out);
            for (a, b) in h.iter_mut().zip(&attn) { *a += *b; }
            let hnorm = rms_norm(&h, &lw.ffn_norm, eps);
            let gate = matvec(&lw.gate, e, &hnorm);
            let up = matvec(&lw.up, e, &hnorm);
            let mut prod = vec![0.0f32; n_ff];
            for i in 0..n_ff {
                prod[i] = silu(gate[i]) * up[i];
            }
            let ff = matvec(&lw.down, n_ff, &prod);
            for (a, b) in h.iter_mut().zip(&ff) { *a += *b; }
        }
    }
    let hn = rms_norm(&h, &out_norm, eps);
    Ok(matvec(&out_w, e, &hn))
}

fn test_device_ord() -> Option<usize> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    let ord = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    if let Err(e) = init() {
        if req { panic!("CUDA required: {e}"); }
        return None;
    }
    match Device::get(ord) {
        Ok(d) => {
            let _ = d;
            Some(ord)
        }
        Err(e) => {
            if req { panic!("CUDA device required: {e}"); }
            None
        }
    }
}

#[test]
fn hunyuan_all_23_quants_tp1_prefill_vs_decode_vs_cpu_oracle() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skipping GPU test: no CUDA device");
        return Ok(());
    };
    for (tied, mixed_qkv) in [(true, false), (false, true)] {
        let tmp = tempfile::tempdir()?;
        let (g, sc) = build_toy_hunyuan(tmp.path(), tied, mixed_qkv)?;
        let mut eng = cuda::HunyuanCuda::open_default(&g, &sc, 128, 32, Some(ord))?;

        let prompt: Vec<u32> = (0..18).map(|i| ((i * 5 + 1) % 120 + 1) as u32).collect();
        let (l_pf, _) = eng.eval_logits(&prompt)?;
        eng.reset()?;
        let mut l_seq = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            let (_, l) = eng.step_logits(tok, pos)?;
            l_seq = l;
        }
        let l_cpu = cpu_oracle(&g, &prompt, tied)?;
        let c_cpu = cosine(&l_pf, &l_cpu);
        let c_seq = cosine(&l_pf, &l_seq);
        let c_seq_cpu = cosine(&l_seq, &l_cpu);
        println!(
            "CUDA Hy-MT3 ALL-23 (tied={tied} mixed_qkv={mixed_qkv}): cos(pf,cpu)={c_cpu:.5} cos(pf,seq)={c_seq:.5} cos(seq,cpu)={c_seq_cpu:.5} arg=({},{},{})",
            argmax(&l_cpu), argmax(&l_pf), argmax(&l_seq)
        );
        assert!(c_cpu > 0.99, "prefill vs cpu oracle: {c_cpu}");
        assert!(c_seq > 0.99, "prefill vs decode: {c_seq}");
        assert!(c_seq_cpu > 0.99, "decode vs cpu oracle: {c_seq_cpu}");
        assert_eq!(argmax(&l_pf), argmax(&l_cpu));
        assert_eq!(argmax(&l_pf), argmax(&l_seq));
    }
    Ok(())
}

#[test]
fn hunyuan_prefix_cache_and_batch_parity() -> Result<()> {
    let Some(ord) = test_device_ord() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    let (g, sc) = build_toy_hunyuan(tmp.path(), true, false)?;
    let mut eng = cuda::HunyuanCuda::open_default(&g, &sc, 256, 32, Some(ord))?;
    let prompt: Vec<u32> = (0..24).map(|i| ((i * 3 + 7) % 120 + 1) as u32).collect();

    let (cold, _) = eng.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(cold.len(), 12, "greedy burst must not drop the bonus token");
    // Exact repeat must reproduce identical greedy tokens and fully cached prompt.
    let (again, st) = eng.generate_stream(&prompt, 12, None, &mut |_| true)?;
    assert_eq!(again, cold);
    assert_eq!(st.cached_tokens, prompt.len());
    // Sequential M=1 decode must produce the exact same 12 greedy tokens.
    eng.reset()?;
    let (lg, _) = eng.eval_logits(&prompt)?;
    let mut manual = vec![argmax(&lg) as u32];
    for pos in prompt.len()..prompt.len() + 11 {
        manual.push(eng.step_m1(manual[manual.len() - 1], pos)?);
    }
    assert_eq!(cold, manual, "burst tokens must match plain M=1 decode");

    // Shared prefix reuse produces identical tokens to a cold run.
    let mut modified = prompt.clone();
    modified[20] = (modified[20] + 7) % 120 + 1;
    eng.reset()?;
    let (cold_mod, _) = eng.generate_stream(&modified, 12, None, &mut |_| true)?;
    let (warm_mod, st2) = eng.generate_stream(&modified, 12, None, &mut |_| true)?;
    assert_eq!(warm_mod, cold_mod);
    assert_eq!(st2.cached_tokens, modified.len());

    // `eval_logits_batch` shares the prefix KV and is order invariant; result equals a full run.
    let (prefix, tail) = prompt.split_at(10);
    let short = &tail[..3];
    let (rows, hit) = eng.eval_logits_batch(prefix, &[short, tail])?;
    let (rev, _) = eng.eval_logits_batch(prefix, &[tail, short])?;
    assert!(rows[0] == rev[1] && rows[1] == rev[0]);
    assert!(hit <= prefix.len());
    let full_short: Vec<u32> = prefix.iter().chain(short).copied().collect();
    let (again, _) = eng.eval_logits_batch(prefix, &[short])?;
    assert_eq!(again[0], rows[0]);
    let (seq, _) = eng.eval_logits(&full_short)?;
    assert!(cosine(&rows[0], &seq) > 0.999, "batch vs full eval_logits: {}", cosine(&rows[0], &seq));
    assert_eq!(argmax(&rows[0]), argmax(&seq));
    assert!(eng.eval_logits_batch(prefix, &[&[]]).is_err());
    Ok(())
}

#[test]
fn hunyuan_cuda_kv_snapshot_round_trip() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let (g, sc) = build_toy_hunyuan(tmp.path(), true, false)?;
    let snap = tmp.path().join("hunyuan.kv");
    let turn1: Vec<u32> = (0..18u32).map(|i| 1 + (i * 5) % 120).collect();
    let suffix: Vec<u32> = vec![4, 9, 14, 19];

    let mut r1 = cuda::HunyuanCuda::open_default(&g, &sc, 256, 32, Some(0))?;
    r1.set_kv_snapshot_path(Some(snap.clone()))?;
    let (_t1, _) = r1.generate_stream(&turn1, 6, None, &mut |_| true)?;
    let saved_hist = r1.tok_hist().to_vec();
    assert!(r1.save_kv_snapshot()?);

    let mut turn2 = saved_hist.clone();
    turn2.extend_from_slice(&suffix);
    let (ref_out, _) = r1.generate_stream(&turn2, 8, None, &mut |_| true)?;

    let mut r2 = cuda::HunyuanCuda::open_default(&g, &sc, 256, 32, Some(0))?;
    r2.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(r2.restore_kv_snapshot()?);
    assert_eq!(r2.tok_hist(), saved_hist.as_slice());

    let (got_out, st) = r2.generate_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(st.cached_tokens, saved_hist.len());
    assert_eq!(got_out, ref_out, "HunyuanCuda restored Turn-2 output must be bit-exact");

    // Mismatched ctx -> ignored cleanly.
    let mut r_bad = cuda::HunyuanCuda::open_default(&g, &sc, 512, 32, Some(0))?;
    r_bad.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(!r_bad.restore_kv_snapshot()?);
    assert!(r_bad.tok_hist().is_empty());

    // Truncated/corrupt -> ignored cleanly.
    std::fs::write(&snap, b"QKC1short")?;
    assert!(!r2.restore_kv_snapshot()?);
    assert!(r2.tok_hist().is_empty());

    eprintln!("HunyuanCuda KV snapshot round-trip (hit={}, 8/8 bit-exact) PASSED!", saved_hist.len());
    Ok(())
}
